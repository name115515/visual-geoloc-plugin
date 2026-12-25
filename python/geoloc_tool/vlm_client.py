"""L2/L3 多模态大模型客户端（OpenAI 兼容 /chat/completions）。

安全原则：
    - 严禁在代码中硬编码任何 API Key；仅从环境变量 VLM_API_KEY / VLM_BASE_URL / VLM_MODEL 读取。
    - 每次上传的图片均先经 load_clean_rgb() 剥离 EXIF 并压缩至最长边 <= 1024 px。
"""
import base64
import io
import json
import os
import re
from pathlib import Path

import requests

from .coords import estimate_uncertainty_radius_km
from .geoclip_engine import load_clean_rgb
from .schemas import Candidate, OCRItem

_L2_PURE_VLM_SYSTEM_PROMPT = (
    "You are an expert visual geo-localization assistant. "
    "Estimate the most likely capture location on Earth based solely on the visual clues "
    "in the image pixels (architecture, terrain, signage, vegetation, road markings, etc.). "
    "Reply with a SINGLE JSON object and nothing else:\n"
    '{"candidates": [{"lat": <float>, "lon": <float>, "place": "<specific city/landmark, country>", '
    '"confidence": <float 0.0~1.0 for P(error <= 25km)>, "reason": "<brief visual clue>"}], '
    '"primary_clues": "<short summary of decisive clues>"}'
)

_L2_SYSTEM_PROMPT = (
    "You are an expert visual geo-localization assistant. "
    "Estimate the most likely capture location on Earth from the image pixels, "
    "assisted by OCR text and GeoCLIP prior candidates. "
    "IMPORTANT: GeoCLIP priors are strongly biased toward famous Western landmarks and "
    "often fail in China or on readable text/street signs; IGNORE GeoCLIP priors whenever "
    "visual, architectural, or readable text clues disagree. "
    "Reply with a SINGLE JSON object and nothing else:\n"
    '{"candidates": [{"lat": <float>, "lon": <float>, "place": "<specific city/landmark, country>", '
    '"confidence": <float 0.0~1.0 for P(error <= 25km)>, "reason": "<brief visual clue>"}], '
    '"primary_clues": "<short summary of decisive clues>"}'
)

_L3_SYSTEM_PROMPT = (
    "You are verifying geo-localization candidates by comparing the QUERY PHOTO "
    "against overhead SATELLITE (red crosshair marks the candidate coordinate) "
    "and optional STREET VIEW reference images. "
    "Re-rank the candidates based on roof layout, roads, rivers/shorelines, terrain, "
    "and building arrangement. Be honest if none match well. "
    "Reply with a SINGLE JSON object and nothing else:\n"
    '{"candidates": [{"index": <1-based int from input>, "confidence": <float 0.0~1.0>, '
    '"reason": "<brief match/mismatch evidence>"}], '
    '"verification_summary": "<short overall conclusion>"}'
)


def _encode_clean_image(image_path: str | Path, max_side: int = 1024) -> str:
    """加载纯像素图像（零 EXIF），按需缩放后编码为 JPEG base64 data URL。"""
    img = load_clean_rgb(image_path)
    if max(img.size) > max_side:
        img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _parse_json_object(text: str) -> dict:
    """稳健提取模型返回的 JSON 对象（兼容 markdown 代码块包裹）。"""
    cleaned = text.strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not m:
            raise ValueError(f"无法从模型回复中提取 JSON: {cleaned[:180]}")
        return json.loads(m.group(0))


def _discover_harness_proxy() -> dict[str, str] | None:
    """读取 DSH 插件发布的本地 Harness VLM 代理（供独立 Web/CLI 复用）。

    DSH 插件在未配置外部 VLM_* 时，会把 loopback 代理写入
    GEOLOC_DATA_DIR/harness-vlm.json。这里先做 /health 校验，避免使用
    已退出 DSH 进程留下的失效端点。环境变量仍然优先。
    """
    data_dir = os.environ.get("GEOLOC_DATA_DIR", "").strip()
    if not data_dir:
        return None
    discovery = Path(data_dir) / "harness-vlm.json"
    try:
        info = json.loads(discovery.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    base_url = str(info.get("baseUrl") or "").strip().rstrip("/")
    token = str(info.get("token") or "").strip()
    model = str(info.get("model") or "").strip()
    if not (base_url and token and model):
        return None
    health_url = (base_url[:-3] if base_url.endswith("/v1") else base_url) + "/health"
    try:
        response = requests.get(
            health_url,
            headers={"Authorization": f"Bearer {token}"},
            timeout=1.0,
        )
        if response.status_code != 200 or not response.json().get("ok"):
            return None
    except (requests.RequestException, ValueError):
        return None
    return {"api_key": token, "base_url": base_url, "model": model}


class VLMClient:
    """OpenAI 兼容多模态推理客户端（支持 L2 单轮推理与 L3 参考图核验）。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int = 90,
    ):
        explicit = api_key is not None or base_url is not None or model is not None
        self.api_key = (api_key if api_key is not None else os.environ.get("VLM_API_KEY", "")).strip()
        raw_base = (
            base_url if base_url is not None else os.environ.get("VLM_BASE_URL", "https://api.openai.com/v1")
        ).strip()
        self.model = (model if model is not None else os.environ.get("VLM_MODEL", "")).strip()
        if not explicit and not (self.api_key and self.model):
            discovered = _discover_harness_proxy()
            if discovered:
                self.api_key = discovered["api_key"]
                raw_base = discovered["base_url"]
                self.model = discovered["model"]
        if raw_base and not raw_base.rstrip("/").endswith("/v1"):
            raw_base = raw_base.rstrip("/") + "/v1"
        self.base_url = raw_base.rstrip("/")
        self.timeout = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)

    def _chat_json(self, system_prompt: str, user_content: list[dict]) -> dict:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
        }
        r = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"VLM HTTP {r.status_code}: {r.text[:240]}")
        content = r.json()["choices"][0]["message"]["content"]
        return _parse_json_object(content)

    def analyze_image(
        self,
        image_path: str | Path,
        ocr_items: list[OCRItem] | None = None,
        geoclip_candidates: list[Candidate] | None = None,
        max_candidates: int = 3,
    ) -> tuple[list[Candidate], str]:
        """L2：支持纯视觉独立模式（不传 OCR/GeoCLIP 先验）与融合模式。"""
        ocr_list = ocr_items or []
        geo_list = geoclip_candidates or []

        if not ocr_list and not geo_list:
            system_prompt = _L2_PURE_VLM_SYSTEM_PROMPT
            prompt_text = (
                f"Provide up to {max_candidates} ranked geographic hypotheses as JSON "
                "based solely on visual clues in the image.\n"
                "Return JSON only."
            )
        else:
            system_prompt = _L2_SYSTEM_PROMPT
            ocr_lines = [f"- [{it.score:.2f}] {it.text}" for it in ocr_list[:10]]
            ocr_block = "\n".join(ocr_lines) if ocr_lines else "(no high-confidence OCR text)"

            geo_lines = [
                f"- #{i} ({c.lat:.4f}, {c.lon:.4f}) region25_cal_prob={c.prob * 100:.1f}%"
                for i, c in enumerate(geo_list[:3], start=1)
            ]
            geo_block = "\n".join(geo_lines) if geo_lines else "(none)"

            prompt_text = (
                f"Provide up to {max_candidates} ranked geographic hypotheses as JSON.\n"
                f"OCR detected text:\n{ocr_block}\n\n"
                f"GeoCLIP prior candidates:\n{geo_block}\n"
                "Return JSON only."
            )

        user_content = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": _encode_clean_image(image_path)}},
        ]

        obj = self._chat_json(system_prompt, user_content)
        raw_cands = obj.get("candidates") or []
        out: list[Candidate] = []
        for item in raw_cands[:max_candidates]:
            lat = float(item["lat"])
            lon = float(item["lon"])
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                continue
            conf = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
            out.append(
                Candidate(
                    lat=round(lat, 5),
                    lon=round(lon, 5),
                    prob=round(conf, 4),
                    place=str(item.get("place", "")),
                    source="vlm",
                    radius_km=estimate_uncertainty_radius_km(conf),
                    reason=str(item.get("reason", "")),
                )
            )
        if not out:
            raise ValueError("VLM 未返回合法候选坐标")
        out.sort(key=lambda c: c.prob, reverse=True)
        return out, str(obj.get("primary_clues", ""))

    def verify_with_references(
        self,
        image_path: str | Path,
        candidates: list[Candidate],
    ) -> tuple[list[Candidate], str]:
        """L3：将原图与各候选的卫星图/街景图一并送入 VLM 做多图核验重排。"""
        user_content: list[dict] = [
            {"type": "text", "text": "QUERY PHOTO (verify which candidate matches best):"},
            {"type": "image_url", "image_url": {"url": _encode_clean_image(image_path)}},
        ]

        for i, c in enumerate(candidates, start=1):
            label = f"CANDIDATE #{i}: {c.place or '(unnamed)'} ({c.lat:.5f}, {c.lon:.5f}), prior_conf={c.prob:.2f}"
            user_content.append({"type": "text", "text": label})
            if c.satellite_path and Path(c.satellite_path).exists():
                user_content.append({"type": "text", "text": f"Candidate #{i} overhead satellite view:"})
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": _encode_clean_image(c.satellite_path, max_side=768)},
                })
            if c.streetview_path and Path(c.streetview_path).exists():
                user_content.append({"type": "text", "text": f"Candidate #{i} nearby street view:"})
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": _encode_clean_image(c.streetview_path, max_side=768)},
                })

        obj = self._chat_json(_L3_SYSTEM_PROMPT, user_content)
        ranked_items = obj.get("candidates") or []
        by_idx = {i: c for i, c in enumerate(candidates, start=1)}
        reranked: list[Candidate] = []
        used: set[int] = set()

        for item in ranked_items:
            idx = int(item.get("index", 0))
            if idx not in by_idx or idx in used:
                continue
            used.add(idx)
            base = by_idx[idx]
            conf = max(0.0, min(1.0, float(item.get("confidence", base.prob))))
            reranked.append(
                Candidate(
                    lat=base.lat,
                    lon=base.lon,
                    prob=round(conf, 4),
                    place=base.place,
                    source="vlm_verified",
                    radius_km=estimate_uncertainty_radius_km(conf),
                    reason=str(item.get("reason", base.reason)),
                    satellite_path=base.satellite_path,
                    streetview_path=base.streetview_path,
                )
            )

        # 未被模型提及的候选保留在末尾，避免信息丢失
        for idx, base in by_idx.items():
            if idx not in used:
                reranked.append(base)
        reranked.sort(key=lambda c: c.prob, reverse=True)
        return reranked, str(obj.get("verification_summary", ""))
