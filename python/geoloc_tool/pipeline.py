"""四级漏斗定位编排器（L0 → L1 → L2 → L3）。

支持 4 个正交模式（VALID_MODES）：
    auto    L0 EXIF → L1 校准 GeoCLIP 快路径（>=0.80）→ L1.5 RapidOCR → L2 VLM（或无 Key 自动降级本地）→ L3 核验
    local   L0 EXIF → L1 校准 GeoCLIP 快路径 → L1.5 RapidOCR → L2 本地 OCR + 地理编码（不调 VLM）
    vlm     L0 EXIF → 跳过 L1/L1.5（零本地 GeoCLIP/RapidOCR 依赖）→ 纯图像 L2 VLM → 低置信 L3 核验
    hybrid  L0 EXIF → L1 GeoCLIP（不短路）→ L1.5 RapidOCR → L2 融合 VLM（传入先验）→ L3 核验
"""
import re
from pathlib import Path
from typing import Callable

from .coords import estimate_uncertainty_radius_km, haversine_km
from .exif_tools import extract_exif_info
from .geoclip_engine import DEFAULT_FASTPATH_THRESHOLD, DEFAULT_TEMPERATURE, GeoCLIPEngine
from .map_tools import fetch_satellite_view, fetch_streetview, geocode_place
from .ocr_engine import OCREngine
from .schemas import Candidate, LocateResult, OCRItem
from .vlm_client import VLMClient

VALID_MODES = ("auto", "local", "vlm", "hybrid")
L1_FASTPATH_THRESHOLD = DEFAULT_FASTPATH_THRESHOLD  # 0.80
L2_CONFIDENT_THRESHOLD = 0.65

# 通用中文/英文地名与设施关键词（不针对任何具体测试城市硬编码）
_ZH_GEO_KW = re.compile(r"(站|路|街|广场|鼓楼|府衙|桥|山|湖|市|县|区|大道|图书馆|博物馆|國書馆|国書馆|公园)")
# 非贪婪切分：避免把 "地址：廖子河路蓝特灯饰城对面" 误吞成 "廖子河路蓝特灯饰城"
_ZH_SEGMENT_RE = re.compile(
    r"([\u4e00-\u9fff]{2,6}?(?:大道|路|街|广场|火车站|站|图书馆|博物馆|鼓楼|府衙|公园|中学|大学))"
)
# 常见路牌方位后缀归一化（如 "登峰大道（北）" / "HONGDU AVE.(E)" -> "登峰大道" / "HONGDU AVE"）
_DIR_SUFFIX_RE = re.compile(
    r"[\s]*[（(]\s*(?:东|南|西|北|东北|东南|西北|西南|N|S|E|W|NE|NW|SE|SW)\.?[）)]\s*$",
    re.IGNORECASE,
)
_EN_STREET_RE = re.compile(r"\b(ST\.?|STREET|AVE\.?|AVENUE|RD\.?|ROAD|BLVD\.?|SQ\.?|SQUARE|LN\.?|DR\.?)\b", re.IGNORECASE)
_STREET_QUERY_RE = re.compile(r"(路|街|大道|\bST\.?\b|\bSTREET\b|\bAVE\.?\b|\bRD\.?\b|\bROAD\b)", re.IGNORECASE)
_BAD_STREET_OSM_VALUES = {"restaurant", "cafe", "bar", "pub", "fast_food", "bakery", "ice_cream"}
# 过于泛化的车站/提示标语残词（单独拿去地理编码极易误配）
_GENERIC_STOP_TERMS = {"进站口", "出站口", "售票处", "停车场", "出口", "入口", "卫生间", "洗手间", "公园", "广场"}
CONSENSUS_MAX_DIST_KM = 15.0


def _clean_ocr_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _strip_direction_qualifiers(text: str) -> str:
    cleaned = _clean_ocr_text(text)
    cleaned = _DIR_SUFFIX_RE.sub("", cleaned).strip(" .,;:，。；：")
    return cleaned


def extract_ocr_geo_queries(ocr_items: list[OCRItem], max_queries: int = 4) -> list[str]:
    """从 OCR 列表中清洗出适合地理编码的候选地名查询词。

    关键改进（直接解决基线实验中的 3 个痛点）：
        1. 长横幅非贪婪拆解：从 "地址：廖子河路蓝特灯饰城对面（天桥前行100米）电话" 准确切出 "廖子河路"；
        2. 路牌方位括号归一化去重："登峰大道（北）" / "登峰大道（南）" 合并为 "登峰大道"，释放查询名额；
        3. 过滤截断英文残词与通用指示标语（如长度 < 7 的 "SON ST"）。
    """
    raw_cands: list[str] = []

    for it in ocr_items:
        t = _strip_direction_qualifiers(it.text)
        if len(t) < 2 or t in _GENERIC_STOP_TERMS:
            continue

        # 情况 1：本身就是简短地名/站名/路牌
        if len(t) <= 20:
            if _ZH_GEO_KW.search(t):
                # 排除类似 "贝西进站口" 这种明显带“进站口/出站口”且含混杂前缀的短残词
                if t.endswith(("进站口", "出站口", "售票处")) and len(t) <= 6:
                    continue
                raw_cands.append(t)
                continue
            if _EN_STREET_RE.search(t):
                # 过滤如 "SON ST"（len=6）这类被切框截断的短英文残片
                if len(t) >= 7:
                    raw_cands.append(t)
                continue

        # 情况 2：长横幅/地址行 -> 非贪婪切出核心道路/地名片段
        if len(t) > 12:
            stripped = re.sub(r"^(地址[:：\s]*)", "", t)
            for m in _ZH_SEGMENT_RE.finditer(stripped):
                seg = _strip_direction_qualifiers(m.group(1))
                # 防止前缀仍残留“地址”或“位于”
                seg = re.sub(r"^(?:地址|位于|紧邻|对面)", "", seg).strip()
                if len(seg) >= 3 and seg not in _GENERIC_STOP_TERMS:
                    raw_cands.append(seg)

    # 去重并保持高显眼度顺序
    deduped: list[str] = []
    seen: set[str] = set()
    for q in raw_cands:
        key = re.sub(r"\s+", "", q).lower()
        if key not in seen:
            seen.add(key)
            deduped.append(q)

    # 如果前两条都是较长英文路名，先试一次交叉路口拼接
    final_queries: list[str] = []
    if len(deduped) >= 2 and _EN_STREET_RE.search(deduped[0]) and _EN_STREET_RE.search(deduped[1]):
        final_queries.append(f"{deduped[0]} {deduped[1]}")
    for q in deduped:
        if q not in final_queries:
            final_queries.append(q)
    return final_queries[:max_queries]


def is_valid_geocode_hit(query: str, hit: dict) -> bool:
    """POI 类型过滤：当查询明显是道路/路牌时，拒绝餐馆/咖啡馆等假命中。"""
    if _STREET_QUERY_RE.search(query):
        osm_key = str(hit.get("osm_key", "")).lower()
        osm_val = str(hit.get("osm_value", "")).lower()
        if osm_key == "amenity" and osm_val in _BAD_STREET_OSM_VALUES:
            return False
    return True


def _dedup_candidates_km(candidates: list[Candidate], min_sep_km: float = 5.0, limit: int = 3) -> list[Candidate]:
    """保留相互距离 >= min_sep_km 的前 limit 个候选，避免 L3 对同一个点拉 3 次卫星图。"""
    picked: list[Candidate] = []
    for c in candidates:
        if any(haversine_km(c.lat, c.lon, p.lat, p.lon) < min_sep_km for p in picked):
            continue
        picked.append(c)
        if len(picked) >= limit:
            break
    return picked


class GeoLocatorPipeline:
    """四级漏斗定位管道（支持依赖注入以便单元测试 Mock）。"""

    def __init__(
        self,
        geoclip_engine: GeoCLIPEngine | None = None,
        ocr_engine: OCREngine | None = None,
        vlm_client: VLMClient | None = None,
        geocode_fn: Callable[..., list[dict]] | None = None,
        satellite_fn: Callable[..., dict] | None = None,
        streetview_fn: Callable[..., dict] | None = None,
        exif_fn: Callable[[str | Path], dict] | None = None,
    ):
        self.geoclip = geoclip_engine or GeoCLIPEngine()
        self.ocr = ocr_engine or OCREngine()
        self.vlm = vlm_client or VLMClient()
        self.geocode_fn = geocode_fn or geocode_place
        self.satellite_fn = satellite_fn or fetch_satellite_view
        self.streetview_fn = streetview_fn or fetch_streetview
        self.exif_fn = exif_fn or extract_exif_info

    def _attach_top1_satellite(self, result: LocateResult, zoom: int = 16) -> None:
        if not result.candidates:
            return
        t1 = result.candidates[0]
        if t1.satellite_path:
            return
        sat = self.satellite_fn(t1.lat, t1.lon, zoom=zoom)
        if sat.get("available"):
            t1.satellite_path = sat.get("path")
        else:
            result.notes.append(f"卫星图拉取未成功: {sat.get('tiles_ok', 0)}/{sat.get('tiles_total', 0)}")

    def _run_vlm_l2_l3(
        self,
        img_path: Path,
        target_res: LocateResult,
        ocr_items: list[OCRItem],
        geo_candidates: list[Candidate],
        result_mode: str,
        enable_l3: bool,
        attach_satellite: bool,
        zoom: int,
    ) -> LocateResult:
        """统一执行 L2 VLM 推理与可选 L3 低置信多候选卫星/街景核验。"""
        vlm_cands, clues = self.vlm.analyze_image(img_path, ocr_items, geo_candidates)
        if clues:
            target_res.notes.append(f"L2 关键线索: {clues}")
        target_res.candidates = vlm_cands
        target_res.mode = result_mode
        target_res.estimated_radius_km = estimate_uncertainty_radius_km(vlm_cands[0].prob)

        if vlm_cands[0].prob >= L2_CONFIDENT_THRESHOLD or not enable_l3:
            target_res.route_stage = "L2_vlm_confident"
            if attach_satellite:
                self._attach_top1_satellite(target_res, zoom=zoom)
            return target_res

        # ==================== L3：低置信多候选卫星/街景核验 ====================
        verify_pool = _dedup_candidates_km(vlm_cands, min_sep_km=5.0, limit=3)
        refs_ok = 0
        for c in verify_pool:
            sat = self.satellite_fn(c.lat, c.lon, zoom=zoom)
            if sat.get("available"):
                c.satellite_path = sat.get("path")
                refs_ok += 1
            sv = self.streetview_fn(c.lat, c.lon)
            if sv.get("available"):
                c.streetview_path = sv.get("path")
                refs_ok += 1

        if refs_ok > 0:
            verified_cands, summary = self.vlm.verify_with_references(img_path, verify_pool)
            target_res.candidates = verified_cands
            target_res.route_stage = "L3_vlm_verified"
            target_res.estimated_radius_km = estimate_uncertainty_radius_km(verified_cands[0].prob)
            if summary:
                target_res.notes.append(f"L3 核验结论: {summary}")
        else:
            target_res.route_stage = "L2_vlm_low_conf"
            target_res.notes.append("L3 未获取到可用参考影像，保留 L2 排序")

        if attach_satellite:
            self._attach_top1_satellite(target_res, zoom=zoom)
        return target_res

    def locate(
        self,
        image_path: str | Path,
        use_exif: bool = True,
        mode: str = "auto",
        enable_l3: bool = True,
        attach_satellite: bool = False,
        top_k: int = 5,
        zoom: int = 16,
    ) -> LocateResult:
        """执行 L0 → L1 → L1.5 → L2 → L3 四级漏斗定位（mode='vlm' 完全跳过 L1/L1.5）。"""
        if mode not in VALID_MODES:
            raise ValueError(f"不支持的定位模式: {mode!r}，可选值为 {VALID_MODES}")

        img_path = Path(image_path)
        notes: list[str] = []

        # ==================== L0：第一步先尝试读取 EXIF / GPS ====================
        exif_info = dict(self.exif_fn(img_path))
        if exif_info.get("has_gps") and use_exif:
            exif_info["used_for_shortcut"] = True
            lat, lon = float(exif_info["lat"]), float(exif_info["lon"])
            detail = "直接读取原图 EXIF GPS 坐标"
            if exif_info.get("camera"):
                detail += f"（{exif_info['camera']}）"
            res = LocateResult(
                image_path=str(img_path),
                exif_stripped=False,
                mode="exif",
                route_stage="L0_exif_gps",
                candidates=[
                    Candidate(
                        lat=lat,
                        lon=lon,
                        prob=1.0,
                        place="EXIF GPS 原始拍摄坐标",
                        source="exif_gps",
                        radius_km=0.05,
                        reason=detail,
                    )
                ],
                estimated_radius_km=0.05,
                exif_info=exif_info,
                notes=["L0 命中原图 EXIF GPS，直接短路径返回（跳过视觉模型）"],
            )
            if attach_satellite:
                self._attach_top1_satellite(res, zoom=zoom)
            return res

        if exif_info.get("has_gps") and not use_exif:
            notes.append("L0 检测到 EXIF GPS，但已按盲测要求忽略并彻底剥离元数据")
        elif exif_info.get("has_exif"):
            notes.append("L0 读取到基础 EXIF，但无有效 GPS 坐标，已剥离元数据进入视觉定位")
        else:
            notes.append("L0 未检测到 EXIF 元数据，进入纯视觉定位")

        # ==================== 纯 VLM 独立路径：跳过 L1 GeoCLIP 与 L1.5 RapidOCR ====================
        if mode == "vlm":
            if not self.vlm.is_configured:
                raise RuntimeError(
                    "纯 VLM 模式（mode='vlm'）需要配置环境变量 VLM_API_KEY 和 VLM_MODEL；"
                    "如需本地视觉降级，请改用 mode='auto' 或 mode='local'。"
                )
            pure_res = LocateResult(
                image_path=str(img_path),
                exif_stripped=True,
                mode="vlm_only",
                route_stage="L2_vlm_pending",
                exif_info=exif_info,
                notes=notes + ["纯 VLM 模式：已跳过本地 GeoCLIP 与 RapidOCR，直接进入 L2 多模态推理"],
            )
            return self._run_vlm_l2_l3(
                img_path,
                pure_res,
                ocr_items=[],
                geo_candidates=[],
                result_mode="vlm_only",
                enable_l3=enable_l3,
                attach_satellite=attach_satellite,
                zoom=zoom,
            )

        # ==================== 探测本地 GeoCLIP 可用性（支持轻量独立插件） ====================
        geoclip_avail = getattr(self.geoclip, "is_available", lambda: True)()
        ocr_avail = getattr(self.ocr, "is_available", lambda: True)()

        if not geoclip_avail:
            if mode == "local":
                raise RuntimeError(
                    "当前为轻量独立环境，未安装本地 GeoCLIP 依赖（torch / geoclip），无法运行 mode='local'。"
                    "请配置 VLM_API_KEY / VLM_MODEL 后改用 mode='vlm'，或按提示安装本地视觉可选依赖。"
                )
            if self.vlm.is_configured:
                notes.append("当前为轻量独立环境（未安装 GeoCLIP），已跳过 L1 直接进入 L2 VLM 推理")
                ocr_items = self.ocr.extract(img_path) if ocr_avail else []
                if not ocr_avail:
                    notes.append("未安装 RapidOCR，以纯图像模式调用 VLM")
                lite_res = LocateResult(
                    image_path=str(img_path),
                    exif_stripped=True,
                    mode="vlm_only" if not ocr_items else "hybrid_vlm",
                    route_stage="L2_vlm_pending",
                    exif_info=exif_info,
                    ocr_items=ocr_items,
                    notes=notes,
                )
                return self._run_vlm_l2_l3(
                    img_path,
                    lite_res,
                    ocr_items=ocr_items,
                    geo_candidates=[],
                    result_mode="vlm_only" if not ocr_items else "hybrid_vlm",
                    enable_l3=enable_l3,
                    attach_satellite=attach_satellite,
                    zoom=zoom,
                )
            raise RuntimeError(
                "当前为轻量独立环境：既未安装本地 GeoCLIP（torch / geoclip），也未配置 VLM_API_KEY / VLM_MODEL。"
                "请在环境中配置 VLM_API_KEY + VLM_MODEL（可免装 PyTorch 直接定位），"
                "或安装可选本地依赖启用离线 GeoCLIP/RapidOCR。"
            )

        # ==================== L1：GeoCLIP 校准检索（快路径） ====================
        geo_res = self.geoclip.predict(
            img_path,
            top_k=top_k,
            temperature=DEFAULT_TEMPERATURE,
            fastpath_threshold=L1_FASTPATH_THRESHOLD,
        )
        geo_res.exif_info = exif_info
        geo_res.notes = notes + geo_res.notes

        if geo_res.calibrated_prob_25km >= L1_FASTPATH_THRESHOLD and mode != "hybrid":
            if attach_satellite:
                self._attach_top1_satellite(geo_res, zoom=zoom)
            return geo_res

        # ==================== L1.5：本地 RapidOCR 提取完整文字 ====================
        if ocr_avail:
            ocr_items = self.ocr.extract(img_path)
        else:
            ocr_items = []
            geo_res.notes.append("未安装 RapidOCR，已跳过 L1.5 文字提取")
        geo_res.ocr_items = ocr_items

        # ==================== L2：VLM 多模态推理（有 Key）或本地降级 ====================
        use_vlm = mode in ("auto", "hybrid") and self.vlm.is_configured
        if use_vlm:
            try:
                return self._run_vlm_l2_l3(
                    img_path,
                    geo_res,
                    ocr_items=ocr_items,
                    geo_candidates=geo_res.candidates,
                    result_mode="hybrid_vlm",
                    enable_l3=enable_l3,
                    attach_satellite=attach_satellite,
                    zoom=zoom,
                )
            except Exception as e:
                geo_res.notes.append(f"L2 VLM 调用失败，已降级为本地 OCR 分支: {e}")

        elif mode == "hybrid" and not self.vlm.is_configured:
            geo_res.notes.append("hybrid 模式未配置 VLM_API_KEY / VLM_MODEL，已自动降级为纯本地模式")

        # ==================== L2 本地降级：清洗 OCR + 多路牌空间共现 + POI 过滤 ====================
        geo_res.mode = "local_fallback"
        queries = extract_ocr_geo_queries(ocr_items)
        t1 = geo_res.candidates[0] if geo_res.candidates else None
        rescued_cand: Candidate | None = None

        if t1 is not None and queries:
            valid_hits_by_query: list[tuple[str, list[dict]]] = []
            for q in queries:
                hits = self.geocode_fn(
                    q,
                    bias_lat=t1.lat,
                    bias_lon=t1.lon,
                    max_dist_km=2000.0,
                    limit=5,
                )
                good_hits: list[dict] = []
                for h in hits:
                    if not is_valid_geocode_hit(q, h):
                        geo_res.notes.append(
                            f"POI 过滤拒绝假命中: '{q}' -> {h.get('display_name')} ({h.get('osm_value')})"
                        )
                        continue
                    good_hits.append(h)
                if good_hits:
                    valid_hits_by_query.append((q, good_hits))

            # 优先查找多路牌空间共现（两条不同查询词命中点距离 <= 15 km，大幅压制同名道路跨省误配）
            best_pair = None
            best_pair_dist = float("inf")
            if len(valid_hits_by_query) >= 2:
                for i in range(len(valid_hits_by_query)):
                    q1, hits1 = valid_hits_by_query[i]
                    for j in range(i + 1, len(valid_hits_by_query)):
                        q2, hits2 = valid_hits_by_query[j]
                        for h1 in hits1:
                            for h2 in hits2:
                                d = float(haversine_km(float(h1["lat"]), float(h1["lon"]), float(h2["lat"]), float(h2["lon"])))
                                if d <= CONSENSUS_MAX_DIST_KM and d < best_pair_dist:
                                    best_pair_dist = d
                                    best_pair = (q1, h1, q2, h2)

            if best_pair is not None:
                q1, h1, q2, h2 = best_pair
                mid_lat = (float(h1["lat"]) + float(h2["lat"])) / 2.0
                mid_lon = (float(h1["lon"]) + float(h2["lon"])) / 2.0
                rescued_cand = Candidate(
                    lat=round(mid_lat, 5),
                    lon=round(mid_lon, 5),
                    prob=0.78,
                    place=str(h1.get("display_name", q1)),
                    source="ocr_consensus",
                    radius_km=10.0,
                    reason=(
                        f"多路牌共现锁定：'{q1}' 与 '{q2}' 命中点仅相距 {best_pair_dist:.1f} km"
                        f"（{h1.get('provider', 'geocoder')}）"
                    ),
                )
            elif valid_hits_by_query:
                q, hits = valid_hits_by_query[0]
                h = hits[0]
                rescued_cand = Candidate(
                    lat=round(float(h["lat"]), 5),
                    lon=round(float(h["lon"]), 5),
                    prob=0.60,
                    place=str(h.get("display_name", q)),
                    source="ocr_geocoded",
                    radius_km=25.0,
                    reason=f"OCR 地名 '{q}' 经 {h.get('provider', 'geocoder')} 命中（距先验 {h.get('dist_from_bias_km')} km）",
                )

        if rescued_cand is not None:
            geo_res.candidates = [rescued_cand] + geo_res.candidates[: max(0, top_k - 1)]
            geo_res.route_stage = "L2_local_ocr_rescued"
            geo_res.estimated_radius_km = rescued_cand.radius_km or 25.0
            geo_res.notes.append(f"本地 OCR 救援命中（{rescued_cand.source}）: {rescued_cand.place}")
        else:
            geo_res.route_stage = "L2_local_fallback"
            if queries:
                geo_res.notes.append(f"OCR 提取候选词 {queries} 但未命中有效地理编码，回退 GeoCLIP")

        if attach_satellite:
            self._attach_top1_satellite(geo_res, zoom=zoom)
        return geo_res


def to_eval_record(result: LocateResult, image_id: str | None = None) -> dict:
    """将 LocateResult 转换为 evaluate.py 可直接读取的标准 JSONL 行字典。"""
    img_path = Path(result.image_path)
    t1 = result.candidates[0] if result.candidates else Candidate(0.0, 0.0, 0.0)
    top1_prob = float(result.top1_prob_raw) if result.route_stage.startswith("L1_") else float(t1.prob)
    reg25 = float(result.region_prob_25km) if result.route_stage.startswith("L1_") else float(t1.prob)
    top10 = [
        {"lat": round(c.lat, 5), "lon": round(c.lon, 5), "prob": round(c.prob, 6)}
        for c in result.candidates[:10]
    ]
    return {
        "id": image_id or img_path.stem,
        "filename": img_path.name,
        "model": f"geoloc_tool:{result.mode}",
        "route_stage": result.route_stage,
        "top1_lat": round(t1.lat, 5),
        "top1_lon": round(t1.lon, 5),
        "top1_prob": round(top1_prob, 6),
        "top1_logit": 0.0,
        "region_prob_25km": round(reg25, 6),
        "region_prob_200km": round(reg25, 6),
        "pred_density_1km": result.pred_density_1km,
        "pred_density_25km": result.pred_density_25km,
        "logit_scale": result.temperature,
        "top10": top10,
    }
