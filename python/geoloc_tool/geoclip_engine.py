"""L1 核心视觉检索引擎：GeoCLIP + 25 km 空间区域聚合 + 标量温度缩放。

同时提供全局通用的纯像素图像加载器 load_clean_rgb()，确保任何输入都严格剥离 EXIF。
"""
import importlib.util
import os
import sys
from pathlib import Path

# 必须在导入 transformers / geoclip 之前指定缓存目录（优先尊重宿主环境变量）
def _default_hf_home() -> Path:
    data_dir = os.environ.get("GEOLOC_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir) / "hf_cache"
    return Path(__file__).resolve().parent.parent / ".hf_cache"


os.environ.setdefault("HF_HOME", str(_default_hf_home()))

import numpy as np
from PIL import Image, ImageOps

from .coords import estimate_uncertainty_radius_km, haversine_km
from .schemas import Candidate, LocateResult

# 来自 run_calibration_study.py 5 折分层交叉验证的最优温度均值
DEFAULT_TEMPERATURE = 1.4293
DEFAULT_FASTPATH_THRESHOLD = 0.80


def load_clean_rgb(image_path: str | Path) -> Image.Image:
    """读取图片并剥离全部 EXIF / GPS 元数据，返回纯 RGB 像素 Image 对象。"""
    path = Path(image_path)
    with Image.open(path) as raw:
        # 先依据 EXIF Orientation 把竖拍图摆正，再彻底丢弃全部元数据
        oriented = ImageOps.exif_transpose(raw).convert("RGB")
        # 兼容 Pillow 13/14：优先用 get_flattened_data()，避免 DeprecationWarning
        if hasattr(oriented, "get_flattened_data"):
            pixels = list(oriented.get_flattened_data())
        else:
            pixels = list(oriented.getdata())
        clean = Image.new("RGB", oriented.size)
        clean.putdata(pixels)
        assert len(clean.getexif()) == 0, f"EXIF 未完全剥离: {path}"
        return clean


class GeoCLIPEngine:
    """懒加载的 GeoCLIP 推理封装（模型与 10 万地点特征向量只算一次）。"""

    def __init__(self, device: str | None = None, batch_size: int = 16384):
        self._requested_device = device
        self._batch_size = batch_size
        self._device: str | None = None
        self._model = None
        self._gallery_feats = None
        self._gallery_lats: np.ndarray | None = None
        self._gallery_lons: np.ndarray | None = None
        self._logit_scale: float = 1.0

    @staticmethod
    def is_available() -> bool:
        """零导入开销探测本地 GeoCLIP 依赖（torch + geoclip）是否就绪。"""
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("geoclip") is not None
        )

    def _ensure_loaded(self) -> None:
        """首次调用 predict() 时才加载模型，避免 CLI 仅查 --help 时也等几秒钟。"""
        if self._model is not None:
            return

        try:
            import torch
            import torch.nn.functional as F
            from geoclip import GeoCLIP
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "当前为轻量独立环境，未安装本地 GeoCLIP 依赖（torch / geoclip）。\n"
                f"如需启用本地视觉检索，请运行：\n"
                f"  \"{sys.executable}\" -m pip install --no-cache-dir --disable-pip-version-check "
                "torch torchvision geoclip==1.3.0 transformers==4.57.1 \"huggingface-hub>=0.34.0,<1.0\"\n"
                "或者配置 VLM_API_KEY / VLM_MODEL 后直接使用 mode='vlm' 纯多模态模式。"
            ) from e

        device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = GeoCLIP().to(device).eval()

        gallery_gps = model.gps_gallery  # shape: (100000, 2)
        chunks = []
        with torch.no_grad():
            for i in range(0, len(gallery_gps), self._batch_size):
                feats = model.location_encoder(gallery_gps[i : i + self._batch_size])
                chunks.append(F.normalize(feats, dim=1))
            gallery_feats = torch.cat(chunks, dim=0)

        gallery_np = gallery_gps.cpu().numpy()
        self._device = device
        self._model = model
        self._gallery_feats = gallery_feats
        self._gallery_lats = gallery_np[:, 0]
        self._gallery_lons = gallery_np[:, 1]
        self._logit_scale = float(model.logit_scale.exp().item())

    def predict(
        self,
        image_path: str | Path,
        top_k: int = 5,
        radius_km: float = 25.0,
        temperature: float = DEFAULT_TEMPERATURE,
        min_cluster_sep_km: float = 25.0,
        fastpath_threshold: float = DEFAULT_FASTPATH_THRESHOLD,
    ) -> LocateResult:
        """对单张图片执行零 EXIF 盲测推理，返回带空间去重候选的 LocateResult。"""
        import torch
        import torch.nn.functional as F

        self._ensure_loaded()
        img_path = Path(image_path)
        clean_img = load_clean_rgb(img_path)

        with torch.no_grad():
            x = self._model.image_encoder.preprocess_image(clean_img).to(self._device)
            img_feat = F.normalize(self._model.image_encoder(x), dim=1)
            # (1, D) @ (D, 100000) -> (100000,)
            logits = self._logit_scale * (img_feat @ self._gallery_feats.t())[0]

            # 未校准原始概率（T=1.0）
            probs_t1 = logits.softmax(dim=-1).cpu().numpy()
            # 温度缩放校准概率（T=1.4293，压制过度锋利分布，降低 NLL/ECE）
            probs_cal = (logits / float(temperature)).softmax(dim=-1).cpu().numpy()

            # 为做贪心空间去重，先取前 2000 个最高分索引按序扫描
            pool_size = min(2000, len(probs_cal))
            order = torch.argsort(logits, descending=True)[:pool_size].cpu().numpy()

        top1_idx = int(order[0])
        top1_lat = float(self._gallery_lats[top1_idx])
        top1_lon = float(self._gallery_lons[top1_idx])
        top1_prob_raw = float(probs_t1[top1_idx])

        dists_top1 = haversine_km(top1_lat, top1_lon, self._gallery_lats, self._gallery_lons)
        region_prob_25km = float(probs_t1[dists_top1 <= radius_km].sum())
        calibrated_prob_25km = float(probs_cal[dists_top1 <= radius_km].sum())
        pred_density_1km = int((dists_top1 <= 1.0).sum())
        pred_density_25km = int((dists_top1 <= radius_km).sum())

        # 贪心空间去重：选出互距 >= min_cluster_sep_km 的 Top-K 代表候选点
        # 避免 Top-5 全是挤在同一个广场 50 米内的重复坐标
        selected_indices: list[int] = []
        candidates: list[Candidate] = []
        for idx in order:
            idx_int = int(idx)
            clat = float(self._gallery_lats[idx_int])
            clon = float(self._gallery_lons[idx_int])
            if any(
                haversine_km(clat, clon, c.lat, c.lon) < min_cluster_sep_km
                for c in candidates
            ):
                continue
            cdists = haversine_km(clat, clon, self._gallery_lats, self._gallery_lons)
            c_prob = float(probs_cal[cdists <= radius_km].sum())
            candidates.append(
                Candidate(
                    lat=round(clat, 5),
                    lon=round(clon, 5),
                    prob=round(c_prob, 6),
                    source="geoclip",
                    radius_km=estimate_uncertainty_radius_km(c_prob),
                    reason=f"{radius_km:.0f}km 校准区域概率={c_prob * 100:.1f}%",
                )
            )
            selected_indices.append(idx_int)
            if len(candidates) >= top_k:
                break

        est_radius = estimate_uncertainty_radius_km(calibrated_prob_25km)
        is_fast = calibrated_prob_25km >= fastpath_threshold
        route_stage = "L1_geoclip_fastpath" if is_fast else "L1_geoclip_low_conf"

        notes = [
            f"device={self._device}",
            f"cluster_sep_km={min_cluster_sep_km:.0f}",
        ]
        if is_fast:
            notes.append(f"校准 25km 区域概率 {calibrated_prob_25km * 100:.1f}% >= {fastpath_threshold * 100:.0f}%，命中快路径")
        else:
            notes.append(f"校准 25km 区域概率 {calibrated_prob_25km * 100:.1f}% < {fastpath_threshold * 100:.0f}%，建议升级 OCR/VLM 核验")

        return LocateResult(
            image_path=str(img_path),
            exif_stripped=True,
            mode="local_l1",
            route_stage=route_stage,
            candidates=candidates,
            top1_prob_raw=round(top1_prob_raw, 6),
            region_prob_25km=round(region_prob_25km, 6),
            calibrated_prob_25km=round(calibrated_prob_25km, 6),
            temperature=round(float(temperature), 4),
            pred_density_1km=pred_density_1km,
            pred_density_25km=pred_density_25km,
            estimated_radius_km=est_radius,
            notes=notes,
        )
