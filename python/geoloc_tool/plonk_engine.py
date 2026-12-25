"""L1 第二可选视觉引擎：PLONK-YFCC（DINOv2-L/14-reg + 地球球面黎曼流匹配）。

为什么在 V2 研究后优先引入 PLONK-YFCC（而非 PLONK-OSV5M 或 StreetCLIP）：
    - 体量更小：磁盘 ~1.30 GB / 显存 ~1.34 GB（比 GeoCLIP 的 1.63 GB / 2.09 GB 更省）；
    - 单图广播加速：向 PlonkPipeline([img], batch_size=64) 传单张图，DINOv2 只算 1 次，
      K=64 颗球面粒子在 RTX 5060 上仅需 ~232 ms（只比 K=1 慢 7%）；
    - 精度互补强：中国热门城市 Acc@25 从 25% 提至 45%（中位误差缩小 7.7×），纯自然景观翻倍（20%→40%），
      且在微信压缩与高斯模糊下保持 0% 掉点。
"""
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np

from .coords import estimate_uncertainty_radius_km, haversine_km, spherical_weighted_centroid
from .geoclip_engine import load_clean_rgb
from .schemas import Candidate, LocateResult


def _default_cache_subdir(name: str) -> Path:
    data_dir = os.environ.get("GEOLOC_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir) / name
    return Path.home() / ".cache" / "geoloc" / name


# 必须在加载 DINOv2 / diff-plonk 前同时重定向 HF_HOME 与 TORCH_HOME，
# 否则 torch.hub.load 在 Windows 上尝试写用户目录 .cache/torch 可能触发 PermissionError。
os.environ.setdefault("HF_HOME", str(_default_cache_subdir("hf_cache")))
os.environ.setdefault("TORCH_HOME", str(_default_cache_subdir("torch_cache")))

DEFAULT_PLONK_REPO = "nicolas-dufour/PLONK_YFCC"
DEFAULT_PLONK_PARTICLES = 64
DEFAULT_PLONK_STEPS = 32
DEFAULT_PLONK_SEED = 2026
DEFAULT_PLONK_FASTPATH = 0.80


def calibrate_plonk_prob(
    raw_cluster_prob: float,
    spread_med_km: float,
    spread_p90_km: float | None = None,
) -> float:
    """对 PLONK 原始 25 km 粒子占比做温和保守校准，缓解雪山/云雾等假聚集过自信。

    设计说明（V2 研究第 6/9/10 节）：
        - 原始粒子占比 raw_cluster_prob 排序能力很强（Spearman ρ=0.687），但 ECE=0.0809 略偏乐观；
        - 使用温和幂次压缩 (p^1.15 * 0.92) 保持严格单调排序，并在尾部离散度极大（跨洲/跨半球散落）时
          叠加不确定度折扣，避免单点盲目覆盖高置信先验。
    """
    raw = float(raw_cluster_prob)
    if not math.isfinite(raw):
        return 0.0
    p = max(0.0, min(1.0, raw))
    if p <= 0.0:
        return 0.0
    cal = (p ** 1.15) * 0.92
    if spread_p90_km is not None and math.isfinite(float(spread_p90_km)):
        sp90 = float(spread_p90_km)
        if sp90 > 6000.0:
            cal *= 0.78
        elif sp90 > 2000.0:
            cal *= 0.88
    if math.isfinite(float(spread_med_km)) and float(spread_med_km) > 1500.0:
        cal *= 0.85
    return round(max(0.0, min(0.95, cal)), 6)


def extract_kde_modes(
    coords: np.ndarray,
    radius_km: float = 25.0,
    min_sep_km: float = 25.0,
    max_k: int = 5,
) -> tuple[list[dict], float, float]:
    """从 K 颗球面粒子中提取 25 km 密度众数（KDE Mode）与多峰 Top-K 候选。"""
    arr = np.asarray(coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        return [], 10000.0, 10000.0

    lats = arr[:, 0]
    lons = arr[:, 1]
    n = len(lats)

    dmat = haversine_km(lats[:, None], lons[:, None], lats[None, :], lons[None, :])
    counts = (dmat <= radius_km).sum(axis=1)
    # 邻居数量优先；平局时选到全局平均距离更紧致的粒子
    order = np.lexsort((dmat.mean(axis=1), -counts))

    used = np.zeros(n, dtype=bool)
    modes: list[dict] = []
    for idx in order:
        if used[idx]:
            continue
        in_cluster = dmat[idx] <= radius_km
        c_lat, c_lon = spherical_weighted_centroid(lats[in_cluster], lons[in_cluster])
        if any(haversine_km(c_lat, c_lon, m["lat"], m["lon"]) < min_sep_km for m in modes):
            used |= in_cluster
            continue
        raw_prob = float(in_cluster.sum() / n)
        modes.append({
            "lat": round(c_lat, 5),
            "lon": round(c_lon, 5),
            "raw_prob": round(raw_prob, 6),
            "count": int(in_cluster.sum()),
        })
        used |= in_cluster
        if len(modes) >= max_k:
            break

    if not modes:
        c_lat, c_lon = spherical_weighted_centroid(lats, lons)
        modes.append({"lat": round(c_lat, 5), "lon": round(c_lon, 5), "raw_prob": round(1.0 / n, 6), "count": 1})

    main_d = haversine_km(modes[0]["lat"], modes[0]["lon"], lats, lons)
    spread_med_km = float(np.median(main_d))
    spread_p90_km = float(np.quantile(main_d, 0.90))
    return modes, round(spread_med_km, 2), round(spread_p90_km, 2)


class PlonkEngine:
    """懒加载的 PLONK-YFCC 生成式球面流匹配定位引擎（可选依赖）。"""

    def __init__(
        self,
        repo_id: str = DEFAULT_PLONK_REPO,
        device: str | None = None,
    ):
        self._repo_id = repo_id
        self._requested_device = device
        self._device: str | None = None
        self._pipe = None

    @staticmethod
    def is_available() -> bool:
        """零导入开销探测本地 PLONK 依赖（torch + plonk）是否就绪。"""
        return (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("plonk") is not None
        )

    @staticmethod
    def install_hint() -> str:
        """返回安全安装 diff-plonk（避免降级 numpy/scipy）的推荐命令。"""
        return (
            f'"{sys.executable}" -m pip install --no-cache-dir --disable-pip-version-check '
            '"scipy>=1.15" geoopt geos torchdiffeq einops accelerate && '
            f'"{sys.executable}" -m pip install --no-cache-dir --disable-pip-version-check --no-deps diff-plonk'
        )

    def _ensure_loaded(self) -> None:
        if self._pipe is not None:
            return
        os.environ.setdefault("HF_HOME", str(_default_cache_subdir("hf_cache")))
        os.environ.setdefault("TORCH_HOME", str(_default_cache_subdir("torch_cache")))

        try:
            import torch
            from plonk import PlonkPipeline
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "当前环境未安装可选的 PLONK-YFCC 依赖（torch / diff-plonk）。\n"
                f"如需启用无库球面流匹配定位（对国内热门城市、自然景观及压缩/模糊图有显著提升），请运行：\n"
                f"  {self.install_hint()}"
            ) from e

        device = self._requested_device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._pipe = PlonkPipeline(self._repo_id, device=device)
        self._device = device

    def predict(
        self,
        image_path: str | Path,
        top_k: int = 5,
        num_particles: int = DEFAULT_PLONK_PARTICLES,
        num_steps: int = DEFAULT_PLONK_STEPS,
        radius_km: float = 25.0,
        min_cluster_sep_km: float = 25.0,
        seed: int = DEFAULT_PLONK_SEED,
        fastpath_threshold: float = DEFAULT_PLONK_FASTPATH,
    ) -> LocateResult:
        """执行零 EXIF 盲测球面流匹配采样，返回 KDE 众数 Top-K 与不确定度。"""
        self._ensure_loaded()
        import torch
        img_path = Path(image_path)
        clean_img = load_clean_rgb(img_path)

        k_particles = max(4, min(256, int(num_particles)))
        steps = max(4, min(100, int(num_steps)))
        gen = torch.Generator(device=self._device).manual_seed(int(seed))

        with torch.no_grad():
            # 关键性能技巧：传单张图 [clean_img] + batch_size=k_particles，
            # PlonkPipeline 只跑 1 次 DINOv2 视觉骨干再广播给 k 颗粒子（比复制图快 ~20×）。
            coords = self._pipe(
                [clean_img],
                batch_size=k_particles,
                num_steps=steps,
                generator=gen,
            )
            if hasattr(coords, "detach"):
                coords = coords.detach().cpu().numpy()

        modes, spread_med_km, spread_p90_km = extract_kde_modes(
            np.asarray(coords, dtype=np.float64),
            radius_km=radius_km,
            min_sep_km=min_cluster_sep_km,
            max_k=max(1, int(top_k)),
        )

        candidates: list[Candidate] = []
        for idx, m in enumerate(modes):
            c_prob = calibrate_plonk_prob(
                m["raw_prob"],
                spread_med_km if idx == 0 else spread_med_km * 1.25,
                spread_p90_km,
            )
            candidates.append(
                Candidate(
                    lat=m["lat"],
                    lon=m["lon"],
                    prob=c_prob,
                    source="plonk_yfcc",
                    radius_km=estimate_uncertainty_radius_km(c_prob),
                    reason=(
                        f"PLONK-YFCC {radius_km:.0f}km 粒子簇={m['count']}/{k_particles} "
                        f"(raw={m['raw_prob'] * 100:.1f}%, cal={c_prob * 100:.1f}%, "
                        f"中位离散={spread_med_km:.0f}km)"
                    ),
                )
            )

        top_raw = modes[0]["raw_prob"]
        top_cal = candidates[0].prob
        is_fast = top_cal >= fastpath_threshold and spread_med_km <= 35.0
        route_stage = "L1_plonk_fastpath" if is_fast else "L1_plonk_low_conf"

        notes = [
            f"engine=PLONK-YFCC ({self._repo_id})",
            f"device={self._device}, K={k_particles}, steps={steps}, spread_med={spread_med_km:.1f}km, spread_p90={spread_p90_km:.1f}km",
        ]
        if is_fast:
            notes.append(f"PLONK 校准 25km 簇置信度 {top_cal * 100:.1f}% >= {fastpath_threshold * 100:.0f}%，命中快路径")
        else:
            notes.append(f"PLONK 校准 25km 簇置信度 {top_cal * 100:.1f}%，建议结合 GeoCLIP/OCR/VLM 综合核验")

        return LocateResult(
            image_path=str(img_path),
            exif_stripped=True,
            mode="local_l1_plonk",
            route_stage=route_stage,
            candidates=candidates,
            top1_prob_raw=round(top_raw, 6),
            region_prob_25km=round(top_raw, 6),
            calibrated_prob_25km=round(top_cal, 6),
            plonk_prob_25km=round(top_cal, 6),
            plonk_spread_km=spread_med_km,
            estimated_radius_km=estimate_uncertainty_radius_km(top_cal),
            notes=notes,
        )
