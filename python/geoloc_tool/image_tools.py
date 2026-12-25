"""纯 Pillow 轻量局部裁剪放大取证工具（GeoVista 启发，仅供 VLM / 人工按需调用）。

V2 消融教训（必须遵守）：
    - 对低置信图盲目执行 2×2 全量切块 OCR 并喂给规则地理编码器，不仅慢 4.9×，而且在 n=120 上
      新增 0 个 25 km 真命中、反增假阳性；
    - 正确用法是将其作为按需取证工具暴露给 VLM / 人工侦探：当模型在原图里发现远景路牌、车牌、
      门牌号或建筑铭文时，主动传入归一化框 [x1, y1, x2, y2] 放大精读。
"""
import math
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from .geoclip_engine import load_clean_rgb
from .map_tools import get_cache_dir

MIN_BOX_SPAN = 0.02
MIN_CROP_PIXELS = 8
MAX_OUTPUT_LONG_EDGE = 2048


def _sanitize_stem(stem: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_")
    return (cleaned or "img")[:32]


def _validate_box(box: list[float] | tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("box 必须是长度为 4 的归一化坐标 [x1, y1, x2, y2]（范围 0~1）")
    vals: list[float] = []
    for v in box:
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError("box 坐标必须为有限数值")
        vals.append(fv)
    x1, y1, x2, y2 = vals
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError(f"box 必须满足 0 <= x1 < x2 <= 1 且 0 <= y1 < y2 <= 1，收到: {vals}")
    if (x2 - x1) < MIN_BOX_SPAN or (y2 - y1) < MIN_BOX_SPAN:
        raise ValueError(f"裁剪区域过小（宽高均须 >= {MIN_BOX_SPAN}），收到: {vals}")
    return x1, y1, x2, y2


def crop_and_zoom(
    image_path: str | Path,
    box: list[float] | tuple[float, float, float, float],
    min_long_edge: int = 960,
    max_long_edge: int = MAX_OUTPUT_LONG_EDGE,
    cache_dir: Path | None = None,
    run_ocr: bool = False,
    ocr_engine: Any = None,
    ocr_min_score: float = 0.50,
) -> dict[str, Any]:
    """按归一化坐标裁剪局部并双三次放大，剥离 EXIF 后存入缓存 crops/ 目录。"""
    img_path = Path(image_path)
    if not img_path.exists() or not img_path.is_file():
        raise FileNotFoundError(f"找不到图片文件: {image_path}")

    x1, y1, x2, y2 = _validate_box(box)

    min_edge = max(64, min(MAX_OUTPUT_LONG_EDGE, int(min_long_edge)))
    max_edge = max(min_edge, min(MAX_OUTPUT_LONG_EDGE, int(max_long_edge)))

    clean_rgb = load_clean_rgb(img_path)
    w, h = clean_rgb.size

    px1 = max(0, min(w - 1, int(round(x1 * w))))
    py1 = max(0, min(h - 1, int(round(y1 * h))))
    px2 = max(px1 + 1, min(w, int(round(x2 * w))))
    py2 = max(py1 + 1, min(h, int(round(y2 * h))))

    cw, ch = px2 - px1, py2 - py1
    if cw < MIN_CROP_PIXELS or ch < MIN_CROP_PIXELS:
        raise ValueError(f"裁剪后的像素尺寸过小 ({cw}x{ch})，至少需要 {MIN_CROP_PIXELS}x{MIN_CROP_PIXELS}")

    cropped = clean_rgb.crop((px1, py1, px2, py2))
    cur_long = max(cw, ch)
    scale = 1.0
    if cur_long < min_edge:
        scale = min_edge / float(cur_long)
    elif cur_long > max_edge:
        scale = max_edge / float(cur_long)

    if abs(scale - 1.0) > 1e-3:
        out_w = max(1, int(round(cw * scale)))
        out_h = max(1, int(round(ch * scale)))
        cropped = cropped.resize((out_w, out_h), Image.Resampling.BICUBIC)
    else:
        out_w, out_h = cw, ch

    out_dir = Path(cache_dir or get_cache_dir()) / "crops"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _sanitize_stem(img_path.stem)
    out_path = out_dir / f"crop_{stem}_{uuid4().hex[:8]}.jpg"
    cropped.save(out_path, format="JPEG", quality=92)

    result: dict[str, Any] = {
        "available": True,
        "path": str(out_path.resolve()),
        "exif_stripped": True,
        "source_size": [w, h],
        "crop_box_norm": [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)],
        "crop_box_px": [px1, py1, px2, py2],
        "output_size": [out_w, out_h],
        "scale_factor": round(scale, 3),
    }

    if run_ocr:
        if ocr_engine is None or not getattr(ocr_engine, "is_available", lambda: True)():
            result["ocr_items"] = []
            result["ocr_warning"] = "未安装 RapidOCR，仅返回放大裁剪图供视觉阅读"
        else:
            items = ocr_engine.extract(out_path, min_score=float(ocr_min_score), max_items=12)
            result["ocr_items"] = [{"text": it.text, "score": it.score, "area": it.area} for it in items]

    return result
