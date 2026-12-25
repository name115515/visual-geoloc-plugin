"""本地轻量 OCR 引擎封装（基于 RapidOCR / ONNXRuntime）。

相比早期基线脚本 run_ocr_fallback.py 的改进：
    - 取消 len(text) <= 24 的硬截断，保留完整的长横幅与路牌地址（修复荆州横幅漏检）；
    - 先经 load_clean_rgb() 剥离 EXIF 并统一转 BGR 数组给 RapidOCR。
"""
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np

from .geoclip_engine import load_clean_rgb
from .schemas import OCRItem

# 纯数字、纯标点或空白噪声（如 "100", "2026", "()"）
_NOISE_ONLY_RE = re.compile(r"^[\d\s\W_]+$")


class OCREngine:
    """懒加载的 RapidOCR 封装。"""

    def __init__(self):
        self._ocr = None

    @staticmethod
    def is_available() -> bool:
        """零导入开销探测本地 RapidOCR 依赖是否就绪。"""
        return importlib.util.find_spec("rapidocr_onnxruntime") is not None

    def _ensure_loaded(self) -> None:
        if self._ocr is not None:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR
        except ModuleNotFoundError as e:
            raise RuntimeError(
                "当前为轻量独立环境，未安装本地 OCR 依赖（rapidocr-onnxruntime）。\n"
                f"如需启用本地文字识别，请运行：\n"
                f"  \"{sys.executable}\" -m pip install --no-cache-dir --disable-pip-version-check rapidocr-onnxruntime"
            ) from e

        self._ocr = RapidOCR()

    def extract(
        self,
        image_path: str | Path,
        min_score: float = 0.55,
        max_items: int = 12,
    ) -> list[OCRItem]:
        """提取图片中置信度 >= min_score 的文字，按“文本框面积 × 置信度”降序排列。"""
        self._ensure_loaded()
        clean_rgb = load_clean_rgb(image_path)
        # RapidOCR 底层基于 OpenCV，默认通道顺序为 BGR
        arr_bgr = np.asarray(clean_rgb)[:, :, ::-1].copy()

        result, _ = self._ocr(arr_bgr)
        items: list[OCRItem] = []
        for entry in (result or []):
            box, text, score = entry
            text_clean = str(text).strip()
            score_f = float(score)
            if score_f < min_score or len(text_clean) < 2 or _NOISE_ONLY_RE.match(text_clean):
                continue
            xs = [float(pt[0]) for pt in box]
            ys = [float(pt[1]) for pt in box]
            area = max(0.0, (max(xs) - min(xs)) * (max(ys) - min(ys)))
            items.append(OCRItem(text=text_clean, score=round(score_f, 3), area=round(area, 1)))

        items.sort(key=lambda it: it.area * it.score, reverse=True)
        return items[:max_items]
