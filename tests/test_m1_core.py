"""M1 核心模块单元测试（仅用标准库 unittest，无需联网或加载大模型）。

运行：
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_m1_core.py -v
"""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from geoloc_tool.coords import (
    gcj02_to_wgs84,
    haversine_km,
    latlon_to_tile,
    spherical_weighted_centroid,
    wgs84_to_gcj02,
)
from geoloc_tool.geoclip_engine import load_clean_rgb
from geoloc_tool.image_tools import crop_and_zoom
from geoloc_tool.plonk_engine import calibrate_plonk_prob, extract_kde_modes


class TestM1Core(unittest.TestCase):
    def test_haversine_known_distance(self):
        # 同点距离为 0
        self.assertAlmostEqual(haversine_km(39.9042, 116.4074, 39.9042, 116.4074), 0.0, places=6)
        # 北京 -> 上海 直线球面距离约 1068 km
        dist = haversine_km(39.9042, 116.4074, 31.2304, 121.4737)
        self.assertTrue(1058.0 <= dist <= 1078.0, f"Unexpected BJ-SH distance: {dist}")

    def test_gcj02_roundtrip_china(self):
        points = [
            (39.9042, 116.4074),  # 北京
            (31.2304, 121.4737),  # 上海
            (35.4078, 116.5778),  # 济宁
        ]
        for lat, lon in points:
            g_lat, g_lon = wgs84_to_gcj02(lat, lon)
            shift_m = haversine_km(lat, lon, g_lat, g_lon) * 1000.0
            self.assertTrue(50.0 <= shift_m <= 800.0, f"Unexpected shift {shift_m:.1f}m for {(lat, lon)}")

            b_lat, b_lon = gcj02_to_wgs84(g_lat, g_lon)
            err_m = haversine_km(lat, lon, b_lat, b_lon) * 1000.0
            self.assertLess(err_m, 5.0, f"Roundtrip error {err_m:.2f}m too large for {(lat, lon)}")

    def test_gcj02_identity_outside_china(self):
        for lat, lon in [(51.5007, -0.1246), (40.6892, -74.0445)]:
            self.assertEqual(wgs84_to_gcj02(lat, lon), (lat, lon))
            self.assertEqual(gcj02_to_wgs84(lat, lon), (lat, lon))

    def test_latlon_to_tile_bounds(self):
        tx, ty, fx, fy = latlon_to_tile(51.5007, -0.1246, zoom=16)
        n = 2 ** 16
        self.assertTrue(0 <= tx < n)
        self.assertTrue(0 <= ty < n)
        self.assertTrue(0.0 <= fx < 1.0)
        self.assertTrue(0.0 <= fy < 1.0)

    def test_load_clean_rgb_strips_exif(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "with_exif.jpg"
            img = Image.new("RGB", (64, 48), (120, 180, 220))
            exif = img.getexif()
            exif[0x010F] = "FakeCamera"   # Make 标签
            exif[0x0110] = "TestModelX"   # Model 标签
            img.save(src, format="JPEG", exif=exif.tobytes())

            # 先确认测试文件确实带上了 EXIF
            with Image.open(src) as check:
                self.assertGreater(len(check.getexif()), 0)

            clean = load_clean_rgb(src)
            self.assertEqual(clean.mode, "RGB")
            self.assertEqual(len(clean.getexif()), 0)

    def test_spherical_weighted_centroid_dateline_and_antipodal(self):
        # 跨越 ±180° 日界线的两点平均应靠近 180°/-180°，绝不能飞到 0° 本初子午线
        lat, lon = spherical_weighted_centroid([0.0, 0.0], [179.0, -179.0], [1.0, 1.0])
        self.assertAlmostEqual(lat, 0.0, places=5)
        self.assertAlmostEqual(abs(lon), 180.0, places=5)

        # 完全对跖且等权重时退回权重最大的首点，绝不出现 NaN
        lat_a, lon_a = spherical_weighted_centroid([0.0, 0.0], [0.0, 180.0], [1.0, 1.0])
        self.assertTrue(math.isfinite(lat_a) and math.isfinite(lon_a))
        self.assertAlmostEqual(lat_a, 0.0, places=5)

        # NaN 权重与形状不匹配安全处理
        lat_n, lon_n = spherical_weighted_centroid([10.0, 20.0], [30.0, 40.0], [float("nan"), 1.0])
        self.assertTrue(math.isfinite(lat_n) and math.isfinite(lon_n))
        with self.assertRaises(ValueError):
            spherical_weighted_centroid([10.0, 20.0], [30.0, 40.0], [[1.0], [2.0]])

    def test_extract_kde_modes_and_calibrate_plonk_prob(self):
        # 8 颗紧密聚在伦敦，2 颗散落在东京
        coords = np.array(
            [[51.5007 + 0.005 * i, -0.1246 + 0.005 * i] for i in range(8)]
            + [[35.6762, 139.6503], [35.6800, 139.6600]],
            dtype=np.float64,
        )
        modes, spread_med, spread_p90 = extract_kde_modes(coords, radius_km=25.0, min_sep_km=25.0, max_k=3)
        self.assertEqual(len(modes), 2)
        self.assertEqual(modes[0]["count"], 8)
        self.assertAlmostEqual(modes[0]["raw_prob"], 0.8, places=5)
        self.assertLess(spread_med, 5.0)
        self.assertGreater(spread_p90, 5000.0)

        # 校准保持单调性，并对极大离散度施加折扣
        c_low = calibrate_plonk_prob(0.3, spread_med_km=10.0, spread_p90_km=20.0)
        c_high = calibrate_plonk_prob(0.8, spread_med_km=10.0, spread_p90_km=20.0)
        c_wide = calibrate_plonk_prob(0.8, spread_med_km=2500.0, spread_p90_km=9000.0)
        self.assertEqual(calibrate_plonk_prob(0.0, 10.0), 0.0)
        self.assertGreater(c_high, c_low)
        self.assertLess(c_wide, c_high)

    def test_crop_and_zoom_exif_strip_validation_and_ocr_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "sign_exif.jpg"
            img = Image.new("RGB", (200, 150), (40, 100, 180))
            exif = img.getexif()
            exif[0x010F] = "SecretCam"
            img.save(src, format="JPEG", exif=exif.tobytes())

            cache_dir = Path(tmp) / "cache"
            res = crop_and_zoom(
                src,
                box=[0.1, 0.2, 0.6, 0.7],
                min_long_edge=960,
                cache_dir=cache_dir,
                run_ocr=True,
                ocr_engine=type("_NoOCR", (), {"is_available": staticmethod(lambda: False)})(),
            )
            self.assertTrue(res["available"])
            self.assertTrue(res["exif_stripped"])
            self.assertEqual(max(res["output_size"]), 960)
            self.assertEqual(res["ocr_items"], [])
            self.assertIn("ocr_warning", res)
            out_path = Path(res["path"])
            self.assertTrue(out_path.exists())
            with Image.open(out_path) as out_img:
                self.assertEqual(len(out_img.getexif()), 0)

            for bad_box in (
                [0.5, 0.1, 0.5, 0.5],           # x1 == x2
                [-0.1, 0.1, 0.5, 0.5],          # out of bounds
                [0.1, 0.1, 0.11, 0.5],          # too small span
                [float("nan"), 0.1, 0.5, 0.5],  # NaN
                [0.1, 0.2, 0.3],                # wrong length
            ):
                with self.assertRaises(ValueError):
                    crop_and_zoom(src, box=bad_box, cache_dir=cache_dir)


if __name__ == "__main__":
    unittest.main()
