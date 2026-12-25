"""M1 核心模块单元测试（仅用标准库 unittest，无需联网或加载大模型）。

运行：
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_m1_core.py -v
"""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from geoloc_tool.coords import (
    gcj02_to_wgs84,
    haversine_km,
    latlon_to_tile,
    wgs84_to_gcj02,
)
from geoloc_tool.geoclip_engine import load_clean_rgb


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


if __name__ == "__main__":
    unittest.main()
