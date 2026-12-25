"""M4 单元测试：FastAPI 本地地图工作台路由、上传校验、卫星按需接口与路径穿越防护。

运行：
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_m4_web.py -v
"""
import io
import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from geoloc_tool.exif_tools import build_gps_exif_bytes
from geoloc_tool.pipeline import GeoLocatorPipeline
from geoloc_tool.schemas import Candidate, LocateResult
from geoloc_tool.web_app import create_app


class _DummyGeoCLIP:
    def predict(self, image_path, **kwargs):
        return LocateResult(
            image_path=str(image_path),
            exif_stripped=True,
            mode="local_l1",
            route_stage="L1_geoclip_fastpath",
            candidates=[Candidate(lat=51.5007, lon=-0.1246, prob=0.92, place="Big Ben", source="geoclip", radius_km=10.0)],
            top1_prob_raw=0.02,
            region_prob_25km=0.90,
            calibrated_prob_25km=0.92,
            estimated_radius_km=10.0,
        )


class _DummyPlonk:
    def is_available(self):
        return False


class _DummyOCR:
    def extract(self, image_path):
        return []


class _DummyVLM:
    is_configured = False
    model = ""


def _make_jpeg_bytes(exif_bytes: bytes | None = None) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", (48, 48), (60, 120, 180))
    if exif_bytes:
        img.save(buf, format="JPEG", exif=exif_bytes)
    else:
        img.save(buf, format="JPEG")
    return buf.getvalue()


class TestM4Web(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.cache_dir = Path(self._tmp.name) / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        def fake_sat(lat, lon, zoom=16, grid=3):
            out = self.cache_dir / f"sat_{lat:.3f}_{lon:.3f}_z{zoom}.jpg"
            Image.new("RGB", (64, 64), (30, 80, 30)).save(out, format="JPEG")
            return {
                "available": True,
                "provider": "esri_world_imagery",
                "lat": lat,
                "lon": lon,
                "zoom": zoom,
                "grid": grid,
                "tiles_ok": 9,
                "tiles_total": 9,
                "path": str(out),
            }

        self.pipeline = GeoLocatorPipeline(
            geoclip_engine=_DummyGeoCLIP(),
            plonk_engine=_DummyPlonk(),
            ocr_engine=_DummyOCR(),
            vlm_client=_DummyVLM(),
            satellite_fn=fake_sat,
        )
        self.app = create_app(pipeline=self.pipeline, cache_dir=self.cache_dir)
        self.client = TestClient(self.app)

    def tearDown(self):
        self._tmp.cleanup()

    def test_index_and_health(self):
        r_idx = self.client.get("/")
        self.assertEqual(r_idx.status_code, 200)
        self.assertIn("GeoLoc Workbench", r_idx.text)
        self.assertIn("leaflet", r_idx.text.lower())

        r_hp = self.client.get("/api/health")
        self.assertEqual(r_hp.status_code, 200)
        hp = r_hp.json()
        self.assertEqual(hp["status"], "ok")
        self.assertEqual(hp["modes"], ["auto", "local", "vlm", "hybrid"])
        self.assertIn("geoclip_available", hp)
        self.assertIn("plonk_available", hp)
        self.assertIn("ocr_available", hp)
        self.assertIn("has_samples", hp)

    def test_samples_endpoint_with_temp_repo(self):
        repo_root = Path(self._tmp.name) / "repo"
        (repo_root / "dataset" / "images").mkdir(parents=True, exist_ok=True)
        (repo_root / "dataset" / "manifest.csv").write_text(
            "id,filename,region,tier,place_zh,true_lat,true_lon\n"
            "img_030,img_030.jpg,Global_Hot,T1,大本钟,51.5007,-0.1246\n",
            encoding="utf-8",
        )
        (repo_root / "dataset" / "images" / "img_030.jpg").write_bytes(_make_jpeg_bytes())

        app_with_samples = create_app(pipeline=self.pipeline, cache_dir=self.cache_dir, repo_root=repo_root)
        c = TestClient(app_with_samples)
        r_list = c.get("/api/samples")
        self.assertEqual(r_list.status_code, 200)
        samples = r_list.json()["samples"]
        self.assertEqual(len(samples), 1)
        # 绝不泄露真值坐标给前端
        self.assertNotIn("true_lat", samples[0])
        self.assertNotIn("true_lon", samples[0])

        r_run = c.post("/api/locate_sample", json={"sample_id": "img_030", "mode": "local", "use_exif": False})
        self.assertEqual(r_run.status_code, 200)
        self.assertEqual(r_run.json()["route_stage"], "L1_geoclip_fastpath")

        r_miss = c.post("/api/locate_sample", json={"sample_id": "unknown_999", "mode": "local"})
        self.assertEqual(r_miss.status_code, 404)

    def test_locate_l0_exif_and_query_image_fetch(self):
        img_bytes = _make_jpeg_bytes(build_gps_exif_bytes(39.9042, 116.4074, make="TestCam"))
        resp = self.client.post(
            "/api/locate",
            files={"file": ("bj.jpg", img_bytes, "image/jpeg")},
            data={"use_exif": "true", "mode": "auto", "attach_satellite": "false"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["route_stage"], "L0_exif_gps")
        self.assertAlmostEqual(data["candidates"][0]["lat"], 39.9042, delta=1e-4)
        self.assertTrue(data["query_image_url"].startswith("/api/cache/uploads/"))

        r_img = self.client.get(data["query_image_url"])
        self.assertEqual(r_img.status_code, 200)
        self.assertTrue(r_img.headers["content-type"].startswith("image/"))

        # 盲测 use_exif=false 上传含 GPS 原图 -> 返回并落盘的 query_image_url 必须已剥离 EXIF
        r_blind = self.client.post(
            "/api/locate",
            files={"file": ("bj_gps.jpg", img_bytes, "image/jpeg")},
            data={"use_exif": "false", "mode": "local", "attach_satellite": "false"},
        )
        self.assertEqual(r_blind.status_code, 200)
        self.assertTrue(r_blind.json()["exif_stripped"])
        saved_blind = self.cache_dir / r_blind.json()["query_image_url"].replace("/api/cache/", "")
        with Image.open(saved_blind) as im_b:
            self.assertEqual(len(im_b.getexif()), 0)

    def test_locate_mode_vlm_unconfigured_and_invalid_mode(self):
        img_bytes = _make_jpeg_bytes()
        r_vlm = self.client.post(
            "/api/locate",
            files={"file": ("plain.jpg", img_bytes, "image/jpeg")},
            data={"mode": "vlm", "use_exif": "false"},
        )
        self.assertEqual(r_vlm.status_code, 400)
        self.assertIn("VLM_API_KEY", r_vlm.json()["detail"])

        r_bad = self.client.post(
            "/api/locate",
            files={"file": ("plain.jpg", img_bytes, "image/jpeg")},
            data={"mode": "oops"},
        )
        self.assertEqual(r_bad.status_code, 400)

    def test_locate_with_satellite_and_ondemand_endpoint(self):
        img_bytes = _make_jpeg_bytes()
        r_loc = self.client.post(
            "/api/locate",
            files={"file": ("london.jpg", img_bytes, "image/jpeg")},
            data={"mode": "local", "use_exif": "false", "attach_satellite": "true"},
        )
        self.assertEqual(r_loc.status_code, 200)
        sat_url = r_loc.json()["candidates"][0]["satellite_url"]
        self.assertIsNotNone(sat_url)
        r_sat_img = self.client.get(sat_url)
        self.assertEqual(r_sat_img.status_code, 200)

        r_api = self.client.post("/api/satellite", json={"lat": 31.23, "lon": 121.47, "zoom": 16, "grid": 3})
        self.assertEqual(r_api.status_code, 200)
        self.assertTrue(r_api.json()["available"])
        self.assertTrue(r_api.json()["satellite_url"].startswith("/api/cache/"))

    def test_cache_path_traversal_blocked(self):
        (self.cache_dir / "secret.txt").write_text("top-secret", encoding="utf-8")
        r_trav = self.client.get("/api/cache/../../evaluate.py")
        self.assertNotEqual(r_trav.status_code, 200)

        r_enc = self.client.get("/api/cache/%2e%2e/%2e%2e/evaluate.py")
        self.assertNotEqual(r_enc.status_code, 200)

        r_txt = self.client.get("/api/cache/secret.txt")
        self.assertEqual(r_txt.status_code, 403)

    def test_crop_zoom_endpoint_and_traversal_block(self):
        img_bytes = _make_jpeg_bytes()
        r_loc = self.client.post(
            "/api/locate",
            files={"file": ("cropme.jpg", img_bytes, "image/jpeg")},
            data={"mode": "local", "use_exif": "false", "attach_satellite": "false"},
        )
        self.assertEqual(r_loc.status_code, 200)
        q_url = r_loc.json()["query_image_url"]
        subpath = q_url.replace("/api/cache/", "")

        r_zoom = self.client.post(
            "/api/crop_zoom",
            json={"cache_subpath": subpath, "box": [0.1, 0.1, 0.7, 0.8], "min_long_edge": 320},
        )
        self.assertEqual(r_zoom.status_code, 200)
        data = r_zoom.json()
        self.assertTrue(data["available"])
        self.assertTrue(data["crop_url"].startswith("/api/cache/crops/"))
        self.assertEqual(self.client.get(data["crop_url"]).status_code, 200)

        r_trav = self.client.post(
            "/api/crop_zoom",
            json={"cache_subpath": "../../evaluate.py", "box": [0.1, 0.1, 0.5, 0.5]},
        )
        self.assertIn(r_trav.status_code, (400, 403))


if __name__ == "__main__":
    unittest.main()
