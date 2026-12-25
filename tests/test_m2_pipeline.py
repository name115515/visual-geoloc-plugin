"""M2 单元测试：L0 EXIF 优先检测、OCR 清洗与 POI 过滤、四级漏斗路由（无网络、无 GPU）。

运行：
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_m2_pipeline.py -v
"""
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from geoloc_tool.exif_tools import build_gps_exif_bytes, extract_exif_info
from geoloc_tool.pipeline import (
    GeoLocatorPipeline,
    extract_ocr_geo_queries,
    is_valid_geocode_hit,
)
from geoloc_tool.schemas import Candidate, LocateResult, OCRItem
from geoloc_tool.vlm_client import VLMClient


class _DummyGeoCLIP:
    def __init__(self, cal_prob: float):
        self.cal_prob = cal_prob
        self.calls = 0

    def predict(self, image_path, **kwargs):
        self.calls += 1
        stage = "L1_geoclip_fastpath" if self.cal_prob >= 0.80 else "L1_geoclip_low_conf"
        return LocateResult(
            image_path=str(image_path),
            exif_stripped=True,
            mode="local_l1",
            route_stage=stage,
            candidates=[Candidate(lat=40.7426, lon=-73.9878, prob=self.cal_prob, source="geoclip")],
            top1_prob_raw=0.01,
            region_prob_25km=self.cal_prob,
            calibrated_prob_25km=self.cal_prob,
            estimated_radius_km=10.0 if self.cal_prob >= 0.80 else 200.0,
        )


class _DummyOCR:
    def __init__(self, items=None):
        self.items = items or []
        self.calls = 0

    def extract(self, image_path):
        self.calls += 1
        return list(self.items)


class _DummyVLM:
    def __init__(self, configured: bool, l2_conf: float = 0.85):
        self.is_configured = configured
        self.l2_conf = l2_conf
        self.l2_calls = 0
        self.l3_calls = 0
        self.last_ocr = None
        self.last_geo = None

    def analyze_image(self, image_path, ocr_items=None, geo_cands=None):
        self.l2_calls += 1
        self.last_ocr = list(ocr_items or [])
        self.last_geo = list(geo_cands or [])
        return [
            Candidate(lat=36.08, lon=111.52, prob=self.l2_conf, place="Cand A", source="vlm"),
            Candidate(lat=38.94, lon=100.45, prob=0.25, place="Cand B", source="vlm"),
        ], "drum tower clue"

    def verify_with_references(self, image_path, cands):
        self.l3_calls += 1
        out = [
            Candidate(
                lat=cands[1].lat, lon=cands[1].lon, prob=0.78, place=cands[1].place,
                source="vlm_verified", satellite_path=cands[1].satellite_path,
            ),
            Candidate(
                lat=cands[0].lat, lon=cands[0].lon, prob=0.20, place=cands[0].place,
                source="vlm_verified", satellite_path=cands[0].satellite_path,
            ),
        ]
        return out, "satellite layout matches Cand B"


class TestM2Pipeline(unittest.TestCase):
    def test_exif_gps_extract_northern_and_southern(self):
        with tempfile.TemporaryDirectory() as tmp:
            bj_path = Path(tmp) / "bj.jpg"
            Image.new("RGB", (32, 32), (80, 120, 160)).save(
                bj_path, "JPEG", exif=build_gps_exif_bytes(39.9042, 116.4074, make="Canon")
            )
            bj = extract_exif_info(bj_path)
            self.assertTrue(bj["has_exif"])
            self.assertTrue(bj["has_gps"])
            self.assertAlmostEqual(bj["lat"], 39.9042, delta=1e-4)
            self.assertAlmostEqual(bj["lon"], 116.4074, delta=1e-4)
            self.assertIn("Canon", bj["camera"])

            sw_path = Path(tmp) / "sw.jpg"
            Image.new("RGB", (32, 32), (80, 120, 160)).save(
                sw_path, "JPEG", exif=build_gps_exif_bytes(-33.8568, -74.0445)
            )
            sw = extract_exif_info(sw_path)
            self.assertTrue(sw["has_gps"])
            self.assertAlmostEqual(sw["lat"], -33.8568, delta=1e-4)
            self.assertAlmostEqual(sw["lon"], -74.0445, delta=1e-4)

    def test_exif_null_island_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "zero.jpg"
            Image.new("RGB", (16, 16), (0, 0, 0)).save(
                p, "JPEG", exif=build_gps_exif_bytes(0.0, 0.0)
            )
            info = extract_exif_info(p)
            self.assertTrue(info["has_exif"])
            self.assertFalse(info["has_gps"])

    def test_pipeline_l0_shortcut_and_ignore_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gps.jpg"
            Image.new("RGB", (32, 32), (20, 40, 60)).save(
                p, "JPEG", exif=build_gps_exif_bytes(31.2304, 121.4737)
            )
            geo = _DummyGeoCLIP(cal_prob=0.95)
            pipe = GeoLocatorPipeline(geoclip_engine=geo, ocr_engine=_DummyOCR(), vlm_client=_DummyVLM(False))

            # 默认 use_exif=True -> L0 命中直接返回，不调用 GeoCLIP
            r1 = pipe.locate(p, use_exif=True)
            self.assertEqual(r1.route_stage, "L0_exif_gps")
            self.assertFalse(r1.exif_stripped)
            self.assertTrue(r1.exif_info["used_for_shortcut"])
            self.assertEqual(geo.calls, 0)

            # use_exif=False -> 跳过 L0，进入 L1
            r2 = pipe.locate(p, use_exif=False)
            self.assertEqual(r2.route_stage, "L1_geoclip_fastpath")
            self.assertTrue(r2.exif_stripped)
            self.assertFalse(r2.exif_info["used_for_shortcut"])
            self.assertEqual(geo.calls, 1)

    def test_ocr_query_cleaning_and_restaurant_filter(self):
        items = [
            OCRItem(text="SON ST", score=0.92, area=5000.0),
            OCRItem(text="地址：廖子河路蓝特灯饰城对面（天桥前行100米）电话", score=0.99, area=28000.0),
            OCRItem(text="登峰大道（北）", score=0.95, area=15000.0),
            OCRItem(text="登峰大道（南）", score=0.96, area=14500.0),
            OCRItem(text="绵阳站", score=0.99, area=12000.0),
            OCRItem(text="贝西进站口", score=0.63, area=8000.0),
        ]
        qs = extract_ocr_geo_queries(items)
        self.assertNotIn("SON ST", qs)
        self.assertNotIn("贝西进站口", qs)
        # 非贪婪切分应准确切出 "廖子河路"，而非吞进 "蓝特灯饰城"
        self.assertIn("廖子河路", qs)
        self.assertFalse(any("灯饰城" in q for q in qs), f"Greedy regex leaked into {qs}")
        # 方位括号归一化去重："登峰大道" 只出现 1 次
        self.assertEqual(qs.count("登峰大道"), 1, f"Direction dedup failed in {qs}")
        self.assertIn("绵阳站", qs)

        bad_hit = {"osm_key": "amenity", "osm_value": "restaurant", "display_name": "& Son Steakeasy"}
        good_hit = {"osm_key": "highway", "osm_value": "primary", "display_name": "Madison Street, Chicago"}
        self.assertFalse(is_valid_geocode_hit("MADISON ST", bad_hit))
        self.assertTrue(is_valid_geocode_hit("MADISON ST", good_hit))

    def test_ocr_multi_query_spatial_consensus_and_lite_env_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "signs.jpg"
            Image.new("RGB", (32, 32), (160, 160, 160)).save(p, "JPEG")

            # 多路牌共现：两个查询词各自都有同名远方错点，但只在真实城市彼此 <= 15 km
            def fake_consensus_geo(query, **kwargs):
                if "登峰大道" in query:
                    return [
                        {"lat": 39.90, "lon": 116.40, "display_name": "假同名A", "osm_key": "highway", "osm_value": "primary", "dist_from_bias_km": 100, "provider": "photon"},
                        {"lat": 25.83, "lon": 114.93, "display_name": "赣州登峰大道", "osm_key": "highway", "osm_value": "primary", "dist_from_bias_km": 300, "provider": "photon"},
                    ]
                if "红都大道" in query:
                    return [
                        {"lat": 31.23, "lon": 121.47, "display_name": "假同名B", "osm_key": "highway", "osm_value": "primary", "dist_from_bias_km": 100, "provider": "photon"},
                        {"lat": 25.84, "lon": 114.94, "display_name": "赣州红都大道", "osm_key": "highway", "osm_value": "primary", "dist_from_bias_km": 300, "provider": "photon"},
                    ]
                return []

            r_cons = GeoLocatorPipeline(
                geoclip_engine=_DummyGeoCLIP(0.20),
                ocr_engine=_DummyOCR([
                    OCRItem("登峰大道（北）", 0.95, 10000.0),
                    OCRItem("红都大道（东）", 0.95, 9500.0),
                ]),
                vlm_client=_DummyVLM(configured=False),
                geocode_fn=fake_consensus_geo,
            ).locate(p)
            self.assertEqual(r_cons.route_stage, "L2_local_ocr_rescued")
            self.assertEqual(r_cons.candidates[0].source, "ocr_consensus")
            self.assertAlmostEqual(r_cons.candidates[0].lat, 25.835, delta=0.01)
            self.assertAlmostEqual(r_cons.candidates[0].lon, 114.935, delta=0.01)

            # 轻量环境（无 GeoCLIP/OCR）+ 有 VLM Key -> auto 自动跳过 L1 走纯 VLM
            class _MissingGeoCLIP:
                is_available = staticmethod(lambda: False)

                def predict(self, *args, **kwargs):
                    raise AssertionError("Should not call predict when unavailable")

            class _MissingOCR:
                is_available = staticmethod(lambda: False)

                def extract(self, *args, **kwargs):
                    raise AssertionError("Should not call extract when unavailable")

            vlm_ok = _DummyVLM(configured=True, l2_conf=0.88)
            r_lite = GeoLocatorPipeline(
                geoclip_engine=_MissingGeoCLIP(), ocr_engine=_MissingOCR(), vlm_client=vlm_ok
            ).locate(p, mode="auto")
            self.assertEqual(r_lite.mode, "vlm_only")
            self.assertEqual(r_lite.route_stage, "L2_vlm_confident")
            self.assertEqual(vlm_ok.l2_calls, 1)

            # 轻量环境（无 GeoCLIP）+ 无 VLM Key -> 抛出清晰 RuntimeError
            with self.assertRaises(RuntimeError):
                GeoLocatorPipeline(
                    geoclip_engine=_MissingGeoCLIP(), ocr_engine=_MissingOCR(), vlm_client=_DummyVLM(False)
                ).locate(p, mode="auto")

    def test_pipeline_routing_l1_l2_l3_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "plain.jpg"
            Image.new("RGB", (32, 32), (200, 200, 200)).save(p, "JPEG")
            sat_dummy = Path(tmp) / "sat.jpg"
            Image.new("RGB", (32, 32), (50, 100, 50)).save(sat_dummy, "JPEG")

            def fake_sat(lat, lon, zoom=16):
                return {"available": True, "path": str(sat_dummy), "tiles_ok": 9, "tiles_total": 9}

            def fake_sv(lat, lon):
                return {"available": False, "provider": "mapillary", "reason": "no token"}

            # 1) L1 快路径（不调用 VLM）
            vlm_hi = _DummyVLM(configured=True, l2_conf=0.88)
            r_l1 = GeoLocatorPipeline(
                geoclip_engine=_DummyGeoCLIP(0.92), ocr_engine=_DummyOCR(), vlm_client=vlm_hi
            ).locate(p)
            self.assertEqual(r_l1.route_stage, "L1_geoclip_fastpath")
            self.assertEqual(vlm_hi.l2_calls, 0)

            # 2) L2 高置信（不触发 L3）
            r_l2 = GeoLocatorPipeline(
                geoclip_engine=_DummyGeoCLIP(0.20),
                ocr_engine=_DummyOCR(),
                vlm_client=vlm_hi,
                satellite_fn=fake_sat,
                streetview_fn=fake_sv,
            ).locate(p)
            self.assertEqual(r_l2.route_stage, "L2_vlm_confident")
            self.assertEqual(vlm_hi.l2_calls, 1)
            self.assertEqual(vlm_hi.l3_calls, 0)

            # 3) L3 低置信触发卫星核验重排
            vlm_lo = _DummyVLM(configured=True, l2_conf=0.40)
            r_l3 = GeoLocatorPipeline(
                geoclip_engine=_DummyGeoCLIP(0.20),
                ocr_engine=_DummyOCR(),
                vlm_client=vlm_lo,
                satellite_fn=fake_sat,
                streetview_fn=fake_sv,
            ).locate(p)
            self.assertEqual(r_l3.route_stage, "L3_vlm_verified")
            self.assertEqual(vlm_lo.l3_calls, 1)
            self.assertEqual(r_l3.candidates[0].place, "Cand B")

            # 4) 无 Key 自动降级本地 OCR 救援
            def fake_geo(query, **kwargs):
                return [{"lat": 31.4614, "lon": 104.7148, "display_name": "绵阳站", "osm_key": "building", "osm_value": "train_station", "dist_from_bias_km": 120.0, "provider": "photon"}]

            r_fb = GeoLocatorPipeline(
                geoclip_engine=_DummyGeoCLIP(0.20),
                ocr_engine=_DummyOCR([OCRItem("绵阳站", 0.99, 10000.0)]),
                vlm_client=_DummyVLM(configured=False),
                geocode_fn=fake_geo,
            ).locate(p)
            self.assertEqual(r_fb.route_stage, "L2_local_ocr_rescued")
            self.assertAlmostEqual(r_fb.candidates[0].lat, 31.4614, delta=1e-3)

    def test_mode_vlm_standalone_and_hybrid(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "plain.jpg"
            Image.new("RGB", (32, 32), (180, 180, 180)).save(p, "JPEG")
            gps_p = Path(tmp) / "gps.jpg"
            Image.new("RGB", (32, 32), (90, 120, 150)).save(
                gps_p, "JPEG", exif=build_gps_exif_bytes(31.2304, 121.4737)
            )
            sat_dummy = Path(tmp) / "sat.jpg"
            Image.new("RGB", (32, 32), (40, 90, 40)).save(sat_dummy, "JPEG")

            def fake_sat(lat, lon, zoom=16):
                return {"available": True, "path": str(sat_dummy), "tiles_ok": 9, "tiles_total": 9}

            def fake_sv(lat, lon):
                return {"available": False, "provider": "mapillary", "reason": "no token"}

            # 1) 纯 VLM 高置信：完全不调用 GeoCLIP 与 RapidOCR
            geo1, ocr1, vlm1 = _DummyGeoCLIP(0.95), _DummyOCR([OCRItem("绵阳站", 0.99, 10000.0)]), _DummyVLM(True, l2_conf=0.85)
            r_vlm = GeoLocatorPipeline(
                geoclip_engine=geo1, ocr_engine=ocr1, vlm_client=vlm1,
                satellite_fn=fake_sat, streetview_fn=fake_sv,
            ).locate(p, mode="vlm")
            self.assertEqual(geo1.calls, 0)
            self.assertEqual(ocr1.calls, 0)
            self.assertEqual(vlm1.l2_calls, 1)
            self.assertEqual(vlm1.last_ocr, [])
            self.assertEqual(vlm1.last_geo, [])
            self.assertEqual(r_vlm.mode, "vlm_only")
            self.assertEqual(r_vlm.route_stage, "L2_vlm_confident")
            self.assertTrue(r_vlm.exif_stripped)

            # 2) 纯 VLM 低置信 + enable_l3=True：触发 L3，依然零本地 GeoCLIP/OCR
            geo2, ocr2, vlm2 = _DummyGeoCLIP(0.95), _DummyOCR(), _DummyVLM(True, l2_conf=0.40)
            r_vlm_l3 = GeoLocatorPipeline(
                geoclip_engine=geo2, ocr_engine=ocr2, vlm_client=vlm2,
                satellite_fn=fake_sat, streetview_fn=fake_sv,
            ).locate(p, mode="vlm", enable_l3=True)
            self.assertEqual(geo2.calls, 0)
            self.assertEqual(ocr2.calls, 0)
            self.assertEqual(vlm2.l3_calls, 1)
            self.assertEqual(r_vlm_l3.route_stage, "L3_vlm_verified")
            self.assertEqual(r_vlm_l3.mode, "vlm_only")

            # 3) mode="vlm" 遇含 GPS 的图片且 use_exif=True：L0 仍优先短路
            geo3, ocr3, vlm3 = _DummyGeoCLIP(0.95), _DummyOCR(), _DummyVLM(True, l2_conf=0.85)
            r_l0 = GeoLocatorPipeline(
                geoclip_engine=geo3, ocr_engine=ocr3, vlm_client=vlm3,
            ).locate(gps_p, use_exif=True, mode="vlm")
            self.assertEqual(r_l0.route_stage, "L0_exif_gps")
            self.assertEqual(geo3.calls, 0)
            self.assertEqual(ocr3.calls, 0)
            self.assertEqual(vlm3.l2_calls, 0)

            # 4) mode="vlm" 且未配置 VLM Key：直接抛 RuntimeError，不回退加载本地模型
            geo4, ocr4, vlm4 = _DummyGeoCLIP(0.95), _DummyOCR(), _DummyVLM(False)
            with self.assertRaises(RuntimeError):
                GeoLocatorPipeline(
                    geoclip_engine=geo4, ocr_engine=ocr4, vlm_client=vlm4,
                ).locate(p, mode="vlm")
            self.assertEqual(geo4.calls, 0)
            self.assertEqual(ocr4.calls, 0)

            # 5) mode="hybrid"：即使 GeoCLIP>=0.80 也不短路，强制融合 GeoCLIP+OCR+VLM
            geo5, ocr5, vlm5 = _DummyGeoCLIP(0.95), _DummyOCR([OCRItem("绵阳站", 0.99, 10000.0)]), _DummyVLM(True, l2_conf=0.85)
            r_hyb = GeoLocatorPipeline(
                geoclip_engine=geo5, ocr_engine=ocr5, vlm_client=vlm5,
            ).locate(p, mode="hybrid")
            self.assertEqual(geo5.calls, 1)
            self.assertEqual(ocr5.calls, 1)
            self.assertEqual(vlm5.l2_calls, 1)
            self.assertGreater(len(vlm5.last_geo), 0)
            self.assertEqual(r_hyb.mode, "hybrid_vlm")

            # 6) 非法 mode 立即抛 ValueError
            with self.assertRaises(ValueError):
                GeoLocatorPipeline(
                    geoclip_engine=_DummyGeoCLIP(0.5), ocr_engine=_DummyOCR(), vlm_client=_DummyVLM(False),
                ).locate(p, mode="bad_mode")

    def test_vlm_client_prompt_switches_when_standalone(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "plain.jpg"
            Image.new("RGB", (32, 32), (100, 100, 100)).save(p, "JPEG")

            client = VLMClient(api_key="dummy-key", base_url="https://example.com/v1", model="dummy-model")
            captured = []

            def fake_chat_json(sys_prompt, user_content):
                captured.append((sys_prompt, user_content[0]["text"]))
                return {
                    "candidates": [{"lat": 48.8584, "lon": 2.2945, "place": "Paris", "confidence": 0.9, "reason": "test"}],
                    "primary_clues": "test",
                }

            client._chat_json = fake_chat_json

            # 无先验 -> 纯视觉提示词，不含 GeoCLIP
            client.analyze_image(p)
            self.assertNotIn("GeoCLIP", captured[-1][0])
            self.assertNotIn("GeoCLIP", captured[-1][1])

            # 有先验 -> 融合提示词，包含 GeoCLIP
            client.analyze_image(p, geoclip_candidates=[Candidate(lat=48.85, lon=2.29, prob=0.8)])
            self.assertIn("GeoCLIP", captured[-1][0])
            self.assertIn("GeoCLIP", captured[-1][1])


if __name__ == "__main__":
    unittest.main()
