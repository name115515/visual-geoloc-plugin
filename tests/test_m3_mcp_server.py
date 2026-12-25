"""M3 端到端协议测试：真实拉起 geoloc_tool.mcp_server 子进程验证 MCP JSON-RPC 2.0。

运行：
    .\\.venv\\Scripts\\python.exe -m unittest tests/test_m3_mcp_server.py -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from geoloc_tool.exif_tools import build_gps_exif_bytes

EXPECTED_TOOLS = {
    "geoloc_runtime_status",
    "geoloc_exif_inspect",
    "geoloc_geoclip_locate",
    "geoloc_plonk_locate",
    "geoloc_crop_zoom",
    "geoloc_ocr_extract",
    "geoloc_geocode_place",
    "geoloc_fetch_satellite",
    "geoloc_fetch_streetview",
    "geoloc_locate_image",
}


class TestM3McpServer(unittest.TestCase):
    def setUp(self):
        repo_root = Path(__file__).resolve().parent.parent
        python_root = repo_root / "python" if (repo_root / "python" / "geoloc_tool").exists() else repo_root
        self._cache_tmp = tempfile.TemporaryDirectory()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(python_root)
        env["GEOLOC_CACHE_DIR"] = self._cache_tmp.name
        env["PYTHONUTF8"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "geoloc_tool.mcp_server"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=str(repo_root),
            env=env,
        )

    def tearDown(self):
        if self.proc.poll() is None:
            if self.proc.stdin:
                self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        for stream in (self.proc.stdout, self.proc.stderr):
            if stream:
                stream.close()
        self._cache_tmp.cleanup()

    def _rpc(self, req: dict) -> dict:
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        self.assertTrue(line, "MCP server closed stdout unexpectedly")
        return json.loads(line.decode("utf-8"))

    def _notify(self, method: str, params: dict | None = None):
        assert self.proc.stdin
        msg = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        self.proc.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
        self.proc.stdin.flush()

    def test_mcp_protocol_end_to_end(self):
        # 1. initialize
        init_resp = self._rpc({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "test", "version": "0.1"}},
        })
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "geoloc-tool")
        self.assertIn("tools", init_resp["result"]["capabilities"])
        self._notify("notifications/initialized")

        # 2. ping
        ping_resp = self._rpc({"jsonrpc": "2.0", "id": 2, "method": "ping"})
        self.assertEqual(ping_resp["result"], {})

        # 3. tools/list (all 10 tools) + mode enum check
        list_resp = self._rpc({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})
        tools = {t["name"]: t for t in list_resp["result"]["tools"]}
        self.assertEqual(set(tools.keys()), EXPECTED_TOOLS)
        locate_props = tools["geoloc_locate_image"]["inputSchema"]["properties"]
        self.assertEqual(locate_props["mode"]["enum"], ["auto", "local", "vlm", "hybrid"])
        self.assertIn("use_plonk", locate_props)

        # 3.5 tools/call: geoloc_runtime_status
        status_resp = self._rpc({
            "jsonrpc": "2.0",
            "id": 35,
            "method": "tools/call",
            "params": {"name": "geoloc_runtime_status", "arguments": {}},
        })
        self.assertFalse(status_resp["result"]["isError"])
        st = status_resp["result"]["structuredContent"]
        self.assertEqual(st["modes"], ["auto", "local", "vlm", "hybrid"])
        self.assertIn("geoclip_available", st)
        self.assertIn("plonk_available", st)
        self.assertIn("ocr_available", st)
        self.assertIn("torch_home", st)

        # 4. tools/call: geoloc_exif_inspect on a GPS-tagged temp image
        with tempfile.TemporaryDirectory() as tmp:
            gps_img = Path(tmp) / "gps_bj.jpg"
            Image.new("RGB", (32, 32), (100, 150, 200)).save(
                gps_img, "JPEG", exif=build_gps_exif_bytes(39.9042, 116.4074, make="TestCam")
            )
            call_resp = self._rpc({
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "geoloc_exif_inspect", "arguments": {"image_path": str(gps_img)}},
            })
            self.assertFalse(call_resp["result"]["isError"])
            sc = call_resp["result"]["structuredContent"]
            self.assertTrue(sc["has_gps"])
            self.assertAlmostEqual(sc["lat"], 39.9042, delta=1e-4)
            self.assertAlmostEqual(sc["lon"], 116.4074, delta=1e-4)

            # 4.5 tools/call: geoloc_crop_zoom (valid box + invalid box error)
            zoom_src = Path(tmp) / "wide.jpg"
            Image.new("RGB", (200, 120), (80, 160, 220)).save(zoom_src, "JPEG")
            zoom_resp = self._rpc({
                "jsonrpc": "2.0",
                "id": 45,
                "method": "tools/call",
                "params": {"name": "geoloc_crop_zoom", "arguments": {"image_path": str(zoom_src), "box": [0.1, 0.1, 0.6, 0.7]}},
            })
            self.assertFalse(zoom_resp["result"]["isError"])
            zc = zoom_resp["result"]["structuredContent"]
            self.assertTrue(zc["available"])
            self.assertTrue(zc["exif_stripped"])
            self.assertTrue(Path(zc["path"]).exists())

            bad_zoom = self._rpc({
                "jsonrpc": "2.0",
                "id": 46,
                "method": "tools/call",
                "params": {"name": "geoloc_crop_zoom", "arguments": {"image_path": str(zoom_src), "box": [0.8, 0.1, 0.2, 0.9]}},
            })
            self.assertTrue(bad_zoom["result"]["isError"])

        # 5. error handling: missing file returns isError=True without crashing server
        err_resp = self._rpc({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "geoloc_exif_inspect", "arguments": {"image_path": "missing_xyz_999.jpg"}},
        })
        self.assertTrue(err_resp["result"]["isError"])

        # Confirm server is still alive after error
        ping_after = self._rpc({"jsonrpc": "2.0", "id": 6, "method": "ping"})
        self.assertEqual(ping_after["result"], {})


if __name__ == "__main__":
    unittest.main()
