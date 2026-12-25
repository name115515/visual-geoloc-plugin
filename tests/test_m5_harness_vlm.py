"""Harness VLM discovery fallback for standalone Web/CLI processes."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from geoloc_tool.vlm_client import VLMClient, _discover_harness_proxy


class TestHarnessVlmDiscovery(unittest.TestCase):
    def test_discovery_file_and_client_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            discovery = Path(tmp) / "harness-vlm.json"
            discovery.write_text(json.dumps({
                "provider": "paratera",
                "model": "vision-1",
                "baseUrl": "http://127.0.0.1:12345/v1",
                "token": "loopback-token",
            }), encoding="utf-8")
            health = Mock(status_code=200)
            health.json.return_value = {"ok": True}
            with patch.dict(os.environ, {
                "GEOLOC_DATA_DIR": tmp,
                "VLM_API_KEY": "",
                "VLM_MODEL": "",
                "VLM_BASE_URL": "",
            }):
                with patch("geoloc_tool.vlm_client.requests.get", return_value=health) as request:
                    found = _discover_harness_proxy()
                    self.assertIsNotNone(found)
                    self.assertEqual(found["model"], "vision-1")
                    self.assertEqual(found["api_key"], "loopback-token")
                    client = VLMClient()
                    self.assertTrue(client.is_configured)
                    self.assertEqual(client.model, "vision-1")
                    self.assertEqual(client.base_url, "http://127.0.0.1:12345/v1")
                    self.assertEqual(request.call_count, 2)

    def test_unhealthy_proxy_is_ignored(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "harness-vlm.json").write_text(json.dumps({
                "model": "vision-1",
                "baseUrl": "http://127.0.0.1:9/v1",
                "token": "stale-token",
            }), encoding="utf-8")
            health = Mock(status_code=503)
            health.json.return_value = {"ok": False}
            with patch.dict(os.environ, {
                "GEOLOC_DATA_DIR": tmp,
                "VLM_API_KEY": "",
                "VLM_MODEL": "",
                "VLM_BASE_URL": "",
            }):
                with patch("geoloc_tool.vlm_client.requests.get", return_value=health):
                    self.assertIsNone(_discover_harness_proxy())
                    client = VLMClient()
                    self.assertFalse(client.is_configured)


if __name__ == "__main__":
    unittest.main()
