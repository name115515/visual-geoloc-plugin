"""零依赖标准库 MCP Stdio 服务器（JSON-RPC 2.0 over stdin/stdout）。

同一份服务可同时驱动：
    1. Antigravity 插件（通过 mcp_config.json 直接拉起 stdio）
    2. DSH 原生 Cordis 插件（通过 lib/bridge.js 常驻子进程桥接）
    3. 任何支持 MCP 协议的 Agent / Harness 宿主

关键工程约束：
    - sys.stdout 只允许输出单行 UTF-8 JSON-RPC 消息（绝不混入任何 print 日志）
    - 所有诊断/提示信息全部写入 sys.stderr
    - 使用二进制 buffer 按行读写，彻底避免 Windows GBK 编码与 CRLF 换行坑

启动方式：
    .\\.venv\\Scripts\\python.exe -u -m geoloc_tool.mcp_server
"""
import contextlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any

# 必须在导入 geoclip / transformers 之前设置缓存路径（优先尊重宿主环境变量）
def _default_cache_dir(name: str) -> Path:
    data_dir = os.environ.get("GEOLOC_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir) / name
    return Path.home() / ".cache" / "geoloc" / name


os.environ.setdefault("HF_HOME", str(_default_cache_dir("hf_cache")))
os.environ.setdefault("TORCH_HOME", str(_default_cache_dir("torch_cache")))

from . import __version__
from .exif_tools import extract_exif_info
from .geoclip_engine import GeoCLIPEngine
from .image_tools import crop_and_zoom
from .map_tools import fetch_satellite_view, fetch_streetview, geocode_place, get_cache_dir
from .ocr_engine import OCREngine
from .pipeline import VALID_MODES, GeoLocatorPipeline
from .plonk_engine import PlonkEngine

PROTOCOL_VERSION = "2024-11-05"
SERVER_NAME = "geoloc-tool"

# 单例懒加载：常驻进程里 GeoCLIP 和 RapidOCR 只需初始化一次
_PIPELINE: GeoLocatorPipeline | None = None


def _log(msg: str) -> None:
    sys.stderr.write(f"[{SERVER_NAME}] {msg}\n")
    sys.stderr.flush()


def _get_pipeline() -> GeoLocatorPipeline:
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = GeoLocatorPipeline()
    return _PIPELINE


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "geoloc_runtime_status",
        "description": "Inspect the runtime environment: available local engines (GeoCLIP/RapidOCR), configured API keys (VLM/Amap/Mapillary without exposing secret values), cache directories, and exact optional install command if local engines are missing.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_exif_inspect",
        "description": "L0: Inspect an image file for EXIF camera/timestamp metadata and GPS coordinates (WGS-84). Always try this first unless running a blind no-EXIF test.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Absolute or relative path to the image file."},
            },
            "required": ["image_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_geoclip_locate",
        "description": "L1: Run EXIF-stripped local GeoCLIP retrieval with 25km region probability aggregation and temperature scaling (T=1.4293). Returns spatially deduplicated Top-K candidates and fastpath status (>=0.80).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to the image file."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5, "description": "Number of spatially deduplicated candidates."},
                "temperature": {"type": "number", "exclusiveMinimum": 0, "default": 1.4293, "description": "Temperature scaling parameter (default 1.4293 from 5-fold CV)."},
            },
            "required": ["image_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_plonk_locate",
        "description": "L1 (optional): Run EXIF-stripped generative PLONK-YFCC (DINOv2-L/14-reg + spherical Riemannian Flow Matching) sampling K=64 globe particles in one backbone pass. Strong on CN hot cities, pure nature, and compressed/blurred photos; returns KDE mode Top-K and spread uncertainty.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to the image file."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5, "description": "Number of spatially deduplicated KDE mode candidates."},
                "num_particles": {"type": "integer", "minimum": 4, "maximum": 256, "default": 64, "description": "Number of spherical particles sampled on S^2."},
                "num_steps": {"type": "integer", "minimum": 4, "maximum": 100, "default": 32, "description": "ODE flow-matching integration steps."},
                "seed": {"type": "integer", "default": 2026, "description": "Deterministic random seed."},
            },
            "required": ["image_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_crop_zoom",
        "description": "On-demand forensic crop & bicubic zoom tool (GeoVista-inspired) for VLM or human inspection of distant road signs, plates, or banners. Pure Pillow, EXIF-stripped; do NOT blindly feed zoomed crops into rule-based geocoding.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to the image file."},
                "box": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Normalized crop box [x1, y1, x2, y2] with 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1.",
                },
                "min_long_edge": {"type": "integer", "minimum": 64, "maximum": 2048, "default": 960, "description": "Upscale cropped region so its long edge is at least this size (max 2048)."},
                "run_ocr": {"type": "boolean", "default": False, "description": "Optionally run RapidOCR on the zoomed crop."},
                "ocr_min_score": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.50},
            },
            "required": ["image_path", "box"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_ocr_extract",
        "description": "L1.5: Extract visible text from an image using local RapidOCR (no 24-char truncation; preserves full banners and signs), ranked by bbox area * score.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to the image file."},
                "min_score": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.55, "description": "Minimum OCR confidence threshold."},
                "max_items": {"type": "integer", "minimum": 1, "maximum": 50, "default": 12, "description": "Maximum text items to return."},
            },
            "required": ["image_path"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_geocode_place",
        "description": "Geocode a place name, station, landmark, or street via free OSM Photon (or Amap when AMAP_API_KEY is set for Chinese queries). Automatically converts GCJ-02 to WGS-84 and supports soft location bias and distance gating.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Place name or street query."},
                "bias_lat": {"type": "number", "description": "Optional prior latitude (WGS-84) for soft location bias."},
                "bias_lon": {"type": "number", "description": "Optional prior longitude (WGS-84) for soft location bias."},
                "max_dist_km": {"type": "number", "exclusiveMinimum": 0, "description": "Optional max distance gate (km) relative to bias coordinate."},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 3, "description": "Maximum results to return."},
                "provider": {"type": "string", "enum": ["auto", "photon", "amap"], "default": "auto"},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_fetch_satellite",
        "description": "Fetch a keyless Esri World Imagery overhead satellite mosaic (default 3x3 tiles = 768x768) centered on a WGS-84 coordinate with a red crosshair marker, saved to a local JPEG file.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lat": {"type": "number", "minimum": -85.05, "maximum": 85.05},
                "lon": {"type": "number", "minimum": -180, "maximum": 180},
                "zoom": {"type": "integer", "minimum": 1, "maximum": 19, "default": 16},
                "grid": {"type": "integer", "enum": [1, 3, 5], "default": 3},
            },
            "required": ["lat", "lon"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_fetch_streetview",
        "description": "Fetch the nearest open street-view photo via Mapillary Graph API v4. Gracefully returns available=false when MAPILLARY_ACCESS_TOKEN is not configured.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "lat": {"type": "number", "minimum": -90, "maximum": 90},
                "lon": {"type": "number", "minimum": -180, "maximum": 180},
                "radius_m": {"type": "integer", "minimum": 10, "maximum": 5000, "default": 500},
            },
            "required": ["lat", "lon"],
            "additionalProperties": False,
        },
    },
    {
        "name": "geoloc_locate_image",
        "description": "Run the 4-stage visual geo-localization funnel with orthogonal modes: auto (L0 EXIF -> L1 GeoCLIP + optional PLONK-YFCC consensus fastpath -> L1.5 OCR -> L2 VLM or local fallback -> L3 verify), local (no VLM), vlm (standalone pure VLM after L0, zero local load), or hybrid (force L1+L1.5+L2 VLM without fastpath).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_path": {"type": "string", "description": "Path to the image file."},
                "use_exif": {"type": "boolean", "default": True, "description": "Allow L0 EXIF GPS shortcut when present."},
                "use_plonk": {"type": "boolean", "default": True, "description": "Enable optional PLONK-YFCC L1 consensus + antipodal safeguard when installed."},
                "mode": {"type": "string", "enum": ["auto", "local", "vlm", "hybrid"], "default": "auto", "description": "auto | local | vlm (standalone, zero local GeoCLIP/PLONK/OCR) | hybrid (force L1+OCR+VLM without fastpath)."},
                "enable_l3": {"type": "boolean", "default": True, "description": "Enable L3 satellite/streetview verification on low-confidence VLM outputs."},
                "attach_satellite": {"type": "boolean", "default": False, "description": "Always fetch a satellite reference image for the final Top-1 candidate."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["image_path"],
            "additionalProperties": False,
        },
    },
]


def _require_existing_file(path_str: str) -> Path:
    p = Path(path_str)
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"找不到图片文件: {path_str}")
    return p


def dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    """根据工具名调用 geoloc_tool 内核并返回可 JSON 序列化的 dict。"""
    if name == "geoloc_runtime_status":
        geo_ok = GeoCLIPEngine.is_available()
        plonk_ok = PlonkEngine.is_available()
        ocr_ok = OCREngine.is_available()
        install_cmd = (
            None
            if (geo_ok and ocr_ok)
            else (
                f'"{sys.executable}" -m pip install --no-cache-dir --disable-pip-version-check '
                'torch torchvision geoclip==1.3.0 transformers==4.57.1 "huggingface-hub>=0.34.0,<1.0" rapidocr-onnxruntime'
            )
        )
        plonk_install_cmd = None if plonk_ok else PlonkEngine.install_hint()
        return {
            "version": __version__,
            "python": sys.executable,
            "geoclip_available": geo_ok,
            "plonk_available": plonk_ok,
            "ocr_available": ocr_ok,
            "vlm_configured": bool(os.environ.get("VLM_API_KEY", "").strip() and os.environ.get("VLM_MODEL", "").strip()),
            "vlm_model": os.environ.get("VLM_MODEL", "").strip(),
            "amap_configured": bool(os.environ.get("AMAP_API_KEY", "").strip()),
            "mapillary_configured": bool(os.environ.get("MAPILLARY_ACCESS_TOKEN", "").strip()),
            "cache_dir": str(get_cache_dir()),
            "hf_home": os.environ.get("HF_HOME", ""),
            "torch_home": os.environ.get("TORCH_HOME", ""),
            "modes": list(VALID_MODES),
            "optional_local_install_cmd": install_cmd,
            "optional_plonk_install_cmd": plonk_install_cmd,
        }

    if name == "geoloc_exif_inspect":
        img_path = _require_existing_file(str(args["image_path"]))
        return extract_exif_info(img_path)

    if name == "geoloc_geoclip_locate":
        img_path = _require_existing_file(str(args["image_path"]))
        res = _get_pipeline().geoclip.predict(
            img_path,
            top_k=int(args.get("top_k", 5)),
            temperature=float(args.get("temperature", 1.4293)),
        )
        return res.to_dict()

    if name == "geoloc_plonk_locate":
        img_path = _require_existing_file(str(args["image_path"]))
        res = _get_pipeline().plonk.predict(
            img_path,
            top_k=int(args.get("top_k", 5)),
            num_particles=int(args.get("num_particles", 64)),
            num_steps=int(args.get("num_steps", 32)),
            seed=int(args.get("seed", 2026)),
        )
        return res.to_dict()

    if name == "geoloc_crop_zoom":
        img_path = _require_existing_file(str(args["image_path"]))
        return crop_and_zoom(
            img_path,
            box=args["box"],
            min_long_edge=int(args.get("min_long_edge", 960)),
            run_ocr=bool(args.get("run_ocr", False)),
            ocr_engine=_get_pipeline().ocr if bool(args.get("run_ocr", False)) else None,
            ocr_min_score=float(args.get("ocr_min_score", 0.50)),
        )

    if name == "geoloc_ocr_extract":
        img_path = _require_existing_file(str(args["image_path"]))
        items = _get_pipeline().ocr.extract(
            img_path,
            min_score=float(args.get("min_score", 0.55)),
            max_items=int(args.get("max_items", 12)),
        )
        return {
            "image_path": str(img_path),
            "count": len(items),
            "items": [{"text": it.text, "score": it.score, "area": it.area} for it in items],
        }

    if name == "geoloc_geocode_place":
        hits = geocode_place(
            str(args["query"]),
            bias_lat=args.get("bias_lat"),
            bias_lon=args.get("bias_lon"),
            max_dist_km=args.get("max_dist_km"),
            limit=int(args.get("limit", 3)),
            provider=str(args.get("provider", "auto")),
        )
        return {"query": str(args["query"]), "count": len(hits), "hits": hits}

    if name == "geoloc_fetch_satellite":
        grid = int(args.get("grid", 3))
        if grid not in (1, 3, 5):
            raise ValueError(f"grid 仅支持 1、3 或 5，收到: {grid}")
        return fetch_satellite_view(
            float(args["lat"]),
            float(args["lon"]),
            zoom=int(args.get("zoom", 16)),
            grid=grid,
        )

    if name == "geoloc_fetch_streetview":
        return fetch_streetview(
            float(args["lat"]),
            float(args["lon"]),
            radius_m=int(args.get("radius_m", 500)),
        )

    if name == "geoloc_locate_image":
        img_path = _require_existing_file(str(args["image_path"]))
        res = _get_pipeline().locate(
            img_path,
            use_exif=bool(args.get("use_exif", True)),
            mode=str(args.get("mode", "auto")),
            enable_l3=bool(args.get("enable_l3", True)),
            attach_satellite=bool(args.get("attach_satellite", False)),
            top_k=int(args.get("top_k", 5)),
            use_plonk=bool(args.get("use_plonk", True)),
        )
        return res.to_dict()

    raise ValueError(f"未知工具: {name}")


def _write_message(msg: dict[str, Any]) -> None:
    payload = (json.dumps(msg, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    sys.stdout.buffer.write(payload)
    sys.stdout.buffer.flush()


def _handle_request(req: dict[str, Any]) -> dict[str, Any] | None:
    method = req.get("method", "")
    req_id = req.get("id", None)
    params = req.get("params") or {}

    # 通知类消息没有 id，不需要回复
    if req_id is None:
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": SERVER_NAME, "version": __version__},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

    if method == "tools/call":
        tool_name = str(params.get("name", ""))
        tool_args = params.get("arguments") or {}
        try:
            # 隔离第三方库（torch / diff-plonk / transformers）可能的 print，防止污染 JSON-RPC stdout
            with contextlib.redirect_stdout(sys.stderr):
                data = dispatch_tool(tool_name, tool_args)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, indent=2)}],
                    "structuredContent": data,
                    "isError": False,
                },
            }
        except Exception as e:
            _log(f"tool '{tool_name}' error: {e}")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"工具执行失败 ({tool_name}): {e}"}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    _log(f"started v{__version__} (stdio JSON-RPC)")
    try:
        while True:
            raw_line = sys.stdin.buffer.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except json.JSONDecodeError as e:
                _write_message({
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {e}"},
                })
                continue

            if not isinstance(req, dict):
                continue

            resp = _handle_request(req)
            if resp is not None:
                _write_message(resp)
    except KeyboardInterrupt:
        pass
    except Exception:
        _log("fatal error:\n" + traceback.format_exc())
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
