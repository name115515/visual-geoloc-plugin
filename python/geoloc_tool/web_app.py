"""geoloc_tool 本地交互式地图工作台后端（FastAPI + Leaflet，默认仅绑定 127.0.0.1）。

启动方式：
    .\\.venv\\Scripts\\python.exe -m geoloc_tool.web_app
    # 或
    .\\.venv\\Scripts\\uvicorn.exe geoloc_tool.web_app:app --host 127.0.0.1 --port 8765
"""
import argparse
import csv
import math
import os
import shutil
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import BaseModel, Field

from . import __version__
from .geoclip_engine import MAX_IMAGE_PIXELS, load_clean_rgb
from .image_tools import crop_and_zoom
from .map_tools import get_cache_dir
from .pipeline import VALID_MODES, GeoLocatorPipeline

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
ALLOWED_UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_CACHE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
# 代表性快捷体验样本（不同地域×难度，仅在仓库含 dataset/ 时自动激活）
_SAMPLE_PREFER_IDS = ("img_030", "img_011", "img_018", "img_032", "img_035", "img_023")


class SatelliteRequest(BaseModel):
    """按需拉取卫星俯视拼图的请求参数。"""

    lat: float = Field(..., ge=-85.05, le=85.05)
    lon: float = Field(..., ge=-180.0, le=180.0)
    zoom: int = Field(16, ge=1, le=19)
    grid: int = Field(3)


class LocateSampleRequest(BaseModel):
    """运行仓库内置示例图片的请求参数（仅按 allowlist ID 查找）。"""

    sample_id: str
    use_exif: bool = True
    use_plonk: bool = True
    mode: str = "auto"
    enable_l3: bool = True
    attach_satellite: bool = True
    top_k: int = Field(5, ge=1, le=20)
    zoom: int = Field(16, ge=1, le=19)


class CropZoomRequest(BaseModel):
    """按需裁剪放大取证请求（仅允许操作缓存目录内的已上传图片，防任意路径读取）。"""

    cache_subpath: str
    box: list[float] = Field(..., min_length=4, max_length=4)
    min_long_edge: int = Field(960, ge=64, le=2048)
    run_ocr: bool = False
    ocr_min_score: float = Field(0.50, ge=0.0, le=1.0)


def _load_sample_catalog(repo_root: Path = _REPO_ROOT) -> list[dict[str, str]]:
    """探测仓库内可选基准集，返回最多 6 个无剧透示例条目（不含真值经纬度）。"""
    manifest = repo_root / "dataset" / "manifest.csv"
    img_dir = repo_root / "dataset" / "images"
    if not manifest.exists() or not img_dir.exists():
        return []
    by_id: dict[str, dict[str, str]] = {}
    try:
        with manifest.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                sid = str(row.get("id", "")).strip()
                fname = str(row.get("filename", "")).strip()
                if not sid or not fname or Path(fname).name != fname or ".." in Path(fname).parts:
                    continue
                img_p = (img_dir / fname).resolve()
                try:
                    img_p.relative_to(img_dir.resolve())
                except ValueError:
                    continue
                if not img_p.exists() or not img_p.is_file():
                    continue
                by_id[sid] = {
                    "id": sid,
                    "filename": fname,
                    "region": str(row.get("region", "")),
                    "tier": str(row.get("tier", "")),
                    "label": str(row.get("place_zh", sid))[:18],
                    "_path": str(img_p),
                }
    except Exception:
        return []

    picked = [by_id[sid] for sid in _SAMPLE_PREFER_IDS if sid in by_id]
    if not picked:
        picked = list(by_id.values())[:6]
    return picked[:6]


def _to_cache_url(path_str: str | None, base_dir: Path) -> str | None:
    """将缓存目录内的本地图片路径转换为安全的 /api/cache/... URL。"""
    if not path_str:
        return None
    try:
        resolved = Path(path_str).resolve()
        rel = resolved.relative_to(base_dir.resolve())
        return f"/api/cache/{rel.as_posix()}"
    except Exception:
        return None


def _safe_cache_file(subpath: str, base_dir: Path) -> Path:
    """严格校验 /api/cache/{subpath}，防止目录穿越与非图片文件泄露。"""
    raw = subpath or ""
    if not raw or "\x00" in raw or "\\" in raw:
        raise HTTPException(status_code=400, detail="非法缓存路径")
    rel = Path(raw)
    if rel.is_absolute() or ".." in rel.parts:
        raise HTTPException(status_code=403, detail="禁止访问缓存目录之外的路径")

    base_resolved = base_dir.resolve()
    target = (base_resolved / rel).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as e:
        raise HTTPException(status_code=403, detail="禁止越界访问缓存目录") from e

    if target.suffix.lower() not in ALLOWED_CACHE_EXTS:
        raise HTTPException(status_code=403, detail="仅允许读取图片缓存文件")
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="缓存文件不存在")
    return target


def _validate_and_save_upload(upload_bytes: bytes, filename: str | None, uploads_dir: Path) -> Path:
    """校验上传文件大小、扩展名与真实图片结构，并用随机 UUID 文件名落盘。"""
    if not upload_bytes:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(upload_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="图片大小超过 20 MB 上限")

    suffix = Path(filename or "").suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTS:
        suffix = ".jpg"

    uploads_dir.mkdir(parents=True, exist_ok=True)
    save_path = uploads_dir / f"{uuid4().hex}{suffix}"
    save_path.write_bytes(upload_bytes)

    try:
        with Image.open(save_path) as img:
            w, h = img.size
            if w <= 0 or h <= 0 or (w * h) > MAX_IMAGE_PIXELS:
                raise ValueError(f"图片分辨率过大 ({w}x{h})，超过安全上限 {MAX_IMAGE_PIXELS:,} 像素")
            img.verify()
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"无效或已损坏的图片文件: {e}") from e

    return save_path


def _strip_saved_upload_exif(path: Path) -> None:
    """按盲测要求剥离已保存上传图的 EXIF，避免 /api/cache/uploads 返回含 GPS 原图。"""
    clean = load_clean_rgb(path)
    if path.suffix.lower() == ".png":
        clean.save(path, format="PNG")
    elif path.suffix.lower() == ".webp":
        clean.save(path, format="WEBP", quality=92)
    else:
        clean.save(path, format="JPEG", quality=92)


def create_app(
    pipeline: GeoLocatorPipeline | None = None,
    cache_dir: Path | None = None,
    repo_root: Path | None = None,
) -> FastAPI:
    """构建 FastAPI 应用（支持依赖注入 Dummy Pipeline 与临时缓存目录以便单测）。"""
    app = FastAPI(
        title="GeoLoc Workbench",
        version=__version__,
        description="本地交互式视觉地理定位工作台（L0 EXIF → L1 GeoCLIP → L1.5 OCR → L2 VLM/本地 → L3 卫星核验）",
    )

    pipe = pipeline or GeoLocatorPipeline()
    base_cache_dir = Path(cache_dir or get_cache_dir()).resolve()
    uploads_dir = base_cache_dir / "uploads"
    samples = _load_sample_catalog(repo_root or _REPO_ROOT)
    samples_by_id = {s["id"]: s for s in samples}

    def _enrich_payload(result, query_path: Path) -> dict[str, Any]:
        payload = result.to_dict()
        payload["query_image_url"] = _to_cache_url(str(query_path), base_cache_dir)
        for cand in payload.get("candidates", []):
            cand["satellite_url"] = _to_cache_url(cand.get("satellite_path"), base_cache_dir)
            cand["streetview_url"] = _to_cache_url(cand.get("streetview_path"), base_cache_dir)
        return payload

    @app.get("/", include_in_schema=False)
    def index():
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(status_code=500, detail="缺少前端页面 geoloc_tool/static/index.html")
        return FileResponse(STATIC_INDEX_PATH, media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "geoclip_available": bool(getattr(pipe.geoclip, "is_available", lambda: True)()),
            "plonk_available": bool(getattr(pipe.plonk, "is_available", lambda: False)()),
            "ocr_available": bool(getattr(pipe.ocr, "is_available", lambda: True)()),
            "vlm_configured": bool(getattr(pipe.vlm, "is_configured", False)),
            "vlm_model": str(getattr(pipe.vlm, "model", "")),
            "amap_configured": bool(os.environ.get("AMAP_API_KEY", "").strip()),
            "mapillary_configured": bool(os.environ.get("MAPILLARY_ACCESS_TOKEN", "").strip()),
            "has_samples": bool(samples),
            "modes": list(VALID_MODES),
        }

    @app.get("/api/samples")
    def list_samples() -> dict[str, Any]:
        return {
            "samples": [
                {k: v for k, v in s.items() if not k.startswith("_")}
                for s in samples
            ]
        }

    @app.post("/api/locate_sample")
    async def locate_sample(req: LocateSampleRequest) -> dict[str, Any]:
        if req.mode not in VALID_MODES:
            raise HTTPException(status_code=400, detail=f"不支持的定位模式: {req.mode!r}，可选值为 {VALID_MODES}")
        item = samples_by_id.get(req.sample_id)
        if not item:
            raise HTTPException(status_code=404, detail=f"未找到示例图片: {req.sample_id}")

        src_path = Path(item["_path"])
        uploads_dir.mkdir(parents=True, exist_ok=True)
        copy_path = uploads_dir / f"sample_{item['id']}_{uuid4().hex[:8]}{src_path.suffix.lower()}"
        shutil.copy2(src_path, copy_path)
        if not req.use_exif:
            await run_in_threadpool(_strip_saved_upload_exif, copy_path)

        try:
            result = await run_in_threadpool(
                pipe.locate,
                copy_path,
                use_exif=req.use_exif,
                mode=req.mode,
                enable_l3=req.enable_l3,
                attach_satellite=req.attach_satellite,
                top_k=req.top_k,
                zoom=req.zoom,
                use_plonk=req.use_plonk,
            )
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        return _enrich_payload(result, copy_path)

    @app.get("/api/cache/{subpath:path}", include_in_schema=False)
    def get_cache_file(subpath: str):
        target = _safe_cache_file(subpath, base_cache_dir)
        return FileResponse(target)

    @app.post("/api/locate")
    async def locate_image(
        file: UploadFile = File(...),
        use_exif: bool = Form(True),
        use_plonk: bool = Form(True),
        mode: str = Form("auto"),
        enable_l3: bool = Form(True),
        attach_satellite: bool = Form(True),
        top_k: int = Form(5),
        zoom: int = Form(16),
    ) -> dict[str, Any]:
        if mode not in VALID_MODES:
            raise HTTPException(status_code=400, detail=f"不支持的定位模式: {mode!r}，可选值为 {VALID_MODES}")
        if not (1 <= top_k <= 20):
            raise HTTPException(status_code=400, detail="top_k 必须在 1~20 之间")
        if not (1 <= zoom <= 19):
            raise HTTPException(status_code=400, detail="zoom 必须在 1~19 之间")

        raw = await file.read(MAX_UPLOAD_BYTES + 1)
        saved_path = _validate_and_save_upload(raw, file.filename, uploads_dir)
        if not use_exif:
            await run_in_threadpool(_strip_saved_upload_exif, saved_path)

        try:
            result = await run_in_threadpool(
                pipe.locate,
                saved_path,
                use_exif=use_exif,
                mode=mode,
                enable_l3=enable_l3,
                attach_satellite=attach_satellite,
                top_k=top_k,
                zoom=zoom,
                use_plonk=use_plonk,
            )
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        return _enrich_payload(result, saved_path)

    @app.post("/api/crop_zoom")
    async def crop_zoom_endpoint(req: CropZoomRequest) -> dict[str, Any]:
        target = _safe_cache_file(req.cache_subpath, base_cache_dir)
        try:
            out = await run_in_threadpool(
                crop_and_zoom,
                target,
                box=req.box,
                min_long_edge=req.min_long_edge,
                cache_dir=base_cache_dir,
                run_ocr=req.run_ocr,
                ocr_engine=pipe.ocr if req.run_ocr else None,
                ocr_min_score=req.ocr_min_score,
            )
        except (ValueError, FileNotFoundError, RuntimeError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        out["crop_url"] = _to_cache_url(out.get("path"), base_cache_dir)
        return out

    @app.post("/api/satellite")
    async def fetch_satellite(req: SatelliteRequest) -> dict[str, Any]:
        if not (math.isfinite(req.lat) and math.isfinite(req.lon)):
            raise HTTPException(status_code=400, detail="经纬度必须为有限数值")
        if req.grid not in (1, 3, 5):
            raise HTTPException(status_code=400, detail="grid 仅支持 1、3 或 5")

        try:
            sat = await run_in_threadpool(
                pipe.satellite_fn,
                req.lat,
                req.lon,
                zoom=req.zoom,
                grid=req.grid,
            )
        except (ValueError, RuntimeError) as e:
            raise HTTPException(status_code=400, detail=str(e)) from e

        out = dict(sat)
        out["satellite_url"] = _to_cache_url(out.get("path"), base_cache_dir)
        return out

    return app


app = create_app()


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(
        prog="geoloc-web",
        description="启动本地 GeoLoc 交互式地图工作台（默认仅监听 127.0.0.1:8765）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1，仅供本机访问）")
    parser.add_argument("--port", type=int, default=8765, help="监听端口（默认 8765）")
    parser.add_argument("--reload", action="store_true", help="开发模式自动重载")
    args = parser.parse_args(argv)

    print(f"启动 GeoLoc Workbench: http://{args.host}:{args.port}")
    uvicorn.run(
        "geoloc_tool.web_app:app" if args.reload else app,
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
