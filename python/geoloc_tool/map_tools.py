"""外部地图与取证工具：地理编码（Photon / 可选高德）、Esri 免 Key 卫星拼图、Mapillary 街景。

安全与免费优先原则：
    - 默认全部使用免费免 Key 接口（OSM Photon + Esri World Imagery）；
    - 若用户自行配置 AMAP_API_KEY 或 MAPILLARY_ACCESS_TOKEN 环境变量，则自动解锁对应增强能力；
    - 严禁在代码中硬编码任何密钥。
"""
import io
import os
import re
import time
from pathlib import Path

import requests
from PIL import Image, ImageDraw

from .coords import gcj02_to_wgs84, haversine_km, latlon_to_tile

USER_AGENT = "locator-open-tool/0.4 (+https://github.com/name115515/visual-geoloc-plugin)"
PHOTON_URL = "https://photon.komoot.io/api/"
AMAP_GEOCODE_URL = "https://restapi.amap.com/v3/geocode/geo"
# 【关键坑点】ArcGIS / Esri 瓦片 URL 顺序是 {z}/{y}/{x}（y 在 x 前面！）
ESRI_TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
MAPILLARY_URL = "https://graph.mapillary.com/images"

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / "results" / "tool_cache"


def get_cache_dir() -> Path:
    """获取缓存目录：优先读取环境变量 GEOLOC_CACHE_DIR，保证独立插件目录只读整洁。"""
    env_dir = os.environ.get("GEOLOC_CACHE_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    data_dir = os.environ.get("GEOLOC_DATA_DIR", "").strip()
    if data_dir:
        return Path(data_dir) / "cache"
    return _DEFAULT_CACHE_DIR


def _has_chinese(text: str) -> bool:
    return bool(_ZH_RE.search(text))


def geocode_place(
    query: str,
    bias_lat: float | None = None,
    bias_lon: float | None = None,
    max_dist_km: float | None = None,
    limit: int = 3,
    provider: str = "auto",
) -> list[dict]:
    """将文字地名/POI 解析为 WGS-84 经纬度候选列表。

    参数:
        bias_lat, bias_lon: 可选的软位置偏置坐标（如 GeoCLIP Top-1），防残词跨半球误匹配
        max_dist_km:        可选的硬距离门控（超过该距离的候选会被丢弃）
        provider:           "auto" / "photon" / "amap"
    """
    q = str(query).strip()
    if not q:
        return []

    amap_key = os.environ.get("AMAP_API_KEY", "").strip()
    use_amap = (provider == "amap") or (provider == "auto" and bool(amap_key) and _has_chinese(q))

    results: list[dict] = []
    if use_amap and amap_key:
        try:
            r = requests.get(
                AMAP_GEOCODE_URL,
                params={"key": amap_key, "address": q},
                timeout=12,
            )
            if r.status_code == 200:
                data = r.json()
                for g in (data.get("geocodes") or [])[:limit]:
                    loc = g.get("location", "")
                    if "," not in loc:
                        continue
                    g_lon_s, g_lat_s = loc.split(",", 1)
                    # 高德返回 GCJ-02（火星坐标），统一转换为 WGS-84！
                    w_lat, w_lon = gcj02_to_wgs84(float(g_lat_s), float(g_lon_s))
                    dist = (
                        round(float(haversine_km(bias_lat, bias_lon, w_lat, w_lon)), 2)
                        if bias_lat is not None and bias_lon is not None
                        else None
                    )
                    results.append({
                        "lat": round(w_lat, 6),
                        "lon": round(w_lon, 6),
                        "display_name": str(g.get("formatted_address", q)),
                        "osm_key": "amap",
                        "osm_value": str(g.get("level", "")),
                        "dist_from_bias_km": dist,
                        "provider": "amap",
                    })
        except Exception:
            results = []

    if not results and provider != "amap":
        params: dict = {"q": q, "limit": max(1, int(limit))}
        if bias_lat is not None and bias_lon is not None:
            params["lat"] = round(float(bias_lat), 5)
            params["lon"] = round(float(bias_lon), 5)
            params["location_bias_scale"] = 0.5
        try:
            r = requests.get(
                PHOTON_URL,
                headers={"User-Agent": USER_AGENT},
                params=params,
                timeout=15,
            )
            time.sleep(0.25)  # 礼貌限速
            if r.status_code == 200:
                for feat in r.json().get("features", []):
                    # 【易错点】GeoJSON 顺序是 [lon, lat]，必须交换为 (lat, lon)
                    lon, lat = feat["geometry"]["coordinates"]
                    props = feat.get("properties", {})
                    parts = [props.get("name"), props.get("city"), props.get("state"), props.get("country")]
                    disp = ", ".join(str(p) for p in parts if p)
                    dist = (
                        round(float(haversine_km(bias_lat, bias_lon, lat, lon)), 2)
                        if bias_lat is not None and bias_lon is not None
                        else None
                    )
                    results.append({
                        "lat": round(float(lat), 6),
                        "lon": round(float(lon), 6),
                        "display_name": disp or q,
                        "osm_key": str(props.get("osm_key", "")),
                        "osm_value": str(props.get("osm_value", "")),
                        "dist_from_bias_km": dist,
                        "provider": "photon",
                    })
        except Exception:
            pass

    if max_dist_km is not None and bias_lat is not None and bias_lon is not None:
        results = [
            it for it in results
            if it["dist_from_bias_km"] is not None and it["dist_from_bias_km"] <= max_dist_km
        ]

    return results[:limit]


def fetch_satellite_view(
    lat: float,
    lon: float,
    zoom: int = 16,
    grid: int = 3,
    out_path: str | Path | None = None,
) -> dict:
    """免 Key 拉取 Esri World Imagery 的 grid×grid 瓦片并拼接，在目标点绘制红色十字准星。

    默认 grid=3（3×3 张 256×256 瓦片 = 768×768 像素，zoom=16 约覆盖 600~1000m 视野）。
    """
    if grid % 2 == 0 or grid < 1:
        raise ValueError("grid 必须为正奇数（如 1、3、5）")

    cx, cy, frac_x, frac_y = latlon_to_tile(lat, lon, zoom)
    half = grid // 2
    tile_size = 256
    n_tiles = 2 ** zoom

    canvas = Image.new("RGB", (grid * tile_size, grid * tile_size), (48, 48, 48))
    tiles_ok = 0
    tiles_total = grid * grid

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            tx = (cx + dx) % n_tiles
            ty = cy + dy
            if not (0 <= ty < n_tiles):
                continue
            url = ESRI_TILE_URL.format(z=zoom, y=ty, x=tx)
            try:
                r = session.get(url, timeout=15)
                if r.status_code == 200 and r.headers.get("Content-Type", "").startswith("image/"):
                    tile_img = Image.open(io.BytesIO(r.content)).convert("RGB")
                    if tile_img.size != (tile_size, tile_size):
                        tile_img = tile_img.resize((tile_size, tile_size), Image.Resampling.BILINEAR)
                    px = (dx + half) * tile_size
                    py = (dy + half) * tile_size
                    canvas.paste(tile_img, (px, py))
                    tiles_ok += 1
            except Exception:
                # 单块瓦片失败时保留深灰占位块，不中断整体拼接
                pass

    # 在中心目标经纬度的精确像素位置画红色空心圆 + 十字准星
    target_px = (half + frac_x) * tile_size
    target_py = (half + frac_y) * tile_size
    draw = ImageDraw.Draw(canvas)
    r_outer = 14
    draw.ellipse(
        [target_px - r_outer, target_py - r_outer, target_px + r_outer, target_py + r_outer],
        outline=(255, 50, 50),
        width=3,
    )
    draw.line([target_px - 22, target_py, target_px - 7, target_py], fill=(255, 50, 50), width=2)
    draw.line([target_px + 7, target_py, target_px + 22, target_py], fill=(255, 50, 50), width=2)
    draw.line([target_px, target_py - 22, target_px, target_py - 7], fill=(255, 50, 50), width=2)
    draw.line([target_px, target_py + 7, target_px, target_py + 22], fill=(255, 50, 50), width=2)

    if out_path is None:
        cache_dir = get_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)
        save_p = cache_dir / f"sat_{lat:.4f}_{lon:.4f}_z{zoom}.jpg"
    else:
        save_p = Path(out_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)

    canvas.save(save_p, format="JPEG", quality=90)
    return {
        "available": tiles_ok > 0,
        "provider": "esri_world_imagery",
        "lat": round(float(lat), 6),
        "lon": round(float(lon), 6),
        "zoom": int(zoom),
        "grid": int(grid),
        "tiles_ok": tiles_ok,
        "tiles_total": tiles_total,
        "path": str(save_p),
        "size_px": list(canvas.size),
    }


def fetch_streetview(
    lat: float,
    lon: float,
    radius_m: int = 500,
    out_path: str | Path | None = None,
) -> dict:
    """拉取候选点附近的开源街景图（Mapillary Graph API v4，需要环境变量 Token）。

    未配置 MAPILLARY_ACCESS_TOKEN 时优雅降级返回 available=False，不抛异常。
    """
    token = os.environ.get("MAPILLARY_ACCESS_TOKEN", "").strip()
    if not token:
        return {
            "available": False,
            "provider": "mapillary",
            "reason": "未设置环境变量 MAPILLARY_ACCESS_TOKEN（可在 mapillary.com 免费申请）",
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
        }

    # 按半径构造经纬度搜索框 bbox = (min_lon, min_lat, max_lon, max_lat)
    dlat = radius_m / 111320.0
    cos_lat = max(0.1, abs(__import__("math").cos(__import__("math").radians(lat))))
    dlon = radius_m / (111320.0 * cos_lat)
    bbox = f"{lon - dlon:.6f},{lat - dlat:.6f},{lon + dlon:.6f},{lat + dlat:.6f}"

    try:
        r = requests.get(
            MAPILLARY_URL,
            headers={"Authorization": f"OAuth {token}", "User-Agent": USER_AGENT},
            params={
                "fields": "id,geometry,thumb_1024_url,compass_angle,captured_at",
                "bbox": bbox,
                "limit": 5,
            },
            timeout=15,
        )
        if r.status_code != 200:
            return {
                "available": False,
                "provider": "mapillary",
                "reason": f"Mapillary HTTP {r.status_code}",
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
            }
        items = r.json().get("data", [])
        if not items:
            return {
                "available": False,
                "provider": "mapillary",
                "reason": f"{radius_m}m 内无 Mapillary 街景覆盖",
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
            }

        # 选距离目标点最近的一张
        best = None
        best_dist = float("inf")
        for it in items:
            coords = it.get("geometry", {}).get("coordinates")
            thumb = it.get("thumb_1024_url")
            if not coords or not thumb:
                continue
            i_lon, i_lat = coords
            d = float(haversine_km(lat, lon, i_lat, i_lon))
            if d < best_dist:
                best_dist = d
                best = (it, i_lat, i_lon, thumb)

        if best is None:
            return {
                "available": False,
                "provider": "mapillary",
                "reason": "附近记录缺少缩略图 URL",
                "lat": round(float(lat), 6),
                "lon": round(float(lon), 6),
            }

        it, i_lat, i_lon, thumb = best
        img_r = requests.get(thumb, timeout=20)
        img_r.raise_for_status()
        img = Image.open(io.BytesIO(img_r.content)).convert("RGB")
        if out_path is None:
            cache_dir = get_cache_dir()
            cache_dir.mkdir(parents=True, exist_ok=True)
            save_p = cache_dir / f"sv_{lat:.4f}_{lon:.4f}.jpg"
        else:
            save_p = Path(out_path)
            save_p.parent.mkdir(parents=True, exist_ok=True)
        img.save(save_p, format="JPEG", quality=90)

        return {
            "available": True,
            "provider": "mapillary",
            "image_id": it.get("id"),
            "lat": round(float(i_lat), 6),
            "lon": round(float(i_lon), 6),
            "distance_m": round(best_dist * 1000.0, 1),
            "path": str(save_p),
        }
    except Exception as e:
        return {
            "available": False,
            "provider": "mapillary",
            "reason": str(e),
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
        }
