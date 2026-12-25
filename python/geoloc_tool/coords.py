"""地理坐标数学工具：球面距离、WGS-84 ↔ GCJ-02 转换、瓦片索引与经验半径映射。

国内图寻必踩坑提醒：
    - WGS-84：GPS、GeoCLIP、OSM Photon、Esri 卫星图通用的国际标准坐标系
    - GCJ-02：高德、腾讯地图等国内商业服务使用的加密偏移坐标系（简称“火星坐标”）
    中国大陆境内两者相差约 100~700 米，境外则完全重合。
"""
import math
import numpy as np

EARTH_RADIUS_KM = 6371.0

# Krasovsky 1940 椭球参数（用于标准 GCJ-02 坐标变换）
_A = 6378245.0
_EE = 0.00669342162296594323


def haversine_km(lat1, lon1, lat2, lon2):
    """Haversine 球面大圆距离（单位：km），同时支持标量 float 和 NumPy 数组。"""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = np.radians(lat2 - lat1)
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    # np.clip 防止极小浮点误差让 a 略大于 1.0 引发 arcsin NaN
    dist = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    # 如果输入都是标量，返回普通 Python float，方便 JSON 序列化
    if np.ndim(dist) == 0:
        return float(dist)
    return dist


def out_of_china(lat: float, lon: float) -> bool:
    """粗略判断坐标是否在中国大陆矩形范围之外（境外无需 GCJ-02 偏移）。"""
    return not (72.004 <= lon <= 137.8347 and 0.8293 <= lat <= 55.8271)


def _transform_lat(x: float, y: float) -> float:
    ret = (
        -100.0
        + 2.0 * x
        + 3.0 * y
        + 0.2 * y * y
        + 0.1 * x * y
        + 0.2 * math.sqrt(abs(x))
    )
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    return ret


def _transform_lon(x: float, y: float) -> float:
    ret = (
        300.0
        + x
        + 2.0 * y
        + 0.1 * x * x
        + 0.1 * x * y
        + 0.1 * math.sqrt(abs(x))
    )
    ret += (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    return ret


def _gcj_delta(lat: float, lon: float) -> tuple[float, float]:
    """计算 WGS-84 到 GCJ-02 的经纬度偏移量 (dlat, dlon)。"""
    dlat = _transform_lat(lon - 105.0, lat - 35.0)
    dlon = _transform_lon(lon - 105.0, lat - 35.0)
    rad_lat = math.radians(lat)
    magic = math.sin(rad_lat)
    magic = 1.0 - _EE * magic * magic
    sqrt_magic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1.0 - _EE)) / (magic * sqrt_magic) * math.pi)
    dlon = (dlon * 180.0) / (_A / sqrt_magic * math.cos(rad_lat) * math.pi)
    return dlat, dlon


def wgs84_to_gcj02(lat: float, lon: float) -> tuple[float, float]:
    """WGS-84 转为 GCJ-02（境外坐标原样返回）。"""
    if out_of_china(lat, lon):
        return float(lat), float(lon)
    dlat, dlon = _gcj_delta(lat, lon)
    return float(lat + dlat), float(lon + dlon)


def gcj02_to_wgs84(lat: float, lon: float, iterations: int = 3) -> tuple[float, float]:
    """GCJ-02 反解回 WGS-84（不动点迭代逼近，境外原样返回）。

    数学原理：设 f(w) = w + delta(w) = g，我们已知 g 求 w。
    从初值 w_0 = g 出发，每一步用 w_{k+1} = g - delta(w_k) 迭代；
    因为偏移函数 delta 变化非常平缓，通常迭代 3 次即可达到 < 1 米精度。
    """
    if out_of_china(lat, lon):
        return float(lat), float(lon)
    w_lat, w_lon = float(lat), float(lon)
    for _ in range(max(1, iterations)):
        dlat, dlon = _gcj_delta(w_lat, w_lon)
        w_lat = lat - dlat
        w_lon = lon - dlon
    return w_lat, w_lon


def latlon_to_tile(lat: float, lon: float, zoom: int) -> tuple[int, int, float, float]:
    """将 WGS-84 经纬度映射为 Web Mercator 瓦片坐标 (Slippy Map)。

    返回:
        (tile_x, tile_y, frac_x, frac_y)
        - tile_x, tile_y: 瓦片整数行列号
        - frac_x, frac_y: 目标点在该 256×256 瓦片内的相对位置 [0, 1)，用于精准画十字准星
    """
    # Web Mercator 投影在两极发散，按国际标准裁切到 ±85.0511°
    lat_clamped = max(-85.05112878, min(85.05112878, float(lat)))
    lon_wrapped = ((float(lon) + 180.0) % 360.0) - 180.0

    n = 2.0 ** zoom
    fx_total = (lon_wrapped + 180.0) / 360.0 * n
    lat_rad = math.radians(lat_clamped)
    fy_total = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n

    tile_x = int(math.floor(fx_total)) % int(n)
    tile_y = max(0, min(int(n) - 1, int(math.floor(fy_total))))
    frac_x = fx_total - math.floor(fx_total)
    frac_y = fy_total - math.floor(fy_total)
    return tile_x, tile_y, float(frac_x), float(frac_y)


def estimate_uncertainty_radius_km(calibrated_prob_25km: float) -> float:
    """根据校准后的 25 km 区域概率给出经验不确定度半径（km）。

    注意：这是 V1 基于 40 张基准实测的经验启发式映射；
    V2 可替换为基于独立校准集的 Spatial Conformal Prediction（共形覆盖半径）。
    """
    p = float(calibrated_prob_25km)
    if p >= 0.80:
        return 10.0
    if p >= 0.50:
        return 50.0
    if p >= 0.20:
        return 200.0
    return 500.0
