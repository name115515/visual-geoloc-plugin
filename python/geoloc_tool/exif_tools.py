"""L0：EXIF 与 GPS 元数据提取工具（流水线第一步）。

设计原则：
    - 实际图寻场景中，如果用户上传的原图本身就携带 GPS EXIF，直接秒级返回最省成本；
    - 评测盲测场景下，可通过 use_exif=False 强制忽略 GPS 并剥离元数据，确保纯视觉公平对照；
    - 严格校验坐标范围并过滤 (0.0, 0.0) 等常见相机默认值（“Null Island”假坐标）。
"""
import math
from pathlib import Path
from typing import Any

from PIL import Image
from PIL.TiffImagePlugin import IFDRational


def _decode_ref(val: Any) -> str:
    """将 GPSLatitudeRef / GPSLongitudeRef（可能为 bytes 或 str）统一转大写字符串。"""
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("ascii", errors="ignore").strip().upper()
    return str(val).strip().upper()


def _decode_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="ignore").strip("\x00 ").strip()
    return str(val).strip("\x00 ").strip()


def _ratio_to_float(val: Any) -> float:
    """安全将 IFDRational / (num, den) 元组 / 数值转为 float。"""
    if isinstance(val, IFDRational):
        return float(val)
    if isinstance(val, (tuple, list)) and len(val) == 2:
        num, den = float(val[0]), float(val[1])
        if den == 0.0:
            raise ValueError("EXIF 有理数分母为 0")
        return num / den
    return float(val)


def _dms_to_decimal(dms: Any, ref: str) -> float | None:
    """将度分秒 (deg, min, sec) 转换为带正负号的十进制度数。"""
    if not isinstance(dms, (tuple, list)) or len(dms) != 3:
        return None
    try:
        deg = _ratio_to_float(dms[0])
        minute = _ratio_to_float(dms[1])
        sec = _ratio_to_float(dms[2])
    except Exception:
        return None

    dec = deg + minute / 60.0 + sec / 3600.0
    if not math.isfinite(dec):
        return None
    if ref in ("S", "W"):
        dec = -abs(dec)
    elif ref in ("N", "E"):
        dec = abs(dec)
    return dec


def extract_exif_info(image_path: str | Path) -> dict:
    """尝试读取图片的 EXIF 相机信息、拍摄时间与 GPS 坐标（统一返回 WGS-84）。"""
    path = Path(image_path)
    info: dict[str, Any] = {
        "has_exif": False,
        "has_gps": False,
        "lat": None,
        "lon": None,
        "altitude_m": None,
        "camera": "",
        "datetime": "",
        "used_for_shortcut": False,
    }

    try:
        with Image.open(path) as img:
            exif = img.getexif()
            if not exif or len(exif) == 0:
                return info
            info["has_exif"] = True

            make = _decode_text(exif.get(0x010F))
            model = _decode_text(exif.get(0x0110))
            if model and make and model.lower().startswith(make.lower()):
                info["camera"] = model
            else:
                info["camera"] = " ".join(p for p in (make, model) if p)

            # 拍摄时间优先取 Exif SubIFD 中的 DateTimeOriginal (0x9003)，退回 DateTime (0x0132)
            dt_str = ""
            try:
                sub_exif = exif.get_ifd(0x8769)
                if sub_exif:
                    dt_str = _decode_text(sub_exif.get(0x9003))
            except Exception:
                pass
            if not dt_str:
                dt_str = _decode_text(exif.get(0x0132))
            info["datetime"] = dt_str

            # 读取 GPS IFD (0x8825)
            try:
                gps_ifd = exif.get_ifd(0x8825)
            except Exception:
                gps_ifd = {}

            if not gps_ifd:
                return info

            lat_ref = _decode_ref(gps_ifd.get(1))
            lat_dms = gps_ifd.get(2)
            lon_ref = _decode_ref(gps_ifd.get(3))
            lon_dms = gps_ifd.get(4)

            lat = _dms_to_decimal(lat_dms, lat_ref)
            lon = _dms_to_decimal(lon_dms, lon_ref)
            if lat is None or lon is None:
                return info

            # 校验合法经纬度范围，并过滤 (0.0, 0.0) 等常见无效默认值
            if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
                return info
            if abs(lat) < 1e-6 and abs(lon) < 1e-6:
                return info

            info["has_gps"] = True
            info["lat"] = round(lat, 6)
            info["lon"] = round(lon, 6)

            alt_raw = gps_ifd.get(6)
            if alt_raw is not None:
                try:
                    alt = _ratio_to_float(alt_raw)
                    alt_ref = gps_ifd.get(5, 0)
                    if alt_ref in (1, b"\x01"):
                        alt = -abs(alt)
                    if math.isfinite(alt):
                        info["altitude_m"] = round(alt, 1)
                except Exception:
                    pass
    except Exception:
        # 损坏或不支持 EXIF 的格式静默视为无 EXIF，不中断后续纯视觉定位
        return info

    return info


def _decimal_to_dms_rational(deg_val: float) -> tuple[IFDRational, IFDRational, IFDRational]:
    """将十进制度数转为 Pillow IFDRational 三元组 (deg, min, sec)。"""
    v = abs(float(deg_val))
    d = int(v)
    rem_min = (v - d) * 60.0
    m = int(rem_min)
    s = (rem_min - m) * 60.0
    s_scaled = int(round(s * 10000))
    return (IFDRational(d, 1), IFDRational(m, 1), IFDRational(s_scaled, 10000))


def build_gps_exif_bytes(
    lat: float,
    lon: float,
    make: str = "TestCam",
    model: str = "GeoTest-1",
    datetime_str: str = "2026:12:24 12:00:00",
) -> bytes:
    """构造带标准 GPSInfo IFD 的 EXIF 字节流（主要用于单元测试）。"""
    exif = Image.Exif()
    exif[0x010F] = make
    exif[0x0110] = model
    exif[0x0132] = datetime_str
    exif[0x8825] = {
        1: "N" if lat >= 0 else "S",
        2: _decimal_to_dms_rational(lat),
        3: "E" if lon >= 0 else "W",
        4: _decimal_to_dms_rational(lon),
    }
    return exif.tobytes()
