"""geoloc_tool —— 基于开源与多模态证据融合的视觉地理定位工具内核。

模块结构：
    - schemas.py        : 统一数据协议（OCRItem / Candidate / LocateResult）
    - coords.py         : 球面距离、WGS-84 ↔ GCJ-02 转换、瓦片坐标与经验半径映射
    - exif_tools.py     : L0 EXIF / GPS 元数据提取与 Null Island 过滤
    - geoclip_engine.py : L1 本地 GeoCLIP 检索 + 25 km 区域聚合 + 温度缩放 (T=1.4293)
    - ocr_engine.py     : L1.5 本地 RapidOCR 文字提取（无长度截断）
    - vlm_client.py     : L2/L3 多模态大模型客户端（纯视觉 / 融合 / 参考图核验）
    - map_tools.py      : 地理编码（Photon / 可选高德）、Esri 免 Key 卫星拼图、Mapillary 街景
    - pipeline.py       : 四级漏斗编排器与 4 个正交模式（auto / local / vlm / hybrid）
    - cli.py / bench.py : 单图命令行与 40 图批量评测入口
    - mcp_server.py     : 零依赖 stdio MCP 服务（驱动 Antigravity 与 DSH 插件）
    - web_app.py        : 本地 FastAPI + Leaflet 交互式地图工作台
"""
from .pipeline import GeoLocatorPipeline
from .plonk_engine import PlonkEngine
from .schemas import Candidate, LocateResult, OCRItem

__version__ = "0.5.1"

__all__ = ["__version__", "Candidate", "GeoLocatorPipeline", "LocateResult", "OCRItem", "PlonkEngine"]
