"""统一数据协议定义（用标准库 dataclass，无额外依赖）。

你可以把 Python 的 @dataclass 理解成 C++ 里的 struct：
它会自动帮你生成构造函数、打印格式和比较方法。
"""
from dataclasses import asdict, dataclass, field
import json
from typing import Optional


@dataclass
class OCRItem:
    """单条 OCR 识别结果。"""

    text: str       # 识别到的文字内容
    score: float    # OCR 置信度（0~1）
    area: float     # 文本框外接矩形面积（像素²，越大说明画面里越显眼）


@dataclass
class Candidate:
    """单个候选定位点（用于多候选排序、地图画圈与 L3 证据核验）。"""

    lat: float                              # 纬度（统一 WGS-84 标准）
    lon: float                              # 经度（统一 WGS-84 标准）
    prob: float                             # 局部聚合概率或置信分（0~1）
    place: str = ""                         # 可读地名（如 "Big Ben, London, UK"）
    source: str = "geoclip"                 # 来源：geoclip / ocr / vlm / fused
    radius_km: Optional[float] = None       # 该候选对应的不确定度半径（km）
    reason: str = ""                        # 简短推理依据
    satellite_path: Optional[str] = None    # 已拉取的卫星俯视核验图路径
    streetview_path: Optional[str] = None   # 已拉取的街景参考图路径


@dataclass
class LocateResult:
    """一次完整视觉定位调用的标准化返回结果。"""

    image_path: str
    exif_stripped: bool
    mode: str                               # 运行模式：exif / local_l1 / local_l1_plonk / local_fallback / vlm_only / hybrid_vlm
    route_stage: str                        # 路由阶段：L1_geoclip_fastpath / L1_geoclip_low_conf 等
    candidates: list[Candidate] = field(default_factory=list)
    top1_prob_raw: float = 0.0              # 未聚合、未校准的单点 Softmax 概率（留作对照）
    region_prob_25km: float = 0.0           # T=1 时的 25 km 区域聚合概率
    calibrated_prob_25km: float = 0.0       # 温度缩放后的 25 km 区域聚合概率（ECE≈0.061）
    temperature: float = 1.4293             # 5 折交叉验证最优温度参数 T
    pred_density_1km: int = 0               # Top-1 周围 1 km 内的候选点数（衡量热度稀释）
    pred_density_25km: int = 0              # Top-1 周围 25 km 内的候选点数
    plonk_prob_25km: float = 0.0            # PLONK-YFCC 校准后的 25 km 粒子簇置信度（0~1）
    plonk_spread_km: Optional[float] = None # PLONK 64 颗球面粒子到主众数的中位离散度（km）
    estimated_radius_km: float = 500.0      # 经验不确定度半径（km）
    exif_info: dict = field(default_factory=dict)  # L0 尝试读取的 EXIF / GPS 元数据留痕
    ocr_items: list[OCRItem] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        """递归转换为普通 dict，便于序列化为 JSON 或给 FastAPI/MCP 返回。"""
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        """导出为可读的 UTF-8 JSON 字符串（ensure_ascii=False 保留中文）。"""
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
