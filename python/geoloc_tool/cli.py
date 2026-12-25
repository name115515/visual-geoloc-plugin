"""geoloc_tool 命令行入口（四级漏斗 L0 EXIF → L1 校准 GeoCLIP → L2 OCR/VLM → L3 卫星核验）。

用法示例：
    .\\.venv\\Scripts\\python.exe -m geoloc_tool dataset/images/img_030.jpg
    .\\.venv\\Scripts\\python.exe -m geoloc_tool dataset/images/img_011.jpg --mode local --satellite
    .\\.venv\\Scripts\\python.exe -m geoloc_tool my_photo.jpg --ignore-exif --json
"""
import argparse
import sys
from pathlib import Path

from .pipeline import GeoLocatorPipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="geoloc_tool",
        description="视觉地理定位工具（L0 EXIF 优先 → L1 校准 GeoCLIP → L2 OCR/VLM → L3 卫星核验）",
    )
    p.add_argument("image_path", help="待定位图片路径")
    p.add_argument("--ignore-exif", action="store_true", help="忽略并剥离 EXIF GPS，强制纯视觉盲测")
    p.add_argument(
        "--mode",
        choices=("auto", "local", "vlm", "hybrid"),
        default="auto",
        help="定位模式：auto（快路径+自动降级）/ local（纯本地）/ vlm（纯多模态，不加载 GeoCLIP/OCR）/ hybrid（强制融合）",
    )
    p.add_argument("--no-verify", action="store_true", help="关闭 L3 低置信多候选卫星/街景核验")
    p.add_argument("--no-plonk", action="store_true", help="禁用可选的 PLONK-YFCC 第二 L1 引擎与跨范式共识")
    p.add_argument("--satellite", action="store_true", help="强制为最终 Top-1 拉取 Esri 卫星俯视图")
    p.add_argument("--zoom", type=int, default=16, help="卫星图缩放级别（默认 16）")
    p.add_argument("--top-k", type=int, default=5, help="GeoCLIP 空间去重候选点数（默认 5）")
    p.add_argument("--json", action="store_true", help="仅输出纯 JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    img_path = Path(args.image_path)
    if not img_path.is_file():
        print(f"错误：找不到图片文件 {img_path}", file=sys.stderr)
        return 1

    pipeline = GeoLocatorPipeline()
    result = pipeline.locate(
        img_path,
        use_exif=not args.ignore_exif,
        mode=args.mode,
        enable_l3=not args.no_verify,
        attach_satellite=args.satellite,
        top_k=args.top_k,
        zoom=args.zoom,
        use_plonk=not args.no_plonk,
    )

    if args.json:
        print(result.to_json(indent=2))
        return 0

    ex = result.exif_info
    print(f"=== geoloc_tool | {img_path.name} ===")
    print(
        f"[L0 EXIF] has_exif={ex.get('has_exif', False)} | has_gps={ex.get('has_gps', False)} "
        f"| camera='{ex.get('camera', '')}' | used_shortcut={ex.get('used_for_shortcut', False)}"
    )
    print(
        f"模式: {result.mode} | 最终路由: {result.route_stage} | "
        f"已剥离 EXIF: {result.exif_stripped} | 经验半径: ±{result.estimated_radius_km:.0f} km"
    )
    if result.route_stage != "L0_exif_gps" and result.mode != "vlm_only":
        if result.mode != "local_l1_plonk":
            print(
                f"GeoCLIP 参考: 单点raw={result.top1_prob_raw * 100:5.2f}% | "
                f"25km(T=1)={result.region_prob_25km * 100:5.2f}% | "
                f"25km校准(T={result.temperature})={result.calibrated_prob_25km * 100:5.2f}% | "
                f"密度(1km/25km)={result.pred_density_1km}/{result.pred_density_25km}"
            )
        if result.plonk_prob_25km > 0.0 or result.plonk_spread_km is not None:
            sp = f"{result.plonk_spread_km:.1f} km" if result.plonk_spread_km is not None else "N/A"
            print(f"PLONK-YFCC 参考: 25km 校准簇置信={result.plonk_prob_25km * 100:5.2f}% | 粒子中位离散度={sp}")

    print("\nTop 候选位置:")
    for i, c in enumerate(result.candidates, start=1):
        name = f" | {c.place}" if c.place else ""
        rad = f" | ±{c.radius_km:.0f}km" if c.radius_km is not None else ""
        print(f"  #{i} [{c.source}] ({c.lat:8.4f}, {c.lon:9.4f}) | 置信={c.prob * 100:5.1f}%{rad}{name}")
        if c.reason:
            print(f"       依据: {c.reason}")
        if c.satellite_path:
            print(f"       卫星图: {c.satellite_path}")
        if c.streetview_path:
            print(f"       街景图: {c.streetview_path}")

    if result.ocr_items:
        print(f"\nOCR 文字（前 {min(6, len(result.ocr_items))}/{len(result.ocr_items)} 条）:")
        for it in result.ocr_items[:6]:
            print(f"  [{it.score:.2f}] {it.text}")

    if result.notes:
        print("\n流程记录:")
        for n in result.notes:
            print(f"  - {n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
