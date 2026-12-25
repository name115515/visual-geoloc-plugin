"""在 40 张零 EXIF 基准集上批量运行 geoloc_tool，并导出 evaluate.py 兼容的 JSONL。

用法：
    .\\.venv\\Scripts\\python.exe -m geoloc_tool.bench --mode local --out results/tool_m2_local_raw.jsonl
    .\\.venv\\Scripts\\python.exe evaluate.py results/tool_m2_local_raw.jsonl
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from .pipeline import GeoLocatorPipeline, to_eval_record


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="批量评测 geoloc_tool 流水线")
    p.add_argument("--images", default="dataset/images", help="测试图片目录")
    p.add_argument("--out", default="results/tool_m2_local_raw.jsonl", help="输出 JSONL 路径")
    p.add_argument("--mode", choices=("auto", "local", "vlm", "hybrid"), default="local")
    p.add_argument("--no-verify", action="store_true", help="关闭 L3 卫星核验")
    p.add_argument("--use-exif", action="store_true", help="允许 L0 读取 EXIF（基准评测默认关闭以防泄露）")
    args = p.parse_args(argv)

    img_dir = Path(args.images)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    images = sorted(img_dir.glob("*.jpg"))
    pipeline = GeoLocatorPipeline()
    stage_counts: Counter[str] = Counter()

    print(f"开始批量评测: {len(images)} 张图 | mode={args.mode} | use_exif={args.use_exif}")
    with open(out_path, "w", encoding="utf-8") as fout:
        for idx, img_path in enumerate(images, start=1):
            res = pipeline.locate(
                img_path,
                use_exif=args.use_exif,
                mode=args.mode,
                enable_l3=not args.no_verify,
            )
            stage_counts[res.route_stage] += 1
            rec = to_eval_record(res, image_id=img_path.stem)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if res.route_stage == "L2_local_ocr_rescued" or idx % 10 == 0 or idx == len(images):
                tag = f" -> {res.candidates[0].place[:36]}" if res.route_stage == "L2_local_ocr_rescued" else ""
                print(f"  [{idx:2d}/{len(images)}] {img_path.stem} | {res.route_stage}{tag}")

    print("\n路由分布:", dict(stage_counts))
    print(f"已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
