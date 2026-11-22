r"""汇总分类微调结果: 按变体计算均值与标准差.

输入是 `scripts/finetune_cls.py` / `finetune_lora.py` 写出的 JSON, 每个文件
对应一个 (变体, 种子). 输出一份按变体分组的汇总, 供计划书 6.2 节的判定使用:

    主结果 (full) 的 macro-F1 必须高于随机初始化基线, 且差距超过三个种子的
    标准差.

判据写成公式: 设 $\mu$ 与 $s$ 为样本均值与样本标准差, 则要求

    mu_full - mu_random > max(s_full, s_random).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


def load_records(paths: list[Path]) -> list[dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def summarise(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["variant"]].append(record)

    summary: dict[str, dict[str, Any]] = {}
    for variant, items in sorted(grouped.items()):
        accuracies = [item["test"]["accuracy"] for item in items]
        f1_scores = [item["test"]["macro_f1"] for item in items]
        summary[variant] = {
            "seeds": sorted(item["seed"] for item in items),
            "runs": len(items),
            "accuracy_mean": statistics.fmean(accuracies),
            "accuracy_std": statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0,
            "macro_f1_mean": statistics.fmean(f1_scores),
            "macro_f1_std": statistics.stdev(f1_scores) if len(f1_scores) > 1 else 0.0,
            "trainable_params": items[0].get("trainable_params"),
        }
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="汇总分类微调结果")
    parser.add_argument("--pattern", default="experiments/run/cls_*.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    paths = sorted(Path().glob(args.pattern))
    if not paths:
        raise SystemExit(f"没有匹配 {args.pattern} 的结果文件")

    summary = summarise(load_records(paths))
    print(f"{'变体':<8} {'运行':>4} {'准确率':>16} {'macro-F1':>18} {'可训练参数':>14}")
    for variant, item in summary.items():
        print(
            f"{variant:<8} {item['runs']:>4} "
            f"{item['accuracy_mean']:.4f}±{item['accuracy_std']:.4f}   "
            f"{item['macro_f1_mean']:.4f}±{item['macro_f1_std']:.4f}   "
            f"{item['trainable_params']:>14,}"
        )

    if "full" in summary and "random" in summary:
        full, random = summary["full"], summary["random"]
        gap = full["macro_f1_mean"] - random["macro_f1_mean"]
        margin = max(full["macro_f1_std"], random["macro_f1_std"])
        verdict = gap > margin
        print(f"\nfull - random = {gap:.4f}, 标准差上界 {margin:.4f} -> {'通过' if verdict else '未通过'}")
        summary["_verdict"] = {"gap": gap, "margin": margin, "passed": verdict}

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
