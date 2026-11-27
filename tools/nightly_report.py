"""生成每夜训练记录行.

为什么用工具而不是手抄:
    每夜记录需要步数范围、墙钟、吞吐、验证损失与异常五类数据, 手工抄写容易
    与日志不一致. 本工具从 JSONL 日志直接计算, 保证 nightly.md 的每一行都能
    追溯回原始记录.

用法:
    # 只打印, 不写入
    python -m tools.nightly_report --log out/log.jsonl --from-step 6001 --to-step 12000
    # 追加到 experiments/logs/m4/nightly.md
    python -m tools.nightly_report --log out/log.jsonl --from-step 6001 --to-step 12000 --append

步数范围以 global_step 为准 (绝对步数). 省略 --from-step 时取日志首步,
省略 --to-step 时取日志末步.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import date
from pathlib import Path
from typing import Any

# 异常判定阈值: 损失超出 [0, LOSS_SANE_MAX) 视为异常, 梯度峰值超过
# GRAD_ALERT 时在记录里提示. 两者只影响标注, 不影响训练.
LOSS_SANE_MAX = 100.0
GRAD_ALERT = 10.0


def read_records(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL; 只保留含 step_time_s 的训练步, 评估行单独收集."""
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "step_time_s" in record:
                records.append(record)
    return records


def read_val_records(path: Path) -> list[dict[str, Any]]:
    """读取含 val_loss 的评估行."""
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "val_loss" in record:
                records.append(record)
    return records


def build_row(
    records: list[dict[str, Any]],
    val_records: list[dict[str, Any]],
    start_step: int,
    end_step: int,
    day: str,
    note: str,
) -> tuple[str, dict[str, Any]]:
    """按 5.9 节的六列格式生成一行, 返回该行与明细."""
    wall_hours = sum(record["step_time_s"] for record in records) / 3600.0
    tok_per_s = statistics.median(record["tokens_per_s"] for record in records)
    peak_mem = max(record["peak_mem_gb"] for record in records)

    in_range_val = [record for record in val_records if start_step <= record["step"] <= end_step]
    val_text = f"{in_range_val[-1]['val_loss']:.4f}" if in_range_val else "-"

    losses = [record["loss"] for record in records]
    bad_losses = sum(1 for loss in losses if not (0.0 <= loss < LOSS_SANE_MAX))
    max_grad = max(record["grad_norm"] for record in records)

    anomaly_parts = []
    if bad_losses:
        anomaly_parts.append(f"损失异常 {bad_losses} 次")
    if max_grad > GRAD_ALERT:
        anomaly_parts.append(f"梯度峰值 {max_grad:.1f}")
    if note:
        anomaly_parts.append(note)
    anomaly_text = "; ".join(anomaly_parts) if anomaly_parts else "-"

    row = f"| {day} | {start_step}-{end_step} | {wall_hours:.2f} | {tok_per_s:.0f} | {val_text} | {anomaly_text} |"
    detail = {
        "steps": len(records),
        "wall_hours": wall_hours,
        "tok_per_s": tok_per_s,
        "val_loss": in_range_val[-1]["val_loss"] if in_range_val else None,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "peak_mem_gb": peak_mem,
        "max_grad": max_grad,
        "bad_losses": bad_losses,
    }
    return row, detail


HEADER = """# 每夜训练记录

由 `tools/nightly_report.py` 生成, 每行对应一个夜间会话.

| 日期 | 起止步 | 耗时 h | tok/s | 验证损失 | 异常 |
| --- | --- | --- | --- | --- | --- |
"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="生成每夜训练记录行")
    parser.add_argument("--log", type=Path, default=Path("out/log.jsonl"))
    parser.add_argument("--from-step", type=int, default=None)
    parser.add_argument("--to-step", type=int, default=None)
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--note", default="", help="追加到异常列的说明")
    parser.add_argument("--append", action="store_true", help="追加到 --path 指向的文件")
    parser.add_argument("--path", type=Path, default=Path("experiments/logs/m4/nightly.md"))
    args = parser.parse_args(argv)

    records = read_records(args.log)
    if not records:
        raise SystemExit(f"{args.log} 中没有训练步记录")

    start_step = args.from_step if args.from_step is not None else records[0]["step"]
    end_step = args.to_step if args.to_step is not None else records[-1]["step"]
    selected = [record for record in records if start_step <= record["step"] <= end_step]
    if not selected:
        raise SystemExit(f"步数范围 {start_step}-{end_step} 内没有记录")

    val_records = read_val_records(args.log) if args.log.exists() else []
    row, detail = build_row(selected, val_records, start_step, end_step, args.date, args.note)

    print(row)
    print("\n明细:")
    print(f"  步数 {detail['steps']}, 墙钟 {detail['wall_hours']:.2f} h, 吞吐 {detail['tok_per_s']:.0f} tok/s")
    print(
        f"  损失 {detail['loss_first']:.4f} -> {detail['loss_last']:.4f}, "
        f"显存峰值 {detail['peak_mem_gb']:.2f} GB, 梯度峰值 {detail['max_grad']:.2f}"
    )

    if args.append:
        if not args.path.exists():
            args.path.parent.mkdir(parents=True, exist_ok=True)
            args.path.write_text(HEADER, encoding="utf-8")
        with args.path.open("a", encoding="utf-8") as handle:
            handle.write(row + "\n")
        print(f"已追加到 {args.path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
