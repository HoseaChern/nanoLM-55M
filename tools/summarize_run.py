"""汇总训练日志: 稳定段的 step time、吞吐、显存与预算常数.

为什么需要单独汇总:
    单个 step 的计时受编译、显存分配与后台进程影响, 波动可达数倍; 设计说明
    5.1 节规定以多步平均为准. 本工具读取 JSONL 日志, 丢弃前 --skip 步的
    预热段, 再取中位数与均值.

输出字段的公式 (设计说明 5.1、5.2 与复现步骤 §4):
    $C_{tok} = 6N + 12 L T d$           每 token 的训练 FLOPs
    $P_{eff} = C_{tok} \\cdot \\text{tok/s}$     有效算力
    $\\mathrm{MFU} = P_{eff} / P_{peak}$        峰值利用率
    $c = (M_{peak} - 16N) / (2 L B T d)$        激活系数上界
其中 $T$ 取实际序列长度(块长减 1), $M_{peak}$ 是整卡峰值显存; 由于峰值里还
包含 logits 与交叉熵的临时张量, $c$ 只能作为上界, 不能当作纯激活量.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

from nanolm.models.gpt import ModelConfig
from nanolm.train.config import TrainConfig

# 每参数的状态字节: bf16 权重 2 + bf16 梯度 2 + fp32 主权重 4 + Adam 一阶/二阶 8
STATE_BYTES_PER_PARAM = 16
# 显存单位换算: 报告中用十进制 GB
BYTES_PER_GB = 1e9


def read_metrics(path: Path) -> list[dict[str, Any]]:
    """读取 JSONL 中带 step_time_s 的行; 评估行会被过滤掉."""
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "step_time_s" in record:
                records.append(record)
    return records


def latest_peak_tflops() -> float | None:
    """从 M0 的归档里读实测峰值算力; 找不到时返回 None."""
    candidates = sorted(Path("experiments/logs").glob("m0-*.json"))
    if not candidates:
        return None
    payload = json.loads(candidates[-1].read_text(encoding="utf-8"))
    return float(payload.get("peak_tflops_median", 0.0)) or None


def summarize(
    records: list[dict[str, Any]],
    model_config: ModelConfig,
    train_config: TrainConfig,
    skip: int,
    peak_tflops: float | None,
) -> dict[str, Any]:
    kept = records[skip:]
    if not kept:
        raise SystemExit(f"去掉前 {skip} 步后没有剩余记录")

    step_times = [record["step_time_s"] for record in kept]
    tokens_per_s = [record["tokens_per_s"] for record in kept]
    peak_mem_gb = max(record["peak_mem_gb"] for record in records)

    params = _count_params(model_config)
    seq_len = train_config.context_length - 1
    c_tok = 6 * params + 12 * model_config.n_layers * seq_len * model_config.d_model

    median_tokens_per_s = statistics.median(tokens_per_s)
    p_eff = c_tok * median_tokens_per_s

    # 峰值显存减去参数/优化器状态 (16 字节/参数), 再除以单层的激活规模; 上界
    activation_bytes = max(peak_mem_gb * BYTES_PER_GB - STATE_BYTES_PER_PARAM * params, 0.0)
    c_estimate = activation_bytes / (
        2 * model_config.n_layers * train_config.batch_size * seq_len * model_config.d_model
    )

    result: dict[str, Any] = {
        "steps_logged": len(records),
        "steps_used": len(kept),
        "skip": skip,
        "median_step_time_s": statistics.median(step_times),
        "median_tokens_per_s": median_tokens_per_s,
        "peak_mem_gb": peak_mem_gb,
        "params": params,
        "c_tok_flops": c_tok,
        "p_eff_flops": p_eff,
        "c_estimate": c_estimate,
    }
    if peak_tflops:
        result["peak_tflops"] = peak_tflops
        result["mfu"] = p_eff / (peak_tflops * 1e12)
    return result


def _count_params(config: ModelConfig) -> int:
    """闭式参数公式, 与 tools/count_params.py 和 Plan 3.2 节一致."""
    vocab, d_model, layers = config.vocab_size, config.d_model, config.n_layers
    head_dim = d_model // config.n_heads
    # MHA: Q/O 各 d^2, K/V 各 d^2, 合计 4 d^2; 再加 SwiGLU 与两组归一化
    per_layer = 4 * d_model**2 + 3 * d_model * config.ffn_hidden + 2 * d_model + 2 * head_dim
    return vocab * d_model + layers * per_layer + d_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="汇总训练日志")
    parser.add_argument("--log", type=Path, default=Path("out/m3/log.jsonl"))
    parser.add_argument("--out", type=Path, default=None, help="写入 JSON 的路径")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_wsd.yaml"))
    parser.add_argument("--skip", type=int, default=20, help="丢弃前 N 步的预热段")
    parser.add_argument("--from-step", type=int, default=None, help="只统计该步及之后")
    parser.add_argument("--to-step", type=int, default=None, help="只统计该步及之前")
    args = parser.parse_args(argv)

    records = read_metrics(args.log)
    if args.from_step is not None:
        records = [record for record in records if record["step"] >= args.from_step]
    if args.to_step is not None:
        records = [record for record in records if record["step"] <= args.to_step]
    result = summarize(
        records,
        ModelConfig.from_yaml(args.model_config),
        TrainConfig.from_yaml(args.train_config),
        skip=args.skip,
        peak_tflops=latest_peak_tflops(),
    )

    print(f"使用步数 {result['steps_used']} (跳过 {result['skip']} 步)")
    print(f"step time 中位数 {result['median_step_time_s']:.3f} s")
    print(f"吞吐中位数       {result['median_tokens_per_s']:.0f} tok/s")
    print(f"显存峰值         {result['peak_mem_gb']:.2f} GB")
    print(f"有效算力         {result['p_eff_flops']:.3e} FLOP/s")
    if "mfu" in result:
        print(f"MFU              {result['mfu']:.3f}")
    print(f"激活系数上界 c   {result['c_estimate']:.1f}")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
