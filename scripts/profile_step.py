"""逐组件计时: 用 CUDA event 测量前向各部分的耗时.

目的 (设计说明 5.1 节):
    训练步的总时间只能说明"整步多慢", 不能说明时间花在哪里. 本脚本把前向
    拆成嵌入、RMSNorm、注意力、SwiGLU 与输出层, 分别计时, 从而判断提速应
    优先改哪一处.

计时方式:
    每个组件先预热若干次, 再用成对 CUDA event 计时, 取中位数. 事件计时只
    统计 GPU 执行时间, 不含 Python 调度; 组件均在 `torch.no_grad` 下测量,
    因此得到的是前向内核时间, 不含反向.

限制:
    组件时间之和小于完整训练步: 后者还包含反向传播、优化器更新与梯度裁剪.
    本脚本用于排序与量级, 不用于推算总步时间.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path

import torch

from nanolm.models.gpt import GPT, ModelConfig


def timed(function: Callable[[], object], reps: int, warmup: int) -> float:
    """返回若干次调用耗时的中位数, 单位毫秒."""
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return statistics.median(samples)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="逐组件计时")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--seq-len", type=int, default=1023)
    parser.add_argument("--reps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("experiments/run/profile.json"))
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        print("需要 CUDA 设备")
        return 1

    device = torch.device("cuda")
    config = ModelConfig.from_yaml(args.model_config)
    if args.seq_len > config.context_length:
        raise SystemExit("seq_len 超过模型的 context_length")

    model = GPT(config).to(device).eval()
    block = model.blocks[0]
    ids = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        embedded = model.token_embedding(ids).detach()
        normed = block.norm1(embedded)
        ffn_input = block.norm2(embedded)
        final = model.final_norm(embedded)

    components: dict[str, Callable[[], object]] = {
        "token_embedding": lambda: model.token_embedding(ids),
        "rms_norm": lambda: block.norm1(embedded),
        "attention": lambda: block.attn(normed),
        "swiglu": lambda: block.ffn(ffn_input),
        "lm_head": lambda: model.lm_head(final),
    }

    results: dict[str, float] = {}
    for name, function in components.items():
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            results[name] = timed(function, args.reps, args.warmup)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        forward_ms = timed(lambda: model(ids), args.reps, args.warmup)

    total_component_ms = sum(results.values())
    shares = {name: value / total_component_ms for name, value in results.items()}

    payload = {
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "reps": args.reps,
        "components_ms": results,
        "component_shares": shares,
        "forward_total_ms": forward_ms,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"批次 {args.batch_size} x {args.seq_len}, 计时 {args.reps} 次")
    for name in results:
        print(f"  {name:<16} {results[name]:7.2f} ms  {shares[name]:6.1%}")
    print(f"  {'组件合计':<14} {total_component_ms:7.2f} ms")
    print(f"  {'完整前向':<14} {forward_ms:7.2f} ms")
    print(f"结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
