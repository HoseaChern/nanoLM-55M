"""bf16 矩阵乘峰值算力标定.

理论 (计划书 1.1 与 7.1 节):
    对 $(n, n) \\times (n, n)$ 的矩阵乘, 每个输出元素需要 $n$ 次乘加, 即
    $2n$ FLOP; 输出共 $n^2$ 个元素, 故总运算量

        F = 2 * n^3   [FLOP].

    以 CUDA event 计时得到 $t$ 秒, 则吞吐为 $P = F / t$.

为什么需要这个数:
    1. 7.1 节的 MFU = C_tok * tok/s / P_peak, 分母必须实测, 不能取厂商标称;
    2. 计划书 1.1 从公开基线反推了 P_eff = 1.27e13 FLOP/s. 把该值除以本例
       测得的峰值, 得到"计划吞吐需要多少 MFU". 若该比例超出常见范围
       [0.15, 0.50], 说明计划的时间预算不可达, 必须在 M4 之前改 batch 或目标.

注意: 这里测的是单条大矩阵乘, 没有逐元素算子与访存停顿, 因此是本机算力的
上界; 训练的实际利用率只会低于该值.

预热次数为何取 200:
    笔记本 GPU 在空闲时会把 SM 频率降到数百 MHz. 实测 5 次预热(约 30 ms)
    只得到 22.8 TFLOPS, 200 次预热(约 1.2 s)得到 30.5 TFLOPS. 预热不足会
    把降频状态记成峰值, 从而使后面的 MFU 判断失真.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

import torch
import yaml

from tools.count_params import closed_form, load_config

# 计划书 1.1 从公开基线反推的有效算力. 这里作为常量出现, 便于与实测峰值比较.
PLANNED_PEFF = 1.27e13  # FLOP/s

# MFU 的合理窗口. 低于下界说明计划过于乐观, 高于上界说明测量或假设有误.
MFU_LOW = 0.15
MFU_HIGH = 0.50


def measure_peak(size: int, reps: int, warmup: int) -> dict[str, float]:
    """测量单条 bf16 矩阵乘的耗时并换算为 TFLOPS.

    返回值为每次迭代的耗时(毫秒)与相应的 TFLOPS, 供上层取中位数.
    """
    device = torch.device("cuda")
    # 输入取标准正态分布, 数值范围与训练时的激活同量级, 避免次正规数拖慢.
    left = torch.randn(size, size, device=device, dtype=torch.bfloat16)
    right = torch.randn(size, size, device=device, dtype=torch.bfloat16)

    for _ in range(warmup):
        torch.mm(left, right)
    torch.cuda.synchronize()

    flops = 2.0 * size**3
    times_ms: list[float] = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        torch.mm(left, right)
        end.record()
        end.synchronize()
        times_ms.append(start.elapsed_time(end))

    del left, right
    torch.cuda.empty_cache()

    tflops = [flops / (ms * 1e-3) / 1e12 for ms in times_ms]
    return {
        "median_ms": statistics.median(times_ms),
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "median_tflops": statistics.median(tflops),
        "max_tflops": max(tflops),
        "min_tflops": min(tflops),
    }


def describe_budget(model_config: Path | None, train_config: Path | None, peak_tflops: float) -> dict[str, float]:
    """由模型与训练配置推算每 token 的 FLOPs 与预测的 step time.

    每 token 的训练 FLOPs 由计划书 1.1 的公式给出:

        C_tok = 6N + 12 * L * T * d

    前一项是参数矩阵乘 (前向 2N, 反向 4N), 后一项是注意力中的 QK^T 与 AV
    (前向 4LTd, 反向 2 倍).
    """
    if model_config is None or train_config is None:
        return {}

    model = load_config(model_config)
    train = load_config_train(train_config)

    params = closed_form(model)["total"]
    c_tok = 6 * params + 12 * model["n_layers"] * train["context_length"] * model["d_model"]
    batch_tokens = train["batch_size"] * train["context_length"] * train["grad_accum"]

    return {
        "params": params,
        "c_tok_flops": c_tok,
        "effective_batch_tokens": batch_tokens,
        "predicted_step_time_s": c_tok * batch_tokens / PLANNED_PEFF,
        "predicted_tokens_per_s": PLANNED_PEFF / c_tok,
        "implied_mfu": PLANNED_PEFF / (peak_tflops * 1e12),
    }


def file_sha256(path: Path) -> str:
    """计算文件的 SHA-256, 用于在结果中固定依赖锁的版本."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config_train(path: Path) -> dict[str, int]:
    """读取训练配置中本脚本需要的三个量."""
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    missing = [key for key in ("batch_size", "context_length", "grad_accum") if key not in config]
    if missing:
        raise SystemExit(f"训练配置 {path} 缺少字段: {missing}")
    return {key: config[key] for key in ("batch_size", "context_length", "grad_accum")}


def main() -> int:
    parser = argparse.ArgumentParser(description="标定 bf16 矩阵乘峰值算力")
    parser.add_argument("--size", type=int, default=4096, help="方阵边长, 默认 4096")
    parser.add_argument("--reps", type=int, default=20, help="计时次数, 默认 20")
    parser.add_argument("--warmup", type=int, default=200, help="预热次数, 默认 200, 用于等待 GPU 升频")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_wsd.yaml"))
    parser.add_argument("--uv-lock", type=Path, default=Path("../../uv.lock"), help="工作区根目录的 uv.lock")
    parser.add_argument("--out", type=Path, default=None, help="将结果写入 JSON")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("未检测到 CUDA 设备, 无法标定.")
        return 1

    torch.cuda.reset_peak_memory_stats()
    stats = measure_peak(args.size, args.reps, args.warmup)
    peak_mem_gib = torch.cuda.max_memory_allocated() / 1024**3

    budget = describe_budget(args.model_config, args.train_config, stats["median_tflops"])

    print(f"矩阵乘: ({args.size}, {args.size}) x ({args.size}, {args.size}), bf16")
    print(f"迭代: {args.reps} 次, 预热 {args.warmup} 次")
    print(f"耗时中位数: {stats['median_ms']:.2f} ms")
    print(f"峰值算力:   {stats['median_tflops']:.1f} TFLOPS (最大 {stats['max_tflops']:.1f})")
    print(f"显存峰值:   {peak_mem_gib:.2f} GiB")

    if budget:
        print("\n按计划书 1.1 的 P_eff = 1.27e13 FLOP/s 推算:")
        print(f"  参数量            {int(budget['params']):,}")
        print(f"  每 token FLOPs    {budget['c_tok_flops']:.4e}")
        print(f"  有效 batch        {int(budget['effective_batch_tokens']):,} token/步")
        print(f"  预测 step time    {budget['predicted_step_time_s']:.2f} s")
        print(f"  预测吞吐          {budget['predicted_tokens_per_s']:.0f} tok/s")
        print(f"  所需 MFU          {budget['implied_mfu']:.3f}")
        in_window = MFU_LOW <= budget["implied_mfu"] <= MFU_HIGH
        print(f"  是否落在 [{MFU_LOW}, {MFU_HIGH}]: {'是' if in_window else '否'}")

    if args.out is not None:
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "matmul_size": args.size,
            "reps": args.reps,
            "peak_tflops_median": stats["median_tflops"],
            "peak_tflops_max": stats["max_tflops"],
            "peak_mem_gib": peak_mem_gib,
            "planned_peff_flops": PLANNED_PEFF,
            "uv_lock_sha256": file_sha256(args.uv_lock) if args.uv_lock.exists() else None,
            **budget,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n结果已写入 {args.out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
