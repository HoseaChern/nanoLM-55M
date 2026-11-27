"""学习率校准: 固定初始化与数据顺序, 只改峰值学习率.

为什么单独跑, 而不是从预训练里截取 (复现步骤 §5):
    预训练一旦启动, 中途改学习率会让后续轨迹与检查点语义脱节; 校准必须是
    独立的短程实验, 且与正式训练共用同一份数据与同一套训练步 (微批 6,
    累积 16, bf16).

与正式调度的差别:
    正式训练用 WSD, warmup 为 300 步. 校准只跑 300 步, 若沿用 WSD 则三组
    都停留在 warmup 段, 学习率到不了峰值, 比较失去意义. 因此校准改用
    "50 步线性升温后恒定"的调度, 三组在相同的前 50 步内到达各自峰值,
    之后的 250 步可直接比较损失与梯度.

判据:
    取最后 50 步的平均训练损失; 损失出现 NaN/Inf 或超过 100 视为发散, 该组
    提前终止. 若三组都未发散, 取损失最小者; 若 3e-3 仍最优, 说明扫描上界
    未闭合, 报告中注明.
"""

from __future__ import annotations

import os

# 与训练入口一致: 必须在 import torch 之前设置
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ruff: noqa: E402
import argparse
import json
import math
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import torch

from nanolm.data.blocks import TokenBlocks
from nanolm.models.gpt import GPT, ModelConfig
from nanolm.train.checkpoint import configure_determinism
from nanolm.train.config import TrainConfig
from nanolm.train.loop import Trainer
from nanolm.train.optimizer import build_optimizer
from nanolm.train.scheduler import build_warmup_constant

# 判据: 取最后 TAIL_WINDOW 步的平均损失; 损失超过 DIVERGENCE_LOSS 视为发散.
TAIL_WINDOW = 50
DIVERGENCE_LOSS = 100.0


def run_one(
    model_config: ModelConfig,
    base_config: TrainConfig,
    data_root: Path,
    lr: float,
    steps: int,
    device: torch.device,
    sweep_warmup: int,
) -> dict[str, float | bool]:
    """跑一组学习率, 返回该组的汇总指标."""
    # 每次重建模型前固定种子, 三组的初始权重完全相同
    configure_determinism(base_config.seed)
    data = TokenBlocks(data_root, split="train", seed=base_config.seed)
    model = GPT(model_config).to(device)

    # 用 replace 把峰值学习率写进配置, 优化器与调度器都从同一处取值
    config = replace(base_config, lr_peak=lr)
    optimizer = build_optimizer(model, config)
    scheduler = build_warmup_constant(optimizer, sweep_warmup)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        data=data,
        config=config,
        device=device,
    )

    losses: list[float] = []
    grad_norms: list[float] = []
    diverged = False

    for _ in range(steps):
        metrics = trainer.step()
        losses.append(metrics["loss"])
        grad_norms.append(metrics["grad_norm"])
        if not math.isfinite(metrics["loss"]) or metrics["loss"] > DIVERGENCE_LOSS:
            diverged = True
            break

    tail = losses[-TAIL_WINDOW:] if len(losses) >= TAIL_WINDOW else losses
    return {
        "lr": lr,
        "steps_run": len(losses),
        "loss_last50": statistics.fmean(tail),
        "loss_final": losses[-1],
        "grad_max": max(grad_norms),
        "diverged": diverged,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="学习率三点校准")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_wsd.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/tokens"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--learning-rates", type=float, nargs="+", default=[1e-3, 2e-3, 3e-3])
    parser.add_argument("--sweep-warmup", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("experiments/run/lr_sweep.json"))
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = ModelConfig.from_yaml(args.model_config)
    train_config = TrainConfig.from_yaml(args.train_config)

    results = []
    for lr in args.learning_rates:
        print(f"\n=== lr={lr:g}, {args.steps} 步, 升温 {args.sweep_warmup} 步 ===", flush=True)
        result = run_one(model_config, train_config, args.data, lr, args.steps, device, args.sweep_warmup)
        results.append(result)
        print(
            f"lr={lr:g} | 末 50 步损失 {result['loss_last50']:.4f} | "
            f"最终损失 {result['loss_final']:.4f} | 梯度最大 {result['grad_max']:.2f} | "
            f"发散 {result['diverged']}",
            flush=True,
        )

    healthy = [result for result in results if not result["diverged"]]
    chosen = min(healthy, key=lambda item: item["loss_last50"])["lr"] if healthy else None

    payload = {
        "steps": args.steps,
        "sweep_warmup": args.sweep_warmup,
        "seed": train_config.seed,
        "device": str(device),
        "results": results,
        "chosen_lr": chosen,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n汇总:")
    for result in results:
        print(f"  lr={result['lr']:g}: 末 50 步 {result['loss_last50']:.4f}")
    print(f"选定 lr: {chosen}")
    print(f"结果已写入 {args.out}")
    return 0 if chosen is not None else 1


if __name__ == "__main__":
    sys.exit(main())
