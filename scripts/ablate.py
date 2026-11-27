"""命令行入口: 架构消融.

每个变体在相同的 token 预算、数据顺序与学习率下训练, 结束时报告训练损失与
验证损失. 结果写入 experiments/logs/m8/ablation-<日期>.json.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import torch

from nanolm.data.blocks import TokenBlocks
from nanolm.models.ablation import build_variant, parameter_count
from nanolm.models.gpt import ModelConfig
from nanolm.train.checkpoint import configure_determinism
from nanolm.train.config import TrainConfig
from nanolm.train.loop import Trainer
from nanolm.train.optimizer import build_optimizer
from nanolm.train.scheduler import build_warmup_constant

VARIANTS = ("baseline", "post_ln", "layernorm", "no_rope", "no_qk_norm", "gelu", "untied")


def run_variant(name, model_config, train_config, data_root, args, device):
    configure_determinism(train_config.seed)
    data = TokenBlocks(data_root, split="train", seed=train_config.seed)
    val_data = TokenBlocks(data_root, split="val", seed=train_config.seed)

    model = build_variant(name, model_config).to(device)
    if args.compile:
        model = torch.compile(model)

    optimizer = build_optimizer(model, train_config)
    scheduler = build_warmup_constant(optimizer, warmup_steps=args.warmup)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        data=data,
        config=train_config,
        device=device,
    )

    losses = []
    started = time.perf_counter()
    for _ in range(args.steps):
        metrics = trainer.step()
        losses.append(metrics["loss"])
    elapsed = time.perf_counter() - started

    evaluation = trainer.evaluate(val_data, batch_size=args.eval_batch_size, max_batches=args.eval_batches)
    tail = losses[-20:]
    return {
        "variant": name,
        "params": parameter_count(model),
        "steps": args.steps,
        "train_loss_last20": statistics.fmean(tail),
        "val_loss": evaluation["val_loss"],
        "val_bits_per_token": evaluation["val_bits_per_token"],
        "elapsed_s": elapsed,
        "tokens_per_s": args.steps * train_config.tokens_per_step / elapsed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="架构消融")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--eval-batches", type=int, default=100)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_wsd.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/tokens"))
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--seed", type=int, default=None, help="覆盖训练配置中的种子, 用于估计噪声")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = ModelConfig.from_yaml(args.model_config)
    train_config = TrainConfig.from_yaml(args.train_config)
    if args.seed is not None:
        train_config = replace(train_config, seed=args.seed)

    results = []
    for name in args.variants:
        print(f"=== {name} ===", flush=True)
        result = run_variant(name, model_config, train_config, args.data, args, device)
        print(
            f"{name}: params {result['params']:,}, train {result['train_loss_last20']:.4f}, "
            f"val {result['val_loss']:.4f}, {result['tokens_per_s']:.0f} tok/s",
            flush=True,
        )
        results.append(result)

    out_path = args.out or Path("experiments/logs/m8") / f"ablation-{date.today().isoformat()}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": train_config.seed,
        "steps": args.steps,
        "warmup": args.warmup,
        "effective_batch": train_config.tokens_per_step,
        "compile": args.compile,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"结果已写入 {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
