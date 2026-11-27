"""命令行入口: 在验证集上评估检查点.

输出 nats/token、bit/token, 并与语料的一阶熵 $H_1$ 比较.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from nanolm.data.blocks import TokenBlocks
from nanolm.eval.evaluate import evaluate_lm_loss
from nanolm.eval.loader import load_model, resolve_checkpoint
from nanolm.models.gpt import ModelConfig
from nanolm.train.config import TrainConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评估检查点的验证损失")
    parser.add_argument("--ckpt", default="latest", help="检查点路径或 latest")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_wsd.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/tokens"))
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-batches", type=int, default=200)
    parser.add_argument("--out", type=Path, default=Path("experiments/run/eval.json"))
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = ModelConfig.from_yaml(args.model_config)
    train_config = TrainConfig.from_yaml(args.train_config)

    checkpoint = resolve_checkpoint(args.ckpt, args.out_dir)
    model, meta = load_model(checkpoint, model_config, device)

    stats = json.loads((args.data / "stats.json").read_text(encoding="utf-8"))
    h1_bits = float(stats["h1_bits_per_token"])

    result = evaluate_lm_loss(
        model,
        TokenBlocks(args.data, split="val"),
        batch_size=args.eval_batch_size,
        max_batches=args.eval_batches,
        device=device,
        autocast_dtype=train_config.torch_dtype,
    )
    result.update(
        {
            "checkpoint": meta["path"],
            "global_step": meta["global_step"],
            "h1_bits_per_token": h1_bits,
            "gap_bits_below_h1": h1_bits - result["val_bits_per_token"],
            "device": str(device),
        }
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"检查点 {checkpoint} (step {meta['global_step']})")
    print(f"验证损失 {result['val_loss_nats']:.4f} nats/token = {result['val_bits_per_token']:.4f} bit/token")
    print(f"语料 H1  {h1_bits:.4f} bit/token; 低于 H1 {result['gap_bits_below_h1']:.4f} bit")
    print(f"统计 token 数 {int(result['tokens']):,}")
    print(f"结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
