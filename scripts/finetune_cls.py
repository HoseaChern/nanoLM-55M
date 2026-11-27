"""命令行入口: 分类微调的三条基线.

变体 (设计说明 8 节):
    full    预训练权重 + 全参数微调 (主结果)
    probe   预训练权重冻结 + 只训练分类头 (线性探针)
    random  随机初始化 + 全参数微调 (架构容量基线)

每个变体用同一个 seed 参数重复多次, 由外层脚本汇总均值与标准差.
"""

from __future__ import annotations

import os

# 与训练入口一致: 降低长序列下的显存碎片
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ruff: noqa: E402
import argparse
import json
import random
import sys  # noqa: E402
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from nanolm.data.cls import load_split
from nanolm.eval.loader import resolve_checkpoint
from nanolm.models.classifier import ClassifierModel
from nanolm.models.gpt import GPT, ModelConfig
from nanolm.train.finetune import FinetuneConfig, build_loader, train_classifier


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="THUCNews 分类微调")
    parser.add_argument("--variant", choices=("full", "probe", "random"), default="full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/finetune_cls.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/cls"))
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = ModelConfig.from_yaml(args.model_config)
    config = FinetuneConfig.from_yaml(args.config)

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    num_classes = len(meta["label_names"])

    if args.variant == "random":
        backbone = GPT(model_config)
        checkpoint = "random"
    else:
        checkpoint = str(resolve_checkpoint(args.ckpt, args.out_dir))
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if payload["meta"]["model_config"] != asdict(model_config):
            raise SystemExit("检查点的模型配置与当前配置不一致")
        backbone = GPT(model_config)
        backbone.load_state_dict(payload["model"])

    if args.variant == "probe":
        for parameter in backbone.parameters():
            parameter.requires_grad_(False)

    model = ClassifierModel(backbone, num_classes).to(device)

    loaders = {}
    for name, shuffle in (("train", True), ("val", False), ("test", False)):
        ids, mask, labels = load_split(args.data, name)
        loaders[name] = build_loader(ids, mask, labels, config.batch_size, shuffle=shuffle, seed=args.seed)

    result = train_classifier(
        model,
        loaders["train"],
        loaders["val"],
        loaders["test"],
        config,
        device,
    )
    result.update(
        {
            "variant": args.variant,
            "seed": args.seed,
            "checkpoint": checkpoint,
            "num_classes": num_classes,
            "batch_size": config.batch_size,
            "lr": config.lr,
            "max_len": meta["max_len"],
        }
    )

    out_path = args.out or Path("experiments/run") / f"cls_{args.variant}_s{args.seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    test = result["test"]
    print(
        f"{args.variant} seed={args.seed}: test acc {test['accuracy']:.4f}, "
        f"macro-F1 {test['macro_f1']:.4f}, best epoch {result['best_epoch']}, "
        f"trainable {result['trainable_params']:,}"
    )
    print(f"结果已写入 {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
