"""命令行入口: LoRA 分类微调 (附录对照).

流程与 `finetune_cls.py` 相同, 区别是骨干全部冻结, 只有 q_proj/v_proj 的
低秩适配器与分类头可训练. 可训练参数比例写入结果, 用于与全参数微调比较.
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
from nanolm.models.lora import apply_lora
from nanolm.train.finetune import FinetuneConfig, build_loader, train_classifier


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRA 分类微调")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--config", type=Path, default=Path("configs/finetune_cls.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/cls"))
    parser.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_config = ModelConfig.from_yaml(args.model_config)
    config = FinetuneConfig.from_yaml(args.config)

    checkpoint = resolve_checkpoint(args.ckpt, args.out_dir)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload["meta"]["model_config"] != asdict(model_config):
        raise SystemExit("检查点的模型配置与当前配置不一致")

    backbone = GPT(model_config)
    backbone.load_state_dict(payload["model"])
    backbone.to(device)

    # 先冻结全部骨干, 再插入适配器; 新参数默认可训练
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    replaced = apply_lora(backbone, tuple(args.targets), config.lora_rank, config.lora_alpha)

    meta = json.loads((args.data / "meta.json").read_text(encoding="utf-8"))
    model = ClassifierModel(backbone, len(meta["label_names"])).to(device)

    loaders = {}
    for name, shuffle in (("train", True), ("val", False), ("test", False)):
        ids, mask, labels = load_split(args.data, name)
        loaders[name] = build_loader(ids, mask, labels, config.batch_size, shuffle=shuffle, seed=args.seed)

    result = train_classifier(model, loaders["train"], loaders["val"], loaders["test"], config, device)
    result.update(
        {
            "variant": "lora",
            "seed": args.seed,
            "checkpoint": str(checkpoint),
            "lora": {
                "rank": config.lora_rank,
                "alpha": config.lora_alpha,
                "targets": list(args.targets),
                "replaced_layers": replaced,
            },
            "max_len": meta["max_len"],
            "trainable_ratio": result["trainable_params"] / result["total_params"],
        }
    )

    out_path = args.out or Path("experiments/run") / f"cls_lora_s{args.seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    test = result["test"]
    print(
        f"lora seed={args.seed}: test acc {test['accuracy']:.4f}, macro-F1 {test['macro_f1']:.4f}, "
        f"替换 {replaced} 层, 可训练比例 {result['trainable_ratio']:.4%}"
    )
    print(f"结果已写入 {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
