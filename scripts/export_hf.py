"""导出 Hugging Face 模型仓库.

只导出推理需要的权重、配置、分词器与模型卡, 不包含优化器状态. 权重保持
检查点中的 fp32, 以保证与训练评估逐位一致; 需要半精度时由加载方自行转换.

用法:
    uv run python -m scripts.export_hf --out-dir dist/hf-nanolm-55m
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from safetensors.torch import save_file

from nanolm.eval.loader import resolve_checkpoint
from nanolm.models.gpt import ModelConfig

ROOT = Path(__file__).resolve().parent.parent


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出 Hugging Face 模型仓库")
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("out"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--card", type=Path, default=Path("docs/hf_model_card.md"))
    parser.add_argument("--out-dir", type=Path, default=Path("dist/hf-nanolm-55m"))
    args = parser.parse_args(argv)

    checkpoint = resolve_checkpoint(args.ckpt, args.checkpoint_dir)
    config = ModelConfig.from_yaml(args.model_config)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    recorded = payload["meta"]["model_config"]
    if recorded != asdict(config):
        raise SystemExit(f"检查点配置 {recorded} 与 {args.model_config} 不一致")

    state = {name: tensor.contiguous() for name, tensor in payload["model"].items()}
    # 绑定嵌入在 state_dict 中出现两次且共享存储; safetensors 拒绝共享张量.
    # 只保留 token_embedding.weight, 加载时由 strict=False 忽略缺失的 lm_head.
    if config.tie_embeddings and "lm_head.weight" in state:
        if not torch.equal(state["lm_head.weight"], state["token_embedding.weight"]):
            raise SystemExit("绑定嵌入的两份权重不相等, 检查点异常")
        state.pop("lm_head.weight")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    save_file(
        state,
        args.out_dir / "model.safetensors",
        metadata={
            "format": "pt",
            "global_step": str(payload["global_step"]),
            "tied_embeddings": str(config.tie_embeddings).lower(),
        },
    )
    shutil.copyfile(args.model_config, args.out_dir / "config.yaml")
    shutil.copyfile(args.tokenizer, args.out_dir / "tokenizer.json")
    shutil.copyfile(args.card, args.out_dir / "README.md")

    license_path = ROOT / "LICENSE"
    if license_path.exists():
        shutil.copyfile(license_path, args.out_dir / "LICENSE")

    total = sum(tensor.numel() for tensor in state.values())
    print(f"检查点 {checkpoint} (step {payload['global_step']})")
    print(f"权重张量 {len(state)} 个, 元素 {total:,}, 文件 {args.out_dir / 'model.safetensors'}")
    print(f"输出目录 {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
