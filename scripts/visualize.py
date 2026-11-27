"""命令行入口: 生成报告用图.

四类图: 注意力热图、RoPE 相对位置、预训练损失、分类混淆矩阵. 所有输入只读;
输出默认写入 docs/figures/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from nanolm.eval.attention_viz import (
    capture_attention,
    plot_attention,
    plot_confusion,
    plot_loss,
    plot_rope,
    rope_similarity_matrix,
)
from nanolm.eval.loader import load_model, resolve_checkpoint
from nanolm.eval.sample import decode, encode
from nanolm.models.gpt import ModelConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成报告用图")
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--prompt", default="人工智能的发展")
    parser.add_argument("--max-seq-len", type=int, default=32)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--log", type=Path, default=Path("out/log.jsonl"))
    parser.add_argument("--confusion-json", type=Path, default=Path("experiments/run/cls_thuc_full_s0.json"))
    parser.add_argument("--cls-meta", type=Path, default=Path("data/cls_thucnews/meta.json"))
    parser.add_argument(
        "--figures",
        nargs="+",
        choices=("attention", "rope", "loss", "confusion"),
        default=["attention", "rope", "loss", "confusion"],
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    produced: list[Path] = []
    config = ModelConfig.from_yaml(args.model_config)

    if "attention" in args.figures:
        checkpoint = resolve_checkpoint(args.ckpt, Path("out"))
        model, meta = load_model(checkpoint, config, device)
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        token_ids = encode(tokenizer, args.prompt)[: args.max_seq_len]
        weights = capture_attention(model, token_ids, layer=args.layer)
        tokens = [decode(tokenizer, [token]).strip() or "·" for token in token_ids]
        path = args.out_dir / "attention.png"
        plot_attention(weights, tokens, path, f"attention layer {args.layer} (step {meta['global_step']})")
        produced.append(path)

    if "rope" in args.figures:
        head_dim = config.d_model // config.n_heads
        matrix = rope_similarity_matrix(head_dim, max_len=args.max_seq_len, seed=0)
        path = args.out_dir / "rope.png"
        plot_rope(matrix, path)
        produced.append(path)

    if "loss" in args.figures:
        if not args.log.exists():
            raise SystemExit(f"找不到 {args.log}")
        path = args.out_dir / "loss.png"
        plot_loss(args.log, path)
        produced.append(path)

    if "confusion" in args.figures:
        result = json.loads(args.confusion_json.read_text(encoding="utf-8"))
        meta = json.loads(args.cls_meta.read_text(encoding="utf-8"))
        labels = [meta["label_names"][str(index)] for index in sorted(map(int, meta["label_names"]))]
        matrix = np.asarray(result["test"]["confusion_matrix"])
        path = args.out_dir / "confusion.png"
        plot_confusion(matrix, labels, path)
        produced.append(path)

    for path in produced:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
