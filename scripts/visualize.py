"""命令行入口: 生成报告用图.

图类: 注意力热图与逐层对照、RoPE 相对位置、预训练损失、分类混淆矩阵与逐类
F1、推理吞吐随上下文的变化、架构消融. 所有输入只读; 输出默认写入
docs/figures/.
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
    per_class_f1,
    plot_ablation,
    plot_attention,
    plot_attention_layers,
    plot_class_f1,
    plot_confusion,
    plot_loss,
    plot_rope,
    plot_throughput,
    rope_similarity_matrix,
)
from nanolm.eval.loader import load_model, resolve_checkpoint
from nanolm.eval.sample import decode, encode
from nanolm.models.gpt import ModelConfig

FIGURES = (
    "attention",
    "layers",
    "rope",
    "loss",
    "confusion",
    "per_class",
    "throughput",
    "ablation",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成报告用图")
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--out-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument(
        "--prompt",
        default="人工智能的发展经历了符号主义、连接主义与深度学习的多次起伏, 每一次进步都伴随着算力与数据的增长。",
    )
    parser.add_argument("--max-seq-len", type=int, default=32)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--log", type=Path, default=Path("out/log.jsonl"))
    parser.add_argument(
        "--confusion-json",
        type=Path,
        default=Path("experiments/logs/m6/raw/cls_thuc_full_s0.json"),
    )
    parser.add_argument("--cls-meta", type=Path, default=Path("data/cls_thucnews/meta.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("experiments/logs/m6/raw"))
    parser.add_argument(
        "--throughput-json",
        type=Path,
        default=Path("experiments/logs/m7/throughput-vs-context.json"),
    )
    parser.add_argument("--ablation-dir", type=Path, default=Path("experiments/logs/m8"))
    parser.add_argument("--figures", nargs="+", choices=FIGURES, default=list(FIGURES))
    return parser.parse_args(argv)


def load_labels(path: Path) -> list[str]:
    meta = json.loads(path.read_text(encoding="utf-8"))
    return [meta["label_names"][str(index)] for index in sorted(map(int, meta["label_names"]))]


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    produced: list[Path] = []
    config = ModelConfig.from_yaml(args.model_config)

    needs_model = {"attention", "layers"} & set(args.figures)
    model, tokenizer, token_ids, meta = None, None, [], {}
    if needs_model:
        checkpoint = resolve_checkpoint(args.ckpt, Path("out"))
        model, meta = load_model(checkpoint, config, device)
        tokenizer = Tokenizer.from_file(str(args.tokenizer))
        token_ids = encode(tokenizer, args.prompt)[: args.max_seq_len]

    if "attention" in args.figures:
        weights = capture_attention(model, token_ids, layer=args.layer)
        tokens = [decode(tokenizer, [token]).strip() or "·" for token in token_ids]
        path = args.out_dir / "attention.png"
        plot_attention(weights, tokens, path, f"attention layer {args.layer} (step {meta['global_step']})")
        produced.append(path)

    if "layers" in args.figures:
        per_layer = [capture_attention(model, token_ids, layer=index) for index in range(len(model.blocks))]
        path = args.out_dir / "attention_layers.png"
        plot_attention_layers(per_layer, path, f"head-mean attention (step {meta['global_step']})")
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

    labels = load_labels(args.cls_meta)

    if "confusion" in args.figures:
        result = json.loads(args.confusion_json.read_text(encoding="utf-8"))
        matrix = np.asarray(result["test"]["confusion_matrix"])
        path = args.out_dir / "confusion.png"
        plot_confusion(matrix, labels, path)
        produced.append(path)

    if "per_class" in args.figures:
        per_variant = {}
        for variant in ("full", "random"):
            matrices = [
                np.asarray(json.loads(path.read_text(encoding="utf-8"))["test"]["confusion_matrix"])
                for path in sorted(args.raw_dir.glob(f"cls_thuc_{variant}_s*.json"))
            ]
            if not matrices:
                raise SystemExit(f"找不到 {args.raw_dir}/cls_thuc_{variant}_s*.json")
            per_variant[variant] = np.mean([per_class_f1(matrix) for matrix in matrices], axis=0)
        path = args.out_dir / "per_class_f1.png"
        plot_class_f1(per_variant, labels, path)
        produced.append(path)

    if "throughput" in args.figures:
        payload = json.loads(args.throughput_json.read_text(encoding="utf-8"))
        path = args.out_dir / "throughput.png"
        plot_throughput(payload, path)
        produced.append(path)

    if "ablation" in args.figures:
        seed1 = json.loads((args.ablation_dir / "ablation-seed1.json").read_text(encoding="utf-8"))
        results = seed1["results"]
        baseline = next(item["val_loss"] for item in results if item["variant"] == "baseline")
        seed2_path = args.ablation_dir / "ablation-seed2.json"
        seed2 = None
        if seed2_path.exists():
            seed2_payload = json.loads(seed2_path.read_text(encoding="utf-8"))
            seed2 = {item["variant"]: item["val_loss"] for item in seed2_payload["results"]}
        path = args.out_dir / "ablation.png"
        plot_ablation(results, baseline, path, seed2=seed2)
        produced.append(path)

    for path in produced:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
