"""命令行入口: 构建 THUCNews 分类数据集.

输入为 Hugging Face 上的 parquet 分片 (title / text / label_id / label),
输出为 `data/cls/cls.npz` 与 `meta.json`. 流程见 `nanolm/data/cls.py`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from nanolm.data.cls import (
    PAD_ID,
    SPLIT_SIZES,
    iter_rows,
    reservoir_by_class,
    save_tensors,
    split_by_class,
    tokenize_split,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="构建 THUCNews 分类数据")
    parser.add_argument("--source", choices=("thucnews", "chnsenticorp"), default="thucnews")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/cls/raw"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--out", type=Path, default=Path("data/cls"))
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--train", type=int, default=SPLIT_SIZES["train"])
    parser.add_argument("--val", type=int, default=SPLIT_SIZES["val"])
    parser.add_argument("--test", type=int, default=SPLIT_SIZES["test"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.source == "chnsenticorp":
        return prepare_sentiment(args)

    shards = sorted(args.raw_dir.glob("*.parquet"))
    if not shards:
        raise SystemExit(f"{args.raw_dir} 下没有 parquet, 先按 README 4.7 节下载")
    print(f"分片 {len(shards)} 个, 共 {sum(path.stat().st_size for path in shards) / 1e9:.2f} GB")

    sizes = {"train": args.train, "val": args.val, "test": args.test}
    cap = sum(sizes.values())

    # 第一遍: 逐类蓄水池抽样
    reservoir, names, seen = reservoir_by_class(iter_rows(shards), cap_per_class=cap, seed=args.seed)
    print(f"类别 {len(reservoir)} 个, 抽样上限 {cap}/类")

    # 第二遍: 分层切分并在内存中 tokenize.
    # 原始 label_id 未必连续, 统一重映射为 0..K-1, 使分类头的输出维度与之对应.
    label_ids = sorted(names)
    mapping = {old: new for new, old in enumerate(label_ids)}
    splits = split_by_class(reservoir, sizes, seed=args.seed)
    splits = {name: [(text, mapping[label]) for text, label in items] for name, items in splits.items()}
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    tensors = {}
    for name, samples in splits.items():
        ids, mask, labels = tokenize_split(tokenizer, samples, args.max_len)
        tensors[name] = (ids, mask, labels)
        print(f"{name:<5} 样本 {len(labels):5d}, 平均非 padding 长度 {mask.sum(axis=1).mean():.1f}")

    meta = {
        "task": "thucnews",
        "source": "SirlyDreamer/THUCNews",
        "seed": args.seed,
        "max_len": args.max_len,
        "pad_id": PAD_ID,
        "sizes": sizes,
        "label_names": {str(mapping[label_id]): name for label_id, name in sorted(names.items())},
        "total_rows": sum(seen.values()),
        "rows_per_class": {str(mapping[label_id]): count for label_id, count in sorted(seen.items())},
    }
    save_tensors(args.out, tensors, meta)
    print(f"已写入 {args.out}/cls.npz 与 meta.json")
    print(json.dumps(meta["label_names"], ensure_ascii=False))
    return 0


def prepare_sentiment(args: argparse.Namespace) -> int:
    """ChnSentiCorp: 官方划分, 每类截取固定数量以控制微调时长."""
    max_len = args.max_len
    label_names = {"0": "负向", "1": "正向"}
    caps = {"train": args.train, "val": args.val, "test": args.test}
    files = {"train": "train.parquet", "val": "validation.parquet", "test": "test.parquet"}
    rng = random.Random(args.seed)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()

    tensors = {}
    for name, filename in files.items():
        table = pq.read_table(args.raw_dir / filename, columns=["text", "label"])
        texts = table.column("text").to_pylist()
        labels = [int(label) for label in table.column("label").to_pylist()]

        by_class: dict[int, list[str]] = {0: [], 1: []}
        for text, label in zip(texts, labels, strict=True):
            if text:
                by_class[label].append(text)

        samples: list[tuple[str, int]] = []
        for label, items in by_class.items():
            rng.shuffle(items)
            samples.extend((text, label) for text in items[: caps[name]])
        rng.shuffle(samples)

        ids, mask, split_labels = tokenize_split(tokenizer, samples, max_len)
        tensors[name] = (ids, mask, split_labels)
        print(f"{name:<5} 样本 {len(split_labels):5d}, 平均长度 {mask.sum(axis=1).mean():.1f}")

    meta = {
        "task": "chnsenticorp",
        "source": "lansinuote/ChnSentiCorp",
        "seed": args.seed,
        "max_len": max_len,
        "pad_id": PAD_ID,
        "sizes": {name: len(values[2]) for name, values in tensors.items()},
        "label_names": label_names,
    }
    save_tensors(args.out, tensors, meta)
    print(f"已写入 {args.out}/cls.npz 与 meta.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
