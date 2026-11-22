"""分类数据: 流式读取、分层采样、tokenize 与切分.

数据来源 (计划书 6.1 节): THUCNews 新闻主题分类, 10 类. 这里使用
`SirlyDreamer/THUCNews` 的 parquet 分片, 字段为 title / text / label /
label_id.

为什么自己做切分:
    该数据集只提供 train 分片, 没有官方验证/测试集. 这里按类别做分层抽样,
    在每类内部用固定种子的随机数切分为 train/val/test, 使三类分布一致且
    可复现.

文本拼接:
    标题与正文用换行拼接. 分类任务取前 max_len 个 token, 因此标题总会被
    保留; 正文超出部分截断 (计划书 6.1 节的截断策略).
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

# 每类在每个集合中的样本数 (计划书 6.1 节的规模权衡: 用较小样本换多次对照)
SPLIT_SIZES = {"train": 500, "val": 150, "test": 150}

# 分词器的 padding id. tinybrain 的 id 3 为 <pad>.
PAD_ID = 3


def iter_rows(paths: Iterable[Path], batch_size: int = 2048) -> Iterator[tuple[str, int, str]]:
    """逐行产出 (拼接后的文本, label_id, label 名称)."""
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=["title", "text", "label_id", "label"]):
            titles = batch.column("title").to_pylist()
            texts = batch.column("text").to_pylist()
            label_ids = batch.column("label_id").to_pylist()
            label_names = batch.column("label").to_pylist()
            for title, text, label_id, label_name in zip(titles, texts, label_ids, label_names, strict=True):
                if not text:
                    continue
                document = f"{title}\n{text}" if title else text
                yield document, int(label_id), str(label_name)


def reservoir_by_class(
    rows: Iterable[tuple[str, int, str]],
    cap_per_class: int,
    seed: int,
) -> tuple[dict[int, list[str]], dict[int, str], Counter]:
    """对每个类别做蓄水池抽样, 返回样本、类别名与总计数.

    蓄水池抽样使结果只依赖元素顺序与种子, 不需要先把 74 万行读进内存.
    """
    rng = random.Random(seed)
    seen: Counter = Counter()
    reservoir: dict[int, list[str]] = defaultdict(list)
    names: dict[int, str] = {}

    for text, label_id, label_name in rows:
        seen[label_id] += 1
        names.setdefault(label_id, label_name)
        bucket = reservoir[label_id]
        if len(bucket) < cap_per_class:
            bucket.append(text)
        else:
            index = rng.randrange(seen[label_id])
            if index < cap_per_class:
                bucket[index] = text

    return dict(reservoir), names, seen


def split_by_class(
    reservoir: dict[int, list[str]],
    sizes: dict[str, int],
    seed: int,
) -> dict[str, list[tuple[str, int]]]:
    """在每类内部随机切分, 使各集合的类别分布一致."""
    rng = random.Random(seed)
    needed = sum(sizes.values())
    splits: dict[str, list[tuple[str, int]]] = {name: [] for name in sizes}

    for label_id in sorted(reservoir):
        items = list(reservoir[label_id])
        rng.shuffle(items)
        if len(items) < needed:
            raise SystemExit(f"类别 {label_id} 只有 {len(items)} 篇, 不足 {needed} 篇")
        cursor = 0
        for name, count in sizes.items():
            splits[name].extend((text, label_id) for text in items[cursor : cursor + count])
            cursor += count

    # 打乱训练集, 避免同类样本连续出现
    rng.shuffle(splits["train"])
    return splits


def tokenize_split(
    tokenizer: Any,
    samples: list[tuple[str, int]],
    max_len: int,
    pad_id: int = PAD_ID,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """编码并按 max_len 截断/补齐, 返回 ids, attention_mask 与 labels."""
    encodings = tokenizer.encode_batch([text for text, _ in samples], add_special_tokens=False)
    ids = np.full((len(samples), max_len), pad_id, dtype=np.int64)
    mask = np.zeros((len(samples), max_len), dtype=np.int64)
    labels = np.asarray([label for _, label in samples], dtype=np.int64)

    for row, encoding in enumerate(encodings):
        sequence = encoding.ids[:max_len]
        ids[row, : len(sequence)] = sequence
        mask[row, : len(sequence)] = 1

    return ids, mask, labels


def save_tensors(
    out_dir: Path,
    splits: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    meta: dict[str, Any],
) -> None:
    """保存为按集合分键的 npz, 并写出 meta.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for name, (ids, mask, labels) in splits.items():
        arrays[f"{name}_ids"] = ids
        arrays[f"{name}_mask"] = mask
        arrays[f"{name}_labels"] = labels
    np.savez_compressed(out_dir / "cls.npz", **arrays)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_split(data_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """读取某个集合的 (ids, mask, labels)."""
    with np.load(data_dir / "cls.npz") as arrays:
        return arrays[f"{name}_ids"], arrays[f"{name}_mask"], arrays[f"{name}_labels"]
