"""数据管线的单元测试.

测试只覆盖可以独立验证的性质:
    1. 划分桶: 范围与确定性;
    2. 切块: 块数、残段与文件截断;
    3. 置换: 是双射且同种子可复现;
    4. 熵: 均匀分布时等于 log2(V);
    5. 记账恒等式: 能识别不一致, 且真实产物满足.

真实产物的检查在 `data/tokens/stats.json` 存在时执行, 否则跳过, 这样在没有
数据的机器上也能跑单元测试.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nanolm.data.prepare import (
    check_identities,
    chunk_stream,
    make_permutation,
    text_bucket,
    unigram_entropy_bits,
)

STATS_PATH = Path("data/tokens/stats.json")


def test_text_bucket_is_deterministic_and_in_range() -> None:
    """同一文本必须落在同一个桶; 任意文本的桶都在 [0, 100)."""
    text = "这是一段用于测试划分的文本."
    buckets = {text_bucket(text) for _ in range(5)}
    assert len(buckets) == 1
    assert 0 <= buckets.pop() < 100


def test_chunk_stream_truncates_tail(tmp_path: Path) -> None:
    """10 个 token、块长 4: 应得 2 块与 2 个残段, 文件截断到 8 个 token."""
    path = tmp_path / "stream.bin"
    path.write_bytes(np.arange(10, dtype=np.uint16).tobytes())

    blocks, tail = chunk_stream(path, block_size=4)

    assert (blocks, tail) == (2, 2)
    assert path.stat().st_size == 2 * 4 * 2


def test_chunk_stream_exact_multiple(tmp_path: Path) -> None:
    """恰好整除时残段为 0, 文件不被改写."""
    path = tmp_path / "stream.bin"
    path.write_bytes(np.arange(8, dtype=np.uint16).tobytes())

    blocks, tail = chunk_stream(path, block_size=4)

    assert (blocks, tail) == (2, 0)
    assert path.stat().st_size == 8 * 2


def test_permutation_is_bijection_and_reproducible() -> None:
    """置换必须是 0..n-1 的一个排列, 且同种子结果相同, 不同 epoch 不同."""
    first = make_permutation(1000, seed=7, epoch=0)
    second = make_permutation(1000, seed=7, epoch=0)
    other_epoch = make_permutation(1000, seed=7, epoch=1)

    assert np.array_equal(first, second)
    assert not np.array_equal(first, other_epoch)
    assert np.array_equal(np.sort(first), np.arange(1000))


def test_unigram_entropy_uniform() -> None:
    """均匀分布时 H1 = log2(V)."""
    counts = np.full(8, 125, dtype=np.int64)
    assert unigram_entropy_bits(counts) == pytest.approx(3.0)


def test_check_identities_accepts_consistent_stats() -> None:
    """构造一组自洽的计数, 恒等式应通过."""
    stats = {
        "train_tokens_in_blocks": 40,
        "val_tokens_in_blocks": 8,
        "tail_train": 3,
        "tail_val": 1,
        "train_stream_tokens": 43,
        "val_stream_tokens": 9,
        "eos_count": 5,
        "docs_train": 4,
        "docs_val": 1,
    }
    check_identities(stats)


def test_check_identities_rejects_broken_counts() -> None:
    """少一个残段时应被识别为不一致."""
    stats = {
        "train_tokens_in_blocks": 40,
        "val_tokens_in_blocks": 8,
        "tail_train": 2,
        "tail_val": 1,
        "train_stream_tokens": 43,
        "val_stream_tokens": 9,
        "eos_count": 5,
        "docs_train": 4,
        "docs_val": 1,
    }
    with pytest.raises(SystemExit):
        check_identities(stats)


@pytest.mark.skipif(not STATS_PATH.exists(), reason="尚未生成 data/tokens/stats.json")
def test_real_stats_satisfy_identities() -> None:
    """真实产物: 恒等式成立, 且可 memmap 读出与块数一致."""
    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    check_identities(stats)

    train = np.memmap(
        STATS_PATH.parent / "train.bin",
        dtype=np.uint16,
        mode="r",
        shape=(stats["train_blocks"], stats["block_size"]),
    )
    val = np.memmap(
        STATS_PATH.parent / "val.bin",
        dtype=np.uint16,
        mode="r",
        shape=(stats["val_blocks"], stats["block_size"]),
    )

    assert train.shape == (stats["train_blocks"], stats["block_size"])
    assert val.shape == (stats["val_blocks"], stats["block_size"])
    assert 0.005 <= stats["val_token_ratio"] <= 0.015
