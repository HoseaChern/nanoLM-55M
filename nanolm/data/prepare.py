"""数据管线: 从 tinybrain nano parquet 生成训练块.

流程 (设计说明 4.2 与 4.3 节):
    1. 逐批读取 parquet 的 `text` 列;
    2. 按每篇文档文本的 SHA-256 做文档级划分, 1% 进验证集;
    3. 每篇追加 eos, 按 Batch 写入 uint16 一维流;
    4. 把两条流按 block_size 定长切块, 只在流末尾丢弃残段;
    5. 以 seed + epoch 生成块序置换并存盘.

为什么是 packing 而不是按文档截断 (设计说明 4.3 节):
    nano 档共 54 万篇、0.99 B token, 平均每篇约 1833 token. 若只在文档起点
    取块并在 512 处截断, 可用 token 的上界是

        N_usable <= 5.4e5 * 512 = 2.76e8,

    相对 0.99 B 损失约 72%, 达不到 1 B 的训练目标. packing 只在文档之间插入
    EOS, 不丢弃文档中段, 因此训练块可以覆盖全部 token.

记账恒等式 (复现步骤 §2):
    设 total 为全部 token 数(含每篇一个 EOS), blocks 为切出的块数,
    tail 为流末尾不足一块的 token 数, 则

        train_blocks * B + val_blocks * B + tail_train + tail_val = total,
        eos 计数 = 文档数.

    脚本在写出后逐条断言, 任何一条不成立即中止.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tqdm import tqdm

# 与设计说明 4.2 与 4.3 节一致: 文档的哈希落在 [0, VAL_PERCENT) 时进入验证集.
VAL_PERCENT = 1


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """分块计算文件 SHA-256, 避免把 2 GB 文件整体读入内存."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_bucket(text: str) -> int:
    """把文档文本映射到 [0, 100) 的整数桶.

    取 SHA-256 的前 8 个十六进制位(32 bit)再对 100 取模. 用哈希而非行号划分
    有两个作用:
        1. 结果与 parquet 的行顺序无关, 换文件顺序也不改变划分;
        2. 仅凭文本即可复现划分, 不需要保存额外的文档清单.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % 100


def iter_text_batches(parquet_path: Path, batch_size: int, limit: int) -> Iterator[list[str]]:
    """按批次读取 `text` 列.

    `limit` 用于冒烟测试: 只读取前 limit 篇, 0 表示不限制. 正式运行时读取全部.
    """
    parquet = pq.ParquetFile(parquet_path)
    seen = 0
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["text"]):
        # 清洗阶段已去除空文档; 这里仍过滤一次 None 与空串, 使编码器不会收到
        # 非法输入. 被过滤的文档不写 EOS, 因此不影响 11.3 节的记账恒等式.
        texts = [text for text in batch.column("text").to_pylist() if text]
        if limit:
            remaining = limit - seen
            if remaining <= 0:
                return
            texts = texts[:remaining]
        seen += len(texts)
        yield texts


def resolve_eos_id(tokenizer_path: Path) -> int:
    """从 tokenizer.json 中解析 eos 的 id.

    tinybrain 的分词器是 SentencePiece 风格, id 0-3 依次为
    `<unk>`, `<s>`, `</s>`, `<pad>`, 因此 eos 为 `</s>`. 这里不硬编码 2,
    而是按名称查找, 找不到时抛错, 避免换分词器后静默写错边界符.
    """
    with tokenizer_path.open(encoding="utf-8") as handle:
        spec = json.load(handle)
    vocab: dict[str, int] = spec["model"]["vocab"]
    for name in ("</s>", "<|endoftext|>", "<eos>"):
        if name in vocab:
            return vocab[name]
    raise SystemExit(f"在 {tokenizer_path} 中找不到 eos token")


def write_stream(
    path: Path,
    batches: Iterator[list[str]],
    tokenizer: Tokenizer,
    eos_id: int,
    vocab_size: int,
    val_percent: int,
) -> dict[str, Any]:
    """编码文档, 按划分写入 train/val 两条 uint16 流.

    返回计数, 供后面的恒等式检查使用. 计数口径:
        stream_tokens  写入文件的 token 数(含 EOS, 含末尾残段)
        docs           文档数
        counts         词频, 用于计算 unigram 熵
    """
    train_path = path / "train.bin"
    val_path = path / "val.bin"
    train_stream = 0
    val_stream = 0
    docs_train = 0
    docs_val = 0
    counts = np.zeros(vocab_size, dtype=np.int64)

    # 先写临时文件, 全部成功后再原子替换, 避免中断留下半截数据.
    with (
        (path / "train.bin.tmp").open("wb") as train_handle,
        (path / "val.bin.tmp").open("wb") as val_handle,
        tqdm(desc="encode", unit=" doc") as progress,
    ):
        for texts in batches:
            train_texts, val_texts = [], []
            for text in texts:
                if text_bucket(text) < val_percent:
                    val_texts.append(text)
                else:
                    train_texts.append(text)

            for split_texts, handle, is_train in (
                (train_texts, train_handle, True),
                (val_texts, val_handle, False),
            ):
                if not split_texts:
                    continue
                # encode_batch 在 Rust 侧并行编码, 比逐篇 encode 快一个量级.
                encodings = tokenizer.encode_batch(split_texts, add_special_tokens=False)
                pieces = [np.asarray(encoding.ids + [eos_id], dtype=np.uint16) for encoding in encodings]
                flat = np.concatenate(pieces)
                handle.write(flat.tobytes())
                counts += np.bincount(flat.astype(np.int64), minlength=vocab_size)
                if is_train:
                    train_stream += int(flat.size)
                    docs_train += len(split_texts)
                else:
                    val_stream += int(flat.size)
                    docs_val += len(split_texts)

            progress.update(len(texts))
            progress.set_postfix_str(f"tokens={train_stream + val_stream:,}")

    os.replace(path / "train.bin.tmp", train_path)
    os.replace(path / "val.bin.tmp", val_path)

    return {
        "train_stream_tokens": train_stream,
        "val_stream_tokens": val_stream,
        "docs_train": docs_train,
        "docs_val": docs_val,
        "counts": counts,
    }


def chunk_stream(path: Path, block_size: int) -> tuple[int, int]:
    """把一维 token 流按 block_size 切块, 返回 (块数, 末尾残段 token 数).

    一维流按顺序切块, 因此不需要逐篇处理: 文档边界已经由 EOS 标记.
    残段被截断丢弃, 丢弃量严格小于一个块.
    """
    total_bytes = path.stat().st_size
    if total_bytes % 2 != 0:
        raise SystemExit(f"{path} 的字节数不是 uint16 的整数倍")
    n_tokens = total_bytes // 2
    n_blocks = n_tokens // block_size
    tail = n_tokens - n_blocks * block_size
    if tail:
        os.truncate(path, n_blocks * block_size * 2)
    return n_blocks, tail


def make_permutation(n_blocks: int, seed: int, epoch: int) -> np.ndarray:
    """生成块序置换.

    第 k 步读取的块编号为 pi[k]. 把置换写盘而不是每步抽样, 有两个作用:
        1. 数据位置由 blocks_seen 唯一确定, 恢复时不需要额外的 RNG 状态;
        2. 每个 epoch 使用不同种子, 使多轮训练的抽样顺序不同.
    """
    rng = np.random.default_rng(seed + epoch)
    permutation = rng.permutation(n_blocks).astype(np.int32)
    return permutation


def unigram_entropy_bits(counts: np.ndarray) -> float:
    """计算语料的 unigram 熵, 单位 bit/token.

        H1 = -sum_v p_v * log2(p_v),  p_v = count_v / sum(counts).

    这是"不看上下文"的最优预测. 模型损失必须明显低于它, 才能说明学到了
    上下文依赖; 设计说明 10 节以该值作为验收参照.
    """
    total = int(counts.sum())
    if total == 0:
        return 0.0
    probabilities = counts[counts > 0] / total
    return float(-(probabilities * np.log2(probabilities)).sum())


def check_identities(stats: dict[str, Any]) -> None:
    """逐条检查记账恒等式, 失败即中止.

    恒等式 1: 两条流的块内 token 之和加上两段残段, 等于全部 token(含 EOS).
    恒等式 2: EOS 数等于文档数(每篇恰好追加一个).
    """
    blocked = stats["train_tokens_in_blocks"] + stats["val_tokens_in_blocks"]
    dropped = stats["tail_train"] + stats["tail_val"]
    stream = stats["train_stream_tokens"] + stats["val_stream_tokens"]

    if blocked + dropped != stream:
        raise SystemExit(f"恒等式 1 失败: {blocked} + {dropped} != {stream}")

    eos_total = int(stats["eos_count"])
    docs_total = stats["docs_train"] + stats["docs_val"]
    if eos_total != docs_total:
        raise SystemExit(f"恒等式 2 失败: eos {eos_total} != docs {docs_total}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="把 tinybrain nano parquet 切分为训练块")
    parser.add_argument("--parquet", type=Path, default=Path("data/pretrain_nano.parquet"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--out", type=Path, default=Path("data/tokens"))
    parser.add_argument("--val-percent", type=int, default=VAL_PERCENT)
    parser.add_argument("--block-size", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 篇, 用于冒烟测试")
    args = parser.parse_args(argv)

    for path in (args.parquet, args.tokenizer):
        if not path.exists():
            print(f"找不到 {path}. 先按 README 4.2 节下载数据与分词器.")
            return 1

    started = time.perf_counter()
    eos_id = resolve_eos_id(args.tokenizer)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    vocab_size = tokenizer.get_vocab_size()
    if vocab_size > 1 << 16:
        raise SystemExit(f"词表 {vocab_size} 超过 uint16 上限, 需改用 uint32")

    print(f"分词器: vocab={vocab_size}, eos_id={eos_id}")
    print(f"数据: {args.parquet} ({args.parquet.stat().st_size / 1024**3:.2f} GiB)")

    args.out.mkdir(parents=True, exist_ok=True)
    batches = iter_text_batches(args.parquet, args.batch_size, args.limit)
    result = write_stream(
        path=args.out,
        batches=batches,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        val_percent=args.val_percent,
    )

    # 切块与置换
    train_blocks, tail_train = chunk_stream(args.out / "train.bin", args.block_size)
    val_blocks, tail_val = chunk_stream(args.out / "val.bin", args.block_size)
    permutation = make_permutation(train_blocks, args.seed, args.epoch)
    np.save(args.out / "block_order.npy", permutation)

    counts = result.pop("counts")
    total_stream = result["train_stream_tokens"] + result["val_stream_tokens"]
    stats: dict[str, Any] = {
        "parquet": str(args.parquet),
        "parquet_sha256": sha256_file(args.parquet),
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": sha256_file(args.tokenizer),
        "vocab_size": vocab_size,
        "eos_id": eos_id,
        "block_size": args.block_size,
        "val_percent": args.val_percent,
        "seed": args.seed,
        "epoch": args.epoch,
        **result,
        "total_stream_tokens": total_stream,
        "train_blocks": train_blocks,
        "val_blocks": val_blocks,
        "train_tokens_in_blocks": train_blocks * args.block_size,
        "val_tokens_in_blocks": val_blocks * args.block_size,
        "tail_train": tail_train,
        "tail_val": tail_val,
        "eos_count": int(counts[eos_id]),
        "val_token_ratio": result["val_stream_tokens"] / total_stream if total_stream else 0.0,
        "h1_bits_per_token": unigram_entropy_bits(counts),
        "elapsed_s": time.perf_counter() - started,
    }
    check_identities(stats)

    (args.out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 数据文件与分词器的指纹写在 parquet 旁边, 供 M7 复现使用.
    manifest = {
        "parquet": args.parquet.name,
        "parquet_bytes": args.parquet.stat().st_size,
        "parquet_sha256": stats["parquet_sha256"],
        "tokenizer": str(args.tokenizer),
        "tokenizer_sha256": stats["tokenizer_sha256"],
    }
    (args.parquet.parent / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print("\n统计:")
    print(f"  文档     train {stats['docs_train']:,} / val {stats['docs_val']:,}")
    print(f"  token    train {stats['train_stream_tokens']:,} / val {stats['val_stream_tokens']:,}")
    print(f"  块数     train {train_blocks:,} / val {val_blocks:,}")
    print(f"  残段     train {tail_train:,} / val {tail_val:,}")
    print(f"  验证占比 {stats['val_token_ratio']:.4%}")
    print(f"  H1       {stats['h1_bits_per_token']:.3f} bit/token")
    print(f"  耗时     {stats['elapsed_s']:.1f} s")
    print("\n记账恒等式: 通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
