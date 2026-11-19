"""训练块读取: memmap + 块序置换 + blocks_seen 定位.

数据布局 (M1 产出):
    train.bin          (n_blocks, block_size) 的 uint16, 每行是一个定长块
    block_order.npy    epoch 0 的块序置换, 长度 n_blocks
    stats.json         块数、块长、种子、哈希

为什么用 blocks_seen 而不是 RNG 采样 (计划书 2.3 节步骤 5):
    第 k 步读哪一个块由 $\\pi[k]$ 决定, 而 $\\pi$ 只依赖种子与 epoch. 因此
    "已消费多少块" 这一个整数就能唯一确定下一步的数据位置, 检查点不必保存
    数据采样器的内部状态.

为什么每块只用前 block_size-1 个 token:
    语言模型需要 $x_t \\to x_{t+1}$ 的监督. 块内位移一位即可得到 1023 个
    预测; 跨块预测需要块在原始流中相邻, 而块序已被置换, 这一前提不成立.
    代价是每块损失 1 个 token 位置, 约 0.1%.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch


def _to_long_tensor(array: np.ndarray) -> torch.Tensor:
    """把 uint16 的 token 编号转成 torch 的 int64 张量.

    nn.Embedding 要求整型索引; uint16 在 PyTorch 中支持有限, 显式转换可以
    避免版本差异.
    """
    return torch.from_numpy(array.astype(np.int64))


class TokenBlocks:
    """按块序读取训练或验证数据."""

    def __init__(self, root: Path, split: str = "train", seed: int | None = None) -> None:
        root = Path(root)
        stats = json.loads((root / "stats.json").read_text(encoding="utf-8"))

        self.root = root
        self.split = split
        self.block_size = int(stats["block_size"])
        self.n_blocks = int(stats[f"{split}_blocks"])
        self.seed = int(seed if seed is not None else stats["seed"])

        # np.memmap 不把 1.9 GB 的训练流读进内存, 只按需映射页
        self.data = np.memmap(
            root / f"{split}.bin",
            dtype=np.uint16,
            mode="r",
            shape=(self.n_blocks, self.block_size),
        )

        # 训练集使用置换; 验证集按原顺序遍历, 保证每次评估看到相同的块
        if split == "train":
            self.order: np.ndarray | None = np.load(root / "block_order.npy")
        else:
            self.order = None

        self._epoch_cache: dict[int, np.ndarray] = {}

    @property
    def tokens_per_block(self) -> int:
        """一个块实际贡献的预测数: 块长减 1."""
        return self.block_size - 1

    def _order_for_epoch(self, epoch: int) -> np.ndarray:
        """返回某个 epoch 的块序.

        epoch 0 直接使用 M1 存盘的置换; 之后的 epoch 由 $seed + epoch$ 重新
        生成, 使多轮训练的顺序不同, 同时保持可复现.
        """
        if epoch in self._epoch_cache:
            return self._epoch_cache[epoch]

        if epoch == 0 and self.order is not None:
            order = self.order
        else:
            order = np.random.default_rng(self.seed + epoch).permutation(self.n_blocks)

        self._epoch_cache[epoch] = order
        return order

    def block_indices(self, blocks_seen: int, batch_size: int) -> list[int]:
        """根据已消费块数取下一批块号.

        $blocks_seen$ 可以超过一个 epoch 的长度, 此时按 $\\mathrm{divmod}$
        跨入下一个 epoch, 因此训练不必在 epoch 边界重置状态.
        """
        if batch_size > self.n_blocks:
            raise ValueError(f"batch_size={batch_size} 超过验证/训练块数 {self.n_blocks}")

        indices: list[int] = []
        for offset in range(batch_size):
            epoch, position = divmod(blocks_seen + offset, self.n_blocks)
            indices.append(int(self._order_for_epoch(epoch)[position]))
        return indices

    def sample_train(self, blocks_seen: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """取一个训练微批: x = block[:-1], y = block[1:]."""
        indices = self.block_indices(blocks_seen, batch_size)
        blocks = np.stack([self.data[index] for index in indices])
        return _to_long_tensor(blocks[:, :-1]), _to_long_tensor(blocks[:, 1:])

    def iter_val(self, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """按顺序生成验证微批. 验证集只有约 1 万块, 仍用生成器避免一次性
        把约 10 M 个 int64 索引装进内存."""
        for start in range(0, self.n_blocks, batch_size):
            block_ids = range(start, min(start + batch_size, self.n_blocks))
            blocks = np.stack([self.data[index] for index in block_ids])
            yield _to_long_tensor(blocks[:, :-1]), _to_long_tensor(blocks[:, 1:])
