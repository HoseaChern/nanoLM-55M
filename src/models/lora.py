"""LoRA: 低秩适配器.

定义 (计划书 6.2 节的附录对照):
    对冻结的线性层 $W$, 增加低秩增量

        W' = W + (alpha / r) * B A,

    其中 $A \\in R^{r \\times d_{in}}$, $B \\in R^{d_{out} \\times r}$. 前向为

        y = Wx + (alpha / r) * B (A x).

    $A$ 用小幅随机数初始化, $B$ 初始化为零, 因此训练开始时 $W' = W$, 不破坏
    预训练权重.

实现只替换指定的线性层; 其余骨干参数保持冻结, 分类头照常训练.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    """冻结的基础线性层 + 可训练的低秩分支."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank 必须为正")
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)

        self.rank = rank
        self.scale = alpha / rank
        # 与基础层同设备同 dtype, 避免在已搬到 GPU 的骨干上插入 CPU 参数
        self.lora_a = nn.Parameter(
            torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype)
        )
        # A 取小方差正态, B 取零: 初始增量为零
        nn.init.normal_(self.lora_a, mean=0.0, std=1.0 / math.sqrt(base.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x @ self.lora_a.T) @ self.lora_b.T
        return self.base(x) + update * self.scale


def apply_lora(model: nn.Module, targets: tuple[str, ...], rank: int, alpha: float) -> int:
    """把模型中名为 targets 的线性层替换为 LoRALinear, 返回替换个数."""
    replaced = 0
    for module in model.modules():
        for name in targets:
            child = getattr(module, name, None)
            if isinstance(child, nn.Linear):
                setattr(module, name, LoRALinear(child, rank, alpha))
                replaced += 1
    return replaced
