"""分类头与分类模型.

结构 (设计说明 8 节):

    hidden (B, T, d) -> 取最后一个有效 token -> RMSNorm -> Linear(d, C)

为什么取最后一个有效 token:
    预训练的目标是 next-token prediction, 最后一个位置的隐藏状态已经聚合了
    它之前的全部上下文; 分类时该位置对应"读完整篇文档后的表示". 用
    attention_mask 求和减一得到该位置, 避免把右侧补齐的 padding 当作有效位.
"""

from __future__ import annotations

import torch
from torch import nn

from nanolm.models.gpt import GPT
from nanolm.models.norm import RMSNorm


class ClassifierHead(nn.Module):
    """RMSNorm 后接线性分类层."""

    def __init__(self, d_model: int, num_classes: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = RMSNorm(d_model, eps)
        self.proj = nn.Linear(d_model, num_classes)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.proj.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(hidden))


class ClassifierModel(nn.Module):
    """预训练骨干 + 分类头. 骨干只提供末端隐藏状态, 不使用 lm_head."""

    def __init__(self, backbone: GPT, num_classes: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = ClassifierHead(backbone.config.d_model, num_classes, backbone.config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """输入 (B, T) 的 ids 与 mask, 输出 (B, C) 的 logits."""
        hidden = self.backbone.hidden_states(input_ids)
        last_index = attention_mask.sum(dim=-1) - 1
        rows = torch.arange(hidden.size(0), device=hidden.device)
        pooled = hidden[rows, last_index]
        return self.head(pooled)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]
