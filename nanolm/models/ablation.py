"""架构消融: 在同一预算下替换单个组件.

变体:
    baseline     Pre-LN + RMSNorm + RoPE + QK-Norm + SwiGLU (当前结构)
    post_ln      归一化移到残差之后
    layernorm    RMSNorm 换成 LayerNorm(带偏置)
    no_rope      去掉 RoPE, 无位置编码
    no_qk_norm   去掉 QK-Norm
    gelu         前馈换成两层 GELU, 中间维 2048(参数量与 SwiGLU 接近)

只用于对照, 不进入主实现; 每个变体共享同一份数据顺序与优化器配置.
"""

from __future__ import annotations

from dataclasses import replace

import torch.nn as nn
import torch.nn.functional as F

from nanolm.models.block import DecoderBlock
from nanolm.models.gpt import GPT, ModelConfig


class NoRoPE(nn.Module):
    """接口与 RoPE 相同, 原样返回输入."""

    def forward(self, x, offset: int = 0):
        return x


class GELUFFN(nn.Module):
    """两层 GELU 前馈; 中间维 2048 使参数量与 SwiGLU(1408) 接近."""

    def __init__(self, d_model: int, ffn_hidden: int = 2048) -> None:
        super().__init__()
        self.up_proj = nn.Linear(d_model, ffn_hidden, bias=False)
        self.down_proj = nn.Linear(ffn_hidden, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x)))


class PostLNBlock(nn.Module):
    """Post-LN 块: 先残差, 再归一化."""

    def __init__(self, source: DecoderBlock) -> None:
        super().__init__()
        self.norm1 = source.norm1
        self.attn = source.attn
        self.norm2 = source.norm2
        self.ffn = source.ffn

    def forward(self, x):
        x = self.norm1(x + self.attn(x))
        x = self.norm2(x + self.ffn(x))
        return x


def build_variant(name: str, config: ModelConfig) -> GPT:
    """按名称构造变体模型."""
    if name == "untied":
        config = replace(config, tie_embeddings=False)
    model = GPT(config)

    if name in ("baseline", "untied"):
        return model
    if name == "post_ln":
        model.blocks = nn.ModuleList([PostLNBlock(block) for block in model.blocks])
        return model
    if name == "layernorm":
        for block in model.blocks:
            block.norm1 = nn.LayerNorm(config.d_model, eps=config.rms_norm_eps)
            block.norm2 = nn.LayerNorm(config.d_model, eps=config.rms_norm_eps)
        return model
    if name == "no_rope":
        for block in model.blocks:
            block.attn.rope = NoRoPE()
        return model
    if name == "no_qk_norm":
        for block in model.blocks:
            block.attn.q_norm = nn.Identity()
            block.attn.k_norm = nn.Identity()
        return model
    if name == "gelu":
        for block in model.blocks:
            block.ffn = GELUFFN(config.d_model)
        return model

    raise ValueError(f"未知变体 {name}")


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
