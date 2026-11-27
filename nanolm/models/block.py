"""Pre-LN 解码器块.

公式 (设计说明 3.2 节):

    x' = x + Attn( RMSNorm(x) )
    y  = x' + FFN( RMSNorm(x') )

为什么用 Pre-LN:
    设块内子层映射为 $f$, Post-LN 的块映射是

        y = LN( x + f(x) ),

    其雅可比为 $J_{LN} (I + J_f)$, 残差恒等项也被 $J_{LN}$ 缩放. Pre-LN 的
    块映射是

        y = x + f( LN(x) ),

    其雅可比为 $I + J_f \\cdot J_{LN}$, 恒等项原样保留, 梯度可以从输出直接
    回传至嵌入层. 因此残差路径上不存在归一化操作, 这是本块结构的核心性质,
    tests/test_block.py 用"子层输出置零后块等于恒等映射"来验证它.
"""

from __future__ import annotations

import torch
from torch import nn

from nanolm.models.attention import CausalSelfAttention
from nanolm.models.ffn import SwiGLU
from nanolm.models.norm import RMSNorm


class DecoderBlock(nn.Module):
    """一个 Pre-LN 解码器块: 注意力子层 + 前馈子层, 各自带残差."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ffn_hidden: int,
        context_length: int,
        rope_base: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model, rms_norm_eps)
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            context_length=context_length,
            rope_base=rope_base,
            rms_norm_eps=rms_norm_eps,
            dropout=dropout,
        )
        self.norm2 = RMSNorm(d_model, rms_norm_eps)
        self.ffn = SwiGLU(d_model, ffn_hidden)

    def forward(
        self,
        x: torch.Tensor,
        *,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """输入输出均为 (B, T, d_model); use_cache 时同时返回注意力的 K/V."""
        # 子层 1: 先归一化再进入注意力, 结果加回残差
        if use_cache:
            attn_out, present = self.attn(self.norm1(x), past=past, use_cache=True)
            x = x + attn_out
        else:
            x = x + self.attn(self.norm1(x))
        # 子层 2: 同样先归一化再进入前馈
        x = x + self.ffn(self.norm2(x))
        return (x, present) if use_cache else x
