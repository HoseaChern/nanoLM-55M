"""SwiGLU 前馈网络.

公式 (设计说明 3.7 节):

    FFN(x) = W_down ( SiLU(W_gate x) * (W_up x) )
    SiLU(z) = z * sigmoid(z)

三个矩阵:
    gate_proj: (d_ff, d_model)   升维, 经过 SiLU 成为门
    up_proj:   (d_ff, d_model)   升维, 提供被门控的信号
    down_proj: (d_model, d_ff)   降维回模型宽度

为什么 d_ff = 1408:
    SwiGLU 有 3 个矩阵, 参数量为 $3 d d_{ff}$; 标准两层 ReLU 前馈参数量为
    $2 d d_{ff}^{(0)}$. 令两者在 $d_{ff}^{(0)} = 4d$ 时相等, 得

        d_{ff} = (8/3) d = 1365.33...,  d = 512,

    向上取 64 的整数倍为 1408. 这样 SwiGLU 与"同参数预算的 ReLU FFN"可比,
    门控带来的收益不是靠增加参数换来的.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class SwiGLU(nn.Module):
    """门控前馈网络, 参数量为 3 * d_model * ffn_hidden."""

    def __init__(self, d_model: int, ffn_hidden: int) -> None:
        super().__init__()
        self.d_model = d_model
        self.ffn_hidden = ffn_hidden
        self.gate_proj = nn.Linear(d_model, ffn_hidden, bias=False)
        self.up_proj = nn.Linear(d_model, ffn_hidden, bias=False)
        self.down_proj = nn.Linear(ffn_hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入输出均为 (..., d_model)."""
        # 两个升维分支逐元素相乘: 门控是逐元素的, 不存在广播
        gated = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(gated)
