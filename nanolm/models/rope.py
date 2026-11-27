"""RoPE: 旋转位置编码.

公式 (设计说明 3.4 节):

    对第 i 对维度 (x_{2i}, x_{2i+1}), 在位置 m 处

        [x'_{2i}  ]   [ cos(m*theta_i)  -sin(m*theta_i) ] [x_{2i}  ]
        [x'_{2i+1}] = [ sin(m*theta_i)   cos(m*theta_i) ] [x_{2i+1}]

        theta_i = base^(-2i/d_head),  i = 0, 1, ..., d_head/2 - 1

为什么它能编码相对位置:
    旋转矩阵 $R_m$ 是正交矩阵, 且满足 $R_m^T R_n = R_{n-m}$. 于是

        <R_m q, R_n k> = q^T R_m^T R_n k = q^T R_{n-m} k,

    即注意力分数只依赖相对位置 $n-m$, 与绝对位置无关. 这一性质在
    tests/test_rope.py 中直接验证.

实现约定:
    1. 维度按相邻配对: (0,1), (2,3), ... 与上面的公式一致;
    2. cos/sin 表在 fp32 下预计算, 旋转也在 fp32 下完成, 再降回输入 dtype.
       bf16 只有 8 位尾数, 直接存表会让远距离位置的点积失真;
    3. 表以 persistent=False 注册, 不写入 state_dict, 避免检查点绑定上下文长度.
"""

from __future__ import annotations

import torch
from torch import nn


def build_tables(head_dim: int, max_seq_len: int, base: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    """预计算 cos 与 sin 表.

    返回形状均为 (max_seq_len, head_dim // 2) 的 fp32 张量:
        tables[m, i] = cos/sin(m * theta_i),  theta_i = base^(-2i/head_dim).
    """
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim 必须为偶数, 收到 {head_dim}")

    # i = 0, 2, 4, ... 对应公式中的 "第 i 对" 的指数 2i, 因此这里步长为 2.
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    inv_freq = base ** (-exponents)

    # 外积: (T, 1) x (d/2,) -> (T, d/2)
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return angles.cos(), angles.sin()


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """对最后一维做相邻配对旋转.

    参数:
        x:   (..., T, head_dim)
        cos: (T, head_dim/2) 或可广播到 x 偶数位切片的形状
        sin: 同 cos

    返回:
        与 x 同形状的张量.
    """
    # 拆成偶数位与奇数位两个切片, 分别对应 x_{2i} 与 x_{2i+1}
    even = x[..., 0::2]
    odd = x[..., 1::2]

    rotated_even = even * cos - odd * sin
    rotated_odd = even * sin + odd * cos

    # stack 后在最后一维展开, 恢复 (..., T, head_dim) 的相邻配对顺序
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class RoPE(nn.Module):
    """持有位置表, 并对输入的 Q 或 K 施加旋转.

    只作用于 Q 与 K, 不作用于 V (设计说明 3.4 节第 2 点).
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        cos, sin = build_tables(head_dim, max_seq_len, base)
        # persistent=False: 表是常量, 不需要存进检查点
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

    def forward(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        """输入 (B, H, T, head_dim), 位置取 offset..offset+T-1, 输出同形状.

        offset 用于增量解码: 缓存中已有 offset 个 token 时, 新 token 的位置
        从 offset 开始, 而不是重新从 0 开始.
        """
        seq_len = x.size(-2)
        end = offset + seq_len
        if end > self.max_seq_len:
            raise ValueError(f"位置 {end} 超过表的长度 {self.max_seq_len}")

        # 旋转在 fp32 下进行, 表也已是 fp32; 计算完再降回输入 dtype.
        cos = self.cos[offset:end].to(x.device)
        sin = self.sin[offset:end].to(x.device)
        return rotate(x.float(), cos, sin).to(x.dtype)
