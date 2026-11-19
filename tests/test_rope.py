"""RoPE 的单元测试, 对应计划书 3.10 节表格第二行.

三项核心性质:
    1. 位置 0 的旋转是恒等映射;
    2. 旋转保范数;
    3. <R_m q, R_n k> 只依赖 m - n.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.models.rope import RoPE, build_tables, rotate


def test_tables_shape_and_range() -> None:
    """表的形状为 (T, d_head/2), 且 cos/sin 的取值在 [-1, 1]."""
    cos, sin = build_tables(head_dim=8, max_seq_len=32)
    assert cos.shape == (32, 4)
    assert sin.shape == (32, 4)
    assert cos.abs().max() <= 1.0
    assert sin.abs().max() <= 1.0


def test_zero_position_is_identity() -> None:
    """m=0 时 cos=1, sin=0, 旋转必须逐元素相等."""
    torch.manual_seed(0)
    rope = RoPE(head_dim=8, max_seq_len=16)
    x = torch.randn(2, 3, 1, 8)  # 单 token, 位置 0

    assert torch.allclose(rope(x), x, atol=1e-6)


def test_rotation_preserves_norm() -> None:
    """旋转矩阵正交, 因此每个 token 的 L2 范数在旋转前后相等."""
    torch.manual_seed(0)
    rope = RoPE(head_dim=8, max_seq_len=16)
    x = torch.randn(2, 3, 16, 8)

    before = x.norm(dim=-1)
    after = rope(x).norm(dim=-1)

    assert torch.allclose(before, after, rtol=1e-5, atol=1e-5)


def test_pair_order_matches_matrix_formula() -> None:
    """单对维度上手工验证矩阵乘法.

    d_head=2 时只有一对维度, theta_0 = base^0 = 1. 取 x=(1,0), m=1, 则
    旋转结果应为 (cos 1, sin 1).
    """
    x = torch.tensor([[[[1.0, 0.0]]]])  # (1, 1, 1, 2)
    cos, sin = build_tables(head_dim=2, max_seq_len=4)

    out = rotate(x, cos[1:2], sin[1:2])
    expected = torch.tensor([[[[math.cos(1.0), math.sin(1.0)]]]])

    assert torch.allclose(out, expected, atol=1e-6)


def test_score_depends_only_on_relative_position() -> None:
    """固定 m-n, 改变绝对位置 m, <R_m q, R_n k> 必须不变.

    这是 RoPE 编码相对位置的直接证据, 也是计划书 8.1 节的观察量.
    """
    torch.manual_seed(0)
    head_dim = 8
    cos, sin = build_tables(head_dim=head_dim, max_seq_len=64)
    q = torch.randn(1, 1, 1, head_dim)
    k = torch.randn(1, 1, 1, head_dim)

    def rotated(vector: torch.Tensor, position: int) -> torch.Tensor:
        return rotate(vector, cos[position : position + 1], sin[position : position + 1])

    for distance in (1, 3, 7, 15):
        scores = []
        for m in range(0, 20):
            n = m + distance
            scores.append((rotated(q, m) * rotated(k, n)).sum().item())
        spread = max(scores) - min(scores)
        assert spread < 1e-5, f"m-n={distance} 时分数散布 {spread}"


def test_odd_head_dim_rejected() -> None:
    """奇数维度无法相邻配对, 必须尽早报错."""
    with pytest.raises(ValueError):
        build_tables(head_dim=7, max_seq_len=8)


def test_sequence_longer_than_table_rejected() -> None:
    rope = RoPE(head_dim=8, max_seq_len=4)
    with pytest.raises(ValueError):
        rope(torch.randn(1, 1, 8, 8))
