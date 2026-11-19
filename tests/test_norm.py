"""RMSNorm 的单元测试, 对应计划书 3.10 节表格第一行."""

from __future__ import annotations

import torch

from src.models.norm import RMSNorm


def test_shape_preserved_and_formula() -> None:
    """形状不变, 且数值等于公式的直接实现."""
    torch.manual_seed(0)
    x = torch.randn(2, 5, 8)
    norm = RMSNorm(8)
    y = norm(x)

    # 公式: x / sqrt(mean(x^2) + eps) * gamma, 此处 gamma = 1
    expected = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + norm.eps)

    assert y.shape == x.shape
    assert torch.allclose(y, expected, atol=1e-6)


def test_unit_gamma_gives_sqrt_d_norm() -> None:
    """gamma=1 时每个 token 的 L2 范数为 sqrt(d), 这是 QK-Norm 上界的基础."""
    torch.manual_seed(0)
    d_model = 64
    x = torch.randn(4, 16, d_model)
    y = RMSNorm(d_model)(x)

    norms = y.norm(dim=-1)
    assert torch.allclose(norms, torch.full_like(norms, d_model**0.5), rtol=1e-5)


def test_gamma_gradient_is_nonzero() -> None:
    """gamma 必须参与计算图, 否则训练时它不会被更新."""
    torch.manual_seed(0)
    x = torch.randn(2, 3, 8, requires_grad=True)
    norm = RMSNorm(8)
    norm(x).sum().backward()

    assert norm.weight.grad is not None
    assert norm.weight.grad.abs().sum() > 0


def test_output_dtype_follows_input() -> None:
    """bf16 输入应得到 bf16 输出, 否则显存占用翻倍."""
    x = torch.randn(2, 3, 8, dtype=torch.bfloat16)
    y = RMSNorm(8)(x)

    assert y.dtype == torch.bfloat16


def test_zero_input_stays_zero() -> None:
    """eps 只防止除零, 不应把零向量抬成非零值."""
    x = torch.zeros(1, 1, 8)
    y = RMSNorm(8)(x)

    assert torch.equal(y, x)
