"""因果注意力的单元测试, 对应计划书 3.10 节表格第三、四行.

两项核心检查:
    1. SDPA 与手写公式实现的数值一致 (相对误差小于 1e-5);
    2. 因果性: 改动 t' > t 的输入, t 处的输出不变.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.models.attention import CausalSelfAttention, reference_attention


def test_reference_matches_sdpa() -> None:
    """手写 softmax(QK^T/sqrt(d)+M)V 与 PyTorch 融合实现应一致."""
    torch.manual_seed(0)
    q = torch.randn(2, 4, 16, 8)
    k = torch.randn(2, 4, 16, 8)
    v = torch.randn(2, 4, 16, 8)

    expected = reference_attention(q, k, v, is_causal=True)
    actual = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_module_output_shape() -> None:
    model = CausalSelfAttention(d_model=32, n_heads=4, context_length=16)
    x = torch.randn(3, 16, 32)
    assert model(x).shape == x.shape


def test_causality_blocks_future_information() -> None:
    """位置 t 的输出只能依赖 <= t 的输入.

    把第 5 个位置及之后的输入替换为随机值, 前 5 个位置的输出必须逐元素不变;
    而第 5 个位置之后的输出应当改变 (否则说明模型根本没有用到这些输入).
    """
    torch.manual_seed(0)
    model = CausalSelfAttention(d_model=32, n_heads=4, context_length=32).eval()
    x = torch.randn(1, 8, 32)
    x_future_changed = x.clone()
    x_future_changed[:, 5:] = torch.randn(1, 3, 32)

    y = model(x)
    y_changed = model(x_future_changed)

    assert torch.allclose(y[:, :5], y_changed[:, :5], atol=1e-6)
    assert not torch.allclose(y[:, 5:], y_changed[:, 5:])


def test_reference_branch_matches_fused_branch() -> None:
    """模块内的手写分支与 SDPA 分支必须给出同一结果."""
    torch.manual_seed(0)
    model = CausalSelfAttention(d_model=32, n_heads=4, context_length=16).eval()
    x = torch.randn(2, 16, 32)

    fused = model(x)
    manual = model(x, reference=True)

    assert torch.allclose(fused, manual, atol=1e-5, rtol=1e-5)


def test_context_length_enforced() -> None:
    model = CausalSelfAttention(d_model=32, n_heads=4, context_length=8)
    with pytest.raises(ValueError):
        model(torch.randn(1, 9, 32))


def test_qk_norm_weights_exist_and_start_at_one() -> None:
    """QK-Norm 的 gamma 形状必须是 head_dim, 且初始化为 1."""
    model = CausalSelfAttention(d_model=32, n_heads=4, context_length=8)
    assert model.q_norm.weight.shape == (8,)
    assert torch.equal(model.q_norm.weight, torch.ones(8))
    assert torch.equal(model.k_norm.weight, torch.ones(8))
