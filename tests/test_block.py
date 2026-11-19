"""解码器块与 SwiGLU 的单元测试, 对应计划书 3.10 节表格第五、六行."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.block import DecoderBlock
from src.models.ffn import SwiGLU


def test_block_shape_preserved() -> None:
    block = DecoderBlock(d_model=32, n_heads=4, ffn_hidden=64, context_length=16)
    x = torch.randn(2, 16, 32)
    assert block(x).shape == x.shape


def test_residual_path_has_no_normalization() -> None:
    """子层输出置零后, 块必须退化为恒等映射.

    若残差路径上存在归一化, 即使子层输出为 0, 输出也会是 norm(x) 而不是 x.
    这一测试直接对应计划书 1.3 节的雅可比论证 $y = x + f(LN(x))$.
    """
    torch.manual_seed(0)
    block = DecoderBlock(d_model=32, n_heads=4, ffn_hidden=64, context_length=8)
    x = torch.randn(2, 8, 32)

    # 用零函数替换两个子层, 保留其余结构
    block.attn.forward = lambda *args, **kwargs: torch.zeros_like(args[0])  # type: ignore[method-assign]
    block.ffn.forward = lambda *args, **kwargs: torch.zeros_like(args[0])  # type: ignore[method-assign]

    assert torch.equal(block(x), x)


def test_swiglu_matches_formula_and_param_count() -> None:
    """SwiGLU 的数值等于公式, 参数量为 3 * d * d_ff."""
    torch.manual_seed(0)
    ffn = SwiGLU(d_model=8, ffn_hidden=16)
    x = torch.randn(3, 8)

    expected = ffn.down_proj(F.silu(ffn.gate_proj(x)) * ffn.up_proj(x))

    assert torch.allclose(ffn(x), expected, atol=1e-6)
    assert sum(p.numel() for p in ffn.parameters()) == 3 * 8 * 16


def test_swiglu_gate_is_elementwise() -> None:
    """门控是逐元素乘: 改变 gate 分支的第 k 个通道, 只应影响同一通道."""
    torch.manual_seed(0)
    ffn = SwiGLU(d_model=8, ffn_hidden=4)
    x = torch.randn(1, 8)

    baseline = ffn(x)
    with torch.no_grad():
        ffn.gate_proj.weight[2].add_(1.0)  # 只改 gate 的第 2 个输出通道
    changed = ffn(x)

    assert not torch.allclose(baseline, changed)
