"""消融变体的结构与参数量测试."""

from __future__ import annotations

import torch

from nanolm.models.ablation import build_variant, parameter_count
from nanolm.models.gpt import GPT, ModelConfig


def tiny_config() -> ModelConfig:
    return ModelConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_hidden=64,
        context_length=16,
    )


def test_variants_forward_and_param_counts() -> None:
    config = tiny_config()
    ids = torch.randint(0, 64, (2, 8))
    baseline = GPT(config)
    baseline_params = parameter_count(baseline)

    for name in ("post_ln", "layernorm", "no_rope", "no_qk_norm", "gelu", "untied"):
        model = build_variant(name, config).eval()
        with torch.no_grad():
            logits, _ = model(ids)
        assert logits.shape == (2, 8, 64), name

        params = parameter_count(model)
        if name in ("post_ln", "no_rope"):
            assert params == baseline_params
        elif name == "layernorm":
            assert params == baseline_params + 2 * config.d_model * config.n_layers
        elif name == "no_qk_norm":
            head_dim = config.d_model // config.n_heads
            assert params == baseline_params - 2 * head_dim * config.n_layers
        elif name == "untied":
            assert params == baseline_params + config.vocab_size * config.d_model
        elif name == "gelu":
            assert params != baseline_params


def test_post_ln_block_is_not_identity_by_default() -> None:
    """Post-LN 变体应正常输出, 且与 baseline 不同."""
    config = tiny_config()
    ids = torch.randint(0, 64, (1, 8))
    torch.manual_seed(0)
    baseline = GPT(config).eval()
    torch.manual_seed(0)
    post = build_variant("post_ln", config).eval()

    with torch.no_grad():
        left, _ = baseline(ids)
        right, _ = post(ids)

    assert not torch.allclose(left, right)
