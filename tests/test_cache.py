"""KV cache 的等价性与边界测试.

判据: 带缓存与不带缓存的 logits 在相同前缀上一致; 增量解码每一步都与
重新前向整段的最后一位一致.
"""

from __future__ import annotations

import pytest
import torch

from nanolm.eval.sample import generate
from nanolm.models.gpt import GPT, ModelConfig


def tiny_config(**overrides: object) -> ModelConfig:
    defaults: dict[str, object] = {
        "vocab_size": 64,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "ffn_hidden": 64,
        "context_length": 16,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def test_prefill_matches_full_forward() -> None:
    """首次前向(空缓存)应与普通前向完全一致."""
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    ids = torch.randint(0, 64, (2, 8))

    with torch.no_grad():
        full, _ = model(ids)
        cached, caches = model.forward_cached(ids)

    assert torch.allclose(full, cached, atol=1e-6)
    assert len(caches) == 2
    # (B, H, T, head_dim) = (2, 4, 8, 8)
    assert caches[0][0].shape == (2, 4, 8, 8)


def test_incremental_matches_full_forward() -> None:
    """逐 token 增量解码的 logits 应与整段重算的最后一位一致."""
    torch.manual_seed(1)
    model = GPT(tiny_config()).eval()
    prompt = torch.randint(0, 64, (1, 6))

    with torch.no_grad():
        logits, caches = model.forward_cached(prompt)
        for _ in range(4):
            next_id = int(logits[0, -1].argmax())
            prompt = torch.cat([prompt, torch.tensor([[next_id]])], dim=1)
            full, _ = model(prompt)
            logits, caches = model.forward_cached(torch.tensor([[next_id]]), past=caches)
            assert torch.allclose(full[:, -1], logits[:, -1], atol=1e-6)


def test_cache_grows_by_one_per_step() -> None:
    torch.manual_seed(2)
    model = GPT(tiny_config()).eval()
    _, caches = model.forward_cached(torch.randint(0, 64, (1, 5)))
    assert caches[0][0].shape[-2] == 5

    _, caches = model.forward_cached(torch.randint(0, 64, (1, 1)), past=caches)
    assert caches[0][0].shape[-2] == 6


def test_multi_token_with_cache_rejected() -> None:
    """带缓存时若一次送入多个 token, 因果掩码需要显式构造, 目前直接拒绝."""
    model = GPT(tiny_config()).eval()
    _, caches = model.forward_cached(torch.randint(0, 64, (1, 4)))
    with pytest.raises(ValueError):
        model.forward_cached(torch.randint(0, 64, (1, 2)), past=caches)


def test_cache_cannot_exceed_context() -> None:
    model = GPT(tiny_config(context_length=8)).eval()
    _, caches = model.forward_cached(torch.randint(0, 64, (1, 8)))
    with pytest.raises(ValueError):
        model.forward_cached(torch.randint(0, 64, (1, 1)), past=caches)


def test_generate_with_and_without_cache_agree() -> None:
    """贪心解码下, 两种实现的输出序列应相同."""
    torch.manual_seed(3)
    model = GPT(tiny_config()).eval()
    prompt = [1, 2, 3, 4, 5]

    cached = generate(
        model,
        prompt,
        max_new_tokens=5,
        temperature=0.0,
        top_k=0,
        context_length=16,
        device=torch.device("cpu"),
        use_cache=True,
    )
    plain = generate(
        model,
        prompt,
        max_new_tokens=5,
        temperature=0.0,
        top_k=0,
        context_length=16,
        device=torch.device("cpu"),
        use_cache=False,
    )

    assert cached == plain
