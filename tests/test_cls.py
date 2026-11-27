"""分类数据、分类头、LoRA 与指标的单元测试."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanolm.data.cls import reservoir_by_class, split_by_class, tokenize_split
from nanolm.eval.metrics import classification_metrics
from nanolm.models.classifier import ClassifierModel
from nanolm.models.gpt import GPT, ModelConfig
from nanolm.models.lora import LoRALinear, apply_lora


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


def test_reservoir_respects_cap_and_labels() -> None:
    rows = ((f"text-{label}-{index}", label, f"class-{label}") for label in range(3) for index in range(100))
    reservoir, names, seen = reservoir_by_class(rows, cap_per_class=10, seed=0)

    assert set(reservoir) == {0, 1, 2}
    assert all(len(items) == 10 for items in reservoir.values())
    assert names[0] == "class-0"
    assert sum(seen.values()) == 300


def test_reservoir_is_deterministic() -> None:
    def build() -> dict[int, list[str]]:
        rows = ((f"text-{label}-{index}", label, "x") for label in range(2) for index in range(50))
        return reservoir_by_class(rows, cap_per_class=5, seed=7)[0]

    assert build() == build()


def test_split_sizes_per_class() -> None:
    reservoir = {0: [f"a{i}" for i in range(12)], 1: [f"b{i}" for i in range(12)]}
    splits = split_by_class(reservoir, {"train": 6, "val": 3, "test": 3}, seed=0)

    for name, size in (("train", 6), ("val", 3), ("test", 3)):
        labels = [label for _, label in splits[name]]
        assert len(labels) == size * 2
        assert labels.count(0) == size


def test_tokenize_split_pads_and_truncates() -> None:
    class StubTokenizer:
        def encode_batch(self, texts: list[str], add_special_tokens: bool = False) -> list[SimpleNamespace]:
            return [SimpleNamespace(ids=list(range(len(text)))[:10]) for text in texts]

    ids, mask, labels = tokenize_split(StubTokenizer(), [("abcd", 1), ("ab", 0)], max_len=4, pad_id=99)

    assert ids.shape == (2, 4)
    assert ids[0].tolist() == [0, 1, 2, 3]
    assert mask[0].tolist() == [1, 1, 1, 1]
    assert ids[1].tolist() == [0, 1, 99, 99]
    assert mask[1].tolist() == [1, 1, 0, 0]
    assert labels.tolist() == [1, 0]


def test_classifier_ignores_padding_after_last_token() -> None:
    """因果性 + 最后一个有效 token 池化: 改 padding 不应改变 logits."""
    torch.manual_seed(0)
    backbone = GPT(tiny_config())
    model = ClassifierModel(backbone, num_classes=3).eval()

    ids = torch.randint(0, 64, (1, 8))
    mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
    ids_padded = ids.clone()
    ids_padded[0, 5:] = torch.randint(0, 64, (3,))

    with torch.no_grad():
        first = model(ids, mask)
        second = model(ids_padded, mask)

    assert first.shape == (1, 3)
    assert torch.allclose(first, second, atol=1e-6)


def test_lora_starts_as_identity() -> None:
    base = torch.nn.Linear(8, 4)
    layer = LoRALinear(base, rank=2, alpha=4.0)
    x = torch.randn(3, 8)

    assert torch.allclose(layer(x), base(x))
    assert not base.weight.requires_grad
    assert layer.lora_a.requires_grad and layer.lora_b.requires_grad


def test_apply_lora_replaces_expected_layers() -> None:
    model = GPT(tiny_config(n_layers=2))
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    replaced = apply_lora(model, ("q_proj", "v_proj"), rank=2, alpha=4.0)

    assert replaced == 4  # 2 层 x (q, v)
    assert model.blocks[0].attn.q_proj.lora_a.requires_grad
    assert all(not parameter.requires_grad for parameter in model.blocks[0].attn.k_proj.parameters())


def test_classification_metrics() -> None:
    labels = np.array([0, 1, 1, 0])
    predictions = np.array([0, 1, 0, 0])
    metrics = classification_metrics(labels, predictions)

    assert metrics["accuracy"] == 0.75
    # 类 0: TP=2, FP=1, FN=0 -> 0.8; 类 1: TP=1, FN=1 -> 0.667; 宏平均 0.7333
    assert metrics["macro_f1"] == pytest.approx(0.7333, abs=1e-4)
    assert metrics["num_samples"] == 4
