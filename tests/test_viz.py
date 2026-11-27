"""可视化函数的单元测试.

检查结构与文件产出, 不检查像素内容.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from nanolm.eval.attention_viz import (
    capture_attention,
    plot_attention,
    plot_confusion,
    plot_loss,
    plot_rope,
    rope_similarity_matrix,
)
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


def test_capture_attention_shape_and_causality() -> None:
    torch.manual_seed(0)
    model = GPT(tiny_config()).eval()
    weights = capture_attention(model, list(range(8)), layer=-1)

    assert weights.shape == (4, 8, 8)
    assert np.allclose(weights.sum(axis=-1), 1.0, atol=1e-5)
    upper = np.triu_indices(8, k=1)
    assert np.allclose(weights[:, upper[0], upper[1]], 0.0, atol=1e-6)


def test_rope_matrix_is_toeplitz() -> None:
    matrix = rope_similarity_matrix(head_dim=8, max_len=16, seed=0)

    assert matrix.shape == (16, 16)
    # 只依赖 n-m: 向右下平移一格, 数值不变
    assert np.allclose(matrix[1:, 1:], matrix[:-1, :-1], atol=1e-5)


def test_plots_write_files(tmp_path: Path) -> None:
    attention = np.random.default_rng(0).random((2, 6, 6))
    attention /= attention.sum(axis=-1, keepdims=True)
    plot_attention(attention, list("abcdef"), tmp_path / "attention.png", "test")

    plot_rope(rope_similarity_matrix(8, 12), tmp_path / "rope.png")

    log = tmp_path / "log.jsonl"
    with log.open("w", encoding="utf-8") as handle:
        for step in range(1, 6):
            handle.write(json.dumps({"step": step, "loss": 10.0 - step, "step_time_s": 1.0}) + "\n")
        handle.write(json.dumps({"step": 5, "val_loss": 5.0}) + "\n")
    plot_loss(log, tmp_path / "loss.png")

    plot_confusion(np.array([[3, 1], [2, 4]]), ["a", "b"], tmp_path / "confusion.png")

    for name in ("attention.png", "rope.png", "loss.png", "confusion.png"):
        path = tmp_path / name
        assert path.exists() and path.stat().st_size > 0
