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
    per_class_f1,
    plot_ablation,
    plot_attention,
    plot_attention_layers,
    plot_class_f1,
    plot_confusion,
    plot_loss,
    plot_rope,
    plot_throughput,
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


def test_per_class_f1_on_identity_and_errors() -> None:
    identity = np.eye(3) * 10
    assert np.allclose(per_class_f1(identity), 1.0)

    confusion = np.array([[8, 2], [3, 7]], dtype=float)
    # 类 0: TP=8, FP=3, FN=2 -> 16 / 21; 类 1: TP=7, FP=2, FN=3 -> 14 / 19
    assert np.allclose(per_class_f1(confusion), [16 / 21, 14 / 19])


def test_plots_write_files(tmp_path: Path) -> None:
    attention = np.random.default_rng(0).random((2, 6, 6))
    attention /= attention.sum(axis=-1, keepdims=True)
    plot_attention(attention, list("abcdef"), tmp_path / "attention.png", "test")
    plot_attention_layers([attention, attention], tmp_path / "layers.png", "test")

    plot_rope(rope_similarity_matrix(8, 12), tmp_path / "rope.png")

    log = tmp_path / "log.jsonl"
    with log.open("w", encoding="utf-8") as handle:
        for step in range(1, 6):
            handle.write(json.dumps({"step": step, "loss": 10.0 - step, "step_time_s": 1.0}) + "\n")
        handle.write(json.dumps({"step": 5, "val_loss": 5.0}) + "\n")
    plot_loss(log, tmp_path / "loss.png")

    plot_confusion(np.array([[3, 1], [2, 4]]), ["a", "b"], tmp_path / "confusion.png")
    plot_class_f1(
        {"full": np.array([0.9, 0.8]), "random": np.array([0.7, 0.6])},
        ["a", "b"],
        tmp_path / "f1.png",
    )

    payload = {
        "points": [
            {
                "prompt_tokens": 128,
                "cache": {"tokens_per_s": 200.0},
                "recompute": {"tokens_per_s": 150.0},
                "speedup": 1.3,
            },
            {
                "prompt_tokens": 512,
                "cache": {"tokens_per_s": 190.0},
                "recompute": {"tokens_per_s": 70.0},
                "speedup": 2.7,
            },
        ]
    }
    plot_throughput(payload, tmp_path / "throughput.png")

    results = [
        {"variant": "baseline", "val_loss": 6.0},
        {"variant": "other", "val_loss": 6.2},
    ]
    plot_ablation(results, 6.0, tmp_path / "ablation.png", seed2={"baseline": 6.0, "other": 6.1})

    for name in (
        "attention.png",
        "layers.png",
        "rope.png",
        "loss.png",
        "confusion.png",
        "f1.png",
        "throughput.png",
        "ablation.png",
    ):
        path = tmp_path / name
        assert path.exists() and path.stat().st_size > 0
