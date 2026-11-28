"""可视化: 注意力、RoPE 相对位置、损失曲线与混淆矩阵.

所有函数只读取权重与日志, 不修改训练状态. 绘图使用 Agg 后端, 可在无显示
环境运行.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch import nn

from nanolm.models.rope import build_tables, rotate

# Agg 后端必须在导入 pyplot 前设置, 以便在无显示环境运行.
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

# 统一风格: 论文上下文、白底网格、低饱和配色. 字体仍需单独指定 CJK.
sns.set_theme(context="paper", style="whitegrid", palette="deep")
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "Noto Sans CJK TC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE = sns.color_palette("deep")


@torch.no_grad()
def capture_attention(model: nn.Module, token_ids: list[int], layer: int = -1) -> np.ndarray:
    """返回指定层各头的因果注意力权重, 形状 (H, T, T).

    这里复刻注意力内部的 Q/K 投影、QK-Norm 与 RoPE, 以便取到 softmax 权重;
    不修改模型本身. 最后返回 CPU 上的 numpy 数组.
    """
    device = next(model.parameters()).device
    ids = torch.tensor([token_ids], dtype=torch.long, device=device)
    x = model.token_embedding(ids)
    blocks = model.blocks
    target = layer if layer >= 0 else len(blocks) + layer

    for index, block in enumerate(blocks):
        if index == target:
            hidden = block.norm1(x)
            attn = block.attn
            batch, seq_len, _ = hidden.shape
            shape = (batch, seq_len, attn.n_heads, attn.head_dim)

            q = attn.q_proj(hidden).view(shape).transpose(1, 2)
            k = attn.k_proj(hidden).view(shape).transpose(1, 2)
            q = attn.q_norm(q)
            k = attn.k_norm(k)
            q = attn.rope(q)
            k = attn.rope(k)

            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(attn.head_dim)
            future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=device), diagonal=1)
            scores = scores.masked_fill(future, float("-inf"))
            weights = torch.softmax(scores, dim=-1)
            return weights[0].cpu().numpy()

        x = block(x)

    raise ValueError(f"层号 {layer} 超出范围")


def rope_similarity_matrix(head_dim: int, max_len: int, seed: int = 0) -> np.ndarray:
    """计算 S[m, n] = <R_m q, R_n k>, 用于观察只依赖 m-n 的结构."""
    generator = torch.Generator().manual_seed(seed)
    q = torch.randn(1, 1, 1, head_dim, generator=generator)
    k = torch.randn(1, 1, 1, head_dim, generator=generator)
    cos, sin = build_tables(head_dim, max_len)

    rotated_q = torch.cat([rotate(q, cos[m : m + 1], sin[m : m + 1]) for m in range(max_len)], dim=-2)
    rotated_k = torch.cat([rotate(k, cos[n : n + 1], sin[n : n + 1]) for n in range(max_len)], dim=-2)

    return (rotated_q.squeeze() @ rotated_k.squeeze().transpose(0, 1)).numpy()


def plot_attention(weights: np.ndarray, tokens: list[str], path: Path, title: str) -> None:
    """绘制头平均注意力热图."""
    mean = weights.mean(axis=0)
    figure, axis = plt.subplots(figsize=(6.4, 5.6))
    image = axis.imshow(mean, cmap="viridis", aspect="auto")
    axis.grid(False)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    step = max(1, len(tokens) // 8)
    ticks = list(range(0, len(tokens), step))
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xticklabels([tokens[i] for i in ticks], rotation=45, ha="right")
    axis.set_yticklabels([tokens[i] for i in ticks])
    axis.set_xlabel("key position")
    axis.set_ylabel("query position")
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_rope(matrix: np.ndarray, path: Path) -> None:
    """左图为相似度矩阵, 右图为不同 m 下的剖线, 显示只依赖 n-m."""
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    image = left.imshow(matrix, cmap="RdBu_r", aspect="auto")
    left.grid(False)
    figure.colorbar(image, ax=left, fraction=0.046, pad=0.04)
    left.set_xlabel("n")
    left.set_ylabel("m")
    left.set_title("rope similarity <R_m q, R_n k>")

    size = matrix.shape[0]
    for m in (0, size // 4, size // 2):
        right.plot(np.arange(size) - m, matrix[m], label=f"m={m}")
    right.set_xlabel("n - m")
    right.set_ylabel("score")
    right.set_title("collapsed by relative position")
    right.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_loss(log_path: Path, path: Path) -> None:
    """读取 JSONL, 绘制训练损失散点与验证损失折线."""
    train_steps, train_loss = [], []
    val_steps, val_loss = [], []
    with log_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "loss" in record and "step_time_s" in record:
                train_steps.append(record["step"])
                train_loss.append(record["loss"])
            elif "val_loss" in record:
                val_steps.append(record["step"])
                val_loss.append(record["val_loss"])

    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.scatter(train_steps, train_loss, s=4, alpha=0.35, label="train")
    axis.plot(val_steps, val_loss, marker="o", color="tab:red", label="validation")
    axis.set_xlabel("step")
    axis.set_ylabel("loss (nats/token)")
    axis.set_title("pretraining loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_confusion(matrix: np.ndarray, labels: list[str], path: Path) -> None:
    """绘制混淆矩阵, 单元格为计数."""
    figure, axis = plt.subplots(figsize=(8.2, 7.2))
    image = axis.imshow(matrix, cmap="Blues")
    axis.grid(False)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_yticklabels(labels)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title("confusion matrix")

    total = max(1, matrix.sum())
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            if value:
                axis.text(
                    column,
                    row,
                    str(value),
                    ha="center",
                    va="center",
                    color="white" if value > 0.1 * total else "black",
                    fontsize=7,
                )
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_attention_layers(per_layer: list[np.ndarray], path: Path, title: str) -> None:
    """按层绘制头平均注意力, 用于观察浅层与深层的模式差异."""
    count = len(per_layer)
    columns = 4 if count >= 4 else count
    rows = (count + columns - 1) // columns
    figure, axes = plt.subplots(rows, columns, figsize=(3.1 * columns, 2.9 * rows), squeeze=False)

    for index, (axis, weights) in enumerate(zip(axes.flat, per_layer, strict=False)):
        image = axis.imshow(weights.mean(axis=0), cmap="viridis", aspect="auto")
        axis.grid(False)
        axis.set_title(f"layer {index}", fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    for axis in list(axes.flat)[count:]:
        axis.axis("off")

    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_throughput(payload: dict, path: Path) -> None:
    """横轴为 prompt token 数, 左轴为吞吐, 右轴为加速比."""
    points = payload["points"]
    tokens = [point["prompt_tokens"] for point in points]
    cache = [point["cache"]["tokens_per_s"] for point in points]
    recompute = [point["recompute"]["tokens_per_s"] for point in points]
    speedup = [point["speedup"] for point in points]

    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    axis.plot(tokens, cache, marker="o", label="KV cache", color=PALETTE[0])
    axis.plot(tokens, recompute, marker="s", label="recompute", color=PALETTE[1])
    axis.set_xlabel("prompt tokens")
    axis.set_ylabel("tokens per second")
    axis.grid(alpha=0.3)
    axis.legend(loc="center left")

    right = axis.twinx()
    right.plot(tokens, speedup, color=PALETTE[2], linestyle="--", marker="^", label="speedup")
    right.set_ylabel("speedup (x)")
    right.legend(loc="lower right")

    axis.set_title("decoding throughput vs. context length")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot_ablation(results: list[dict], baseline: float, path: Path, seed2: dict | None = None) -> None:
    """横向条形图显示各变体相对基线的验证损失差; 第二种子以点标出."""
    deltas = [result["val_loss"] - baseline for result in results]
    order = np.argsort(deltas)
    names = [results[index]["variant"] for index in order]
    values = [deltas[index] for index in order]
    colors = [PALETTE[3] if value > 0 else PALETTE[0] for value in values]

    figure, axis = plt.subplots(figsize=(7.0, 4.2))
    axis.barh(names, values, color=colors, alpha=0.8)
    axis.axvline(0.0, color="black", linewidth=0.8)

    if seed2 is not None:
        seed2_baseline = seed2.get("baseline", baseline)
        labeled = False
        for position, name in enumerate(names):
            if name in seed2:
                delta = seed2[name] - seed2_baseline
                axis.scatter(
                    delta,
                    position,
                    color="black",
                    zorder=3,
                    s=18,
                    label="seed 2" if not labeled else None,
                )
                labeled = True
        axis.legend(loc="lower right")

    for index, value in enumerate(values):
        # 负值标签放在零线右侧, 避免与左侧刻度文字重叠.
        position = value + 0.02 if value >= 0 else 0.02
        axis.text(position, index, f"{value:+.3f}", va="center", ha="left", fontsize=8)

    axis.set_xlabel("validation loss difference vs. baseline (nats)")
    axis.set_title("architecture ablation, 120 steps")
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def per_class_f1(confusion: np.ndarray) -> np.ndarray:
    """由混淆矩阵计算每类 F1: $F_1 = 2 TP / (2 TP + FP + FN)$."""
    matrix = np.asarray(confusion, dtype=float)
    true_positive = np.diag(matrix)
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)
    return 2 * true_positive / np.maximum(predicted + actual, 1e-12)


def plot_class_f1(per_variant: dict[str, np.ndarray], labels: list[str], path: Path) -> None:
    """分组柱状图比较各变体的逐类 F1, 每类一组."""
    variants = list(per_variant)
    index = np.arange(len(labels))
    width = 0.8 / len(variants)

    figure, axis = plt.subplots(figsize=(11.0, 4.6))
    for offset, variant in enumerate(variants):
        axis.bar(
            index + (offset - (len(variants) - 1) / 2) * width,
            per_variant[variant],
            width,
            label=variant,
            color=PALETTE[offset],
        )

    axis.set_xticks(index)
    axis.set_xticklabels(labels, rotation=45, ha="right")
    axis.set_ylabel("F1")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("THUCNews per-class F1, mean over 3 seeds")
    axis.legend(ncol=len(variants))
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
