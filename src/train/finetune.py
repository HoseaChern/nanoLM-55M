"""分类微调: 配置、数据加载与训练循环.

与预训练的差别 (计划书 6.2 节):
    - 优化器只更新需要梯度的参数 (线性探针时骨干被冻结);
    - 学习率取 $10^{-4}$ 到 $3\\times10^{-4}$ 量级, 远低于预训练;
    - 调度器为短程线性升温后线性衰减, 不做 WSD;
    - 每个 epoch 在验证集上评估, 保留验证准确率最高的权重, 最后只在测试集上
      评估一次.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, TensorDataset

from src.eval.metrics import classification_metrics


@dataclass(frozen=True)
class FinetuneConfig:
    """微调配方. 字段与 configs/finetune_cls.yaml 一一对应."""

    max_len: int = 512
    batch_size: int = 32
    epochs: int = 3
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_steps: int = 50
    seeds: tuple[int, ...] = (0, 1, 2)
    lora_rank: int = 8
    lora_alpha: float = 16.0

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size 与 epochs 必须为正")
        if self.max_len < 2:
            raise ValueError("max_len 至少为 2")
        for name in ("lr", "weight_decay", "lora_alpha"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name} 必须是数值, 收到 {value!r}")

    @classmethod
    def from_yaml(cls, path: Path) -> FinetuneConfig:
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        known = {field.name for field in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{path} 含未知字段: {sorted(unknown)}")
        if "seeds" in data:
            data["seeds"] = tuple(data["seeds"])
        return cls(**data)


def build_loader(
    ids: np.ndarray,
    mask: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    *,
    shuffle: bool,
    seed: int = 0,
) -> DataLoader:
    """构建 DataLoader; 训练集打乱并丢弃最后不足一批的样本."""
    dataset = TensorDataset(
        torch.from_numpy(ids),
        torch.from_numpy(mask),
        torch.from_numpy(labels),
    )
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle,
        generator=generator,
    )


def build_scheduler(optimizer: AdamW, total_steps: int, warmup_steps: int) -> LambdaLR:
    """线性升温后线性衰减到 0."""
    warmup = max(1, min(warmup_steps, total_steps))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return max(0.0, 1.0 - (step - warmup) / max(1, total_steps - warmup))

    return LambdaLR(optimizer, lr_lambda=factor)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, dtype: torch.dtype) -> dict[str, Any]:
    """在给定集合上评估, 返回指标与原始预测."""
    model.eval()
    predictions: list[np.ndarray] = []
    labels: list[np.ndarray] = []

    for input_ids, attention_mask, targets in loader:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=device.type == "cuda"):
            logits = model(input_ids, attention_mask)
        predictions.append(logits.float().argmax(dim=-1).cpu().numpy())
        labels.append(targets.numpy())

    return classification_metrics(np.concatenate(labels), np.concatenate(predictions))


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    config: FinetuneConfig,
    device: torch.device,
) -> dict[str, Any]:
    """训练并返回历史、最佳 epoch 与测试指标.

    只优化 requires_grad 为真的参数, 因此同一个函数同时适用于全参数微调与
    线性探针; 冻结逻辑由调用方设置.
    """
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = AdamW(trainable, lr=config.lr, weight_decay=config.weight_decay)
    total_steps = max(1, len(train_loader) * config.epochs)
    scheduler = build_scheduler(optimizer, total_steps, config.warmup_steps)

    best_accuracy = -1.0
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []
    started = time.perf_counter()

    for epoch in range(1, config.epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0

        for input_ids, attention_mask, targets in train_loader:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids, attention_mask)
                loss = F.cross_entropy(logits, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.detach()) * targets.numel()
            seen += targets.numel()

        validation = evaluate(model, val_loader, device, torch.bfloat16)
        record = {
            "epoch": epoch,
            "train_loss": running_loss / max(seen, 1),
            "val_accuracy": validation["accuracy"],
            "val_macro_f1": validation["macro_f1"],
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(record)

        if validation["accuracy"] > best_accuracy:
            best_accuracy = float(validation["accuracy"])
            best_epoch = epoch
            best_state = copy.deepcopy({name: tensor.detach().cpu() for name, tensor in model.state_dict().items()})

    if best_state is not None:
        model.load_state_dict(best_state)

    test_metrics = evaluate(model, test_loader, device, torch.bfloat16)
    return {
        "history": history,
        "best_epoch": best_epoch,
        "test": test_metrics,
        "elapsed_s": time.perf_counter() - started,
        "trainable_params": int(sum(parameter.numel() for parameter in trainable)),
        "total_params": int(sum(parameter.numel() for parameter in model.parameters())),
    }
