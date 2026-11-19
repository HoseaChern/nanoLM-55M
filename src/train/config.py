"""训练配方配置.

与 configs/train_wsd.yaml 一一对应. 该文件只描述"怎么训练", 不包含模型结构;
模型结构由 `src.models.gpt.ModelConfig` 描述. 两者分开的好处是: 同一结构可以
配不同配方 (预训练、微调、消融), 而配方不变时可以只换结构.

有效批量的定义:
    每步处理的 token 数 = batch_size * (context_length - 1) * grad_accum

减 1 的原因见 `src.data.blocks`: 块内位移一位做 next-token 预测, 每块实际
贡献 block_size - 1 个预测.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import torch
import yaml

# 训练支持的浮点类型. bf16 是本项目的主线; 其余两种保留给对照实验.
_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class TrainConfig:
    """训练配方. 字段名与 YAML 键一一对应."""

    batch_size: int
    context_length: int
    grad_accum: int
    lr_peak: float
    lr_final_ratio: float = 0.1
    warmup_steps: int = 300
    decay_ratio: float = 0.2
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    dtype: str = "bfloat16"
    seed: int = 20261119
    tokens_target: float = 1.5e9

    def __post_init__(self) -> None:
        if self.batch_size <= 0 or self.grad_accum <= 0:
            raise ValueError("batch_size 与 grad_accum 必须为正")
        if self.context_length < 2:
            raise ValueError("context_length 至少为 2, 否则无法做位移预测")
        if self.dtype not in _DTYPES:
            raise ValueError(f"dtype 必须是 {sorted(_DTYPES)} 之一")
        if not 0.0 <= self.decay_ratio < 1.0:
            raise ValueError("decay_ratio 必须在 [0, 1) 内")
        if not 0.0 <= self.lr_final_ratio <= 1.0:
            raise ValueError("lr_final_ratio 必须在 [0, 1] 内")

        # YAML 1.1 把 1.5e9 解析成字符串 (指数必须带符号). 这里显式检查数值类型,
        # 让错误在配置加载时暴露, 而不是几百步后才在算术运算里失败.
        numeric_fields = (
            "lr_peak",
            "lr_final_ratio",
            "decay_ratio",
            "weight_decay",
            "beta1",
            "beta2",
            "grad_clip",
            "tokens_target",
        )
        for name in numeric_fields:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name} 必须是数值, 收到 {value!r}")

    @property
    def torch_dtype(self) -> torch.dtype:
        return _DTYPES[self.dtype]

    @property
    def tokens_per_step(self) -> int:
        """一次优化器更新消费的 token 数."""
        return self.batch_size * (self.context_length - 1) * self.grad_accum

    def total_steps(self, tokens: float | None = None) -> int:
        """把目标 token 数换算为优化器步数, 向上取整."""
        target = self.tokens_target if tokens is None else tokens
        return max(1, int(target / self.tokens_per_step + 0.5))

    @classmethod
    def from_yaml(cls, path: Path) -> TrainConfig:
        """读取 YAML; 未知字段直接报错, 避免笔误被静默忽略."""
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
        known = {field.name for field in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{path} 含未知字段: {sorted(unknown)}")
        return cls(**data)
