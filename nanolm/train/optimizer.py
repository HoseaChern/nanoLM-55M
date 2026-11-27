"""AdamW 配置: 参数分组与融合实现的选择.

优化器 (设计说明 6 节):
    AdamW, beta=(0.9, 0.95), weight_decay=0.1, 峰值 lr 由训练配置给出.

参数分组:
    矩阵参数 (ndim >= 2) 施加 weight decay; 一维参数 (RMSNorm 的 gamma,
    QK-Norm 的 gamma) 不施加. 依据是 weight decay 等价于对参数施加向零的
    收缩, 对归一化尺度做收缩会直接改变激活幅度, 不属于正则化的目标.

融合实现:
    CUDA 上使用 torch 的 fused AdamW (单 kernel 更新全部参数); CPU 上不可用,
    自动回退到普通实现. 该选择只影响速度, 不影响数学定义.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.optim import AdamW

from nanolm.train.config import TrainConfig

# AdamW 的分母保护项; 与 PyTorch 默认值一致, 不参与调参.
ADAM_EPS = 1e-8


def build_optimizer(model: nn.Module, config: TrainConfig) -> AdamW:
    """按参数维度分组构造 AdamW."""
    decay_params = [parameter for parameter in model.parameters() if parameter.ndim >= 2]
    no_decay_params = [parameter for parameter in model.parameters() if parameter.ndim < 2]

    groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]

    use_fused = torch.cuda.is_available()
    return AdamW(
        groups,
        lr=config.lr_peak,
        betas=(config.beta1, config.beta2),
        eps=ADAM_EPS,
        fused=use_fused,
    )
