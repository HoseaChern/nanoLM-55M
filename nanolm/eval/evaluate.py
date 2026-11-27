"""语言模型的验证损失评估.

公式 (设计说明 10 节):
    验证损失为按 token 平均的交叉熵, 单位 nats/token:

        L = (1/N) * sum_i -log p(y_i | x_<i)

    换算为 bit/token 时除以 ln 2:

        L_bit = L / ln 2.

    与语料的一阶熵 $H_1$ 比较: 模型损失必须明显低于 $H_1$, 才说明用到了上下文.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from nanolm.data.blocks import TokenBlocks


@torch.no_grad()
def evaluate_lm_loss(
    model: nn.Module,
    val_data: TokenBlocks,
    *,
    batch_size: int,
    max_batches: int,
    device: torch.device,
    autocast_dtype: torch.dtype,
) -> dict[str, float]:
    """在验证块上计算平均交叉熵.

    max_batches 固定取前若干批, 与训练期间的评估子集一致, 保证跨检查点可比.
    返回 nats/token, bit/token 与参与统计的 token 数.
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    enabled = device.type == "cuda"

    for index, (inputs, targets) in enumerate(val_data.iter_val(batch_size)):
        if index >= max_batches:
            break
        inputs = inputs.to(device)
        targets = targets.to(device)
        with torch.autocast(device_type=device.type, dtype=autocast_dtype, enabled=enabled):
            logits, _ = model(inputs)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss)
        total_tokens += targets.numel()

    mean_nats = total_loss / max(total_tokens, 1)
    return {
        "val_loss_nats": mean_nats,
        "val_bits_per_token": mean_nats / math.log(2.0),
        "tokens": float(total_tokens),
    }
