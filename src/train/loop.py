"""训练循环: 梯度累积、bf16 混合精度、梯度裁剪与日志.

一次优化器更新的数据流 (计划书 4.1 与 4.3 节):

    对 i = 1..G (G = grad_accum):
        (x, y) <- 第 i 个微批 (B, T)
        with autocast(bf16): loss_i = CE( model(x), y )
        loss_i / G 的反向传播累加到参数梯度
    梯度裁剪 (全局 L2 范数 <= grad_clip)
    optimizer.step()
    scheduler.step()

除以 G 的理由:
    梯度是线性算子, $\\nabla (\\frac{1}{G}\\sum_i L_i) = \\frac{1}{G}\\sum_i \\nabla L_i$,
    因此"每个微批除以 G 再累加"与"大 batch 一次计算"的梯度相同, 只在浮点
    舍入上不同.

为什么每个 micro batch 都读取数据:
    blocks_seen 在每消费一个块后前进, 检查点因此能精确记录数据位置.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import Optimizer

from src.data.blocks import TokenBlocks
from src.train.config import TrainConfig

# 显存单位换算: 报告中用十进制 GB
BYTES_PER_GB = 1e9


@dataclass
class TrainState:
    """可恢复的训练进度. 两个整数足以定位数据与调度.`"""

    global_step: int = 0
    blocks_seen: int = 0


class Trainer:
    """把模型、优化器、数据与进度装配成一个可中断的训练循环."""

    def __init__(
        self,
        *,
        model: nn.Module,
        optimizer: Optimizer,
        scheduler: object,
        data: TokenBlocks,
        config: TrainConfig,
        device: torch.device,
        state: TrainState | None = None,
        log_path: Path | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.data = data
        self.config = config
        self.device = device
        self.state = state or TrainState()
        self.log_path = log_path

        self._autocast_enabled = device.type == "cuda"

    def _to_device(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(self.device, non_blocking=True)

    def step(self) -> dict[str, Any]:
        """执行一次优化器更新, 返回本步的训练指标."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        started = time.perf_counter()
        loss_accumulator = torch.zeros((), device=self.device)
        # 记录本步实际使用的学习率 (scheduler.step 之后参数组里已是下一步的值)
        lr_used = float(self.optimizer.param_groups[0]["lr"])

        for _ in range(self.config.grad_accum):
            inputs, targets = self.data.sample_train(self.state.blocks_seen, self.config.batch_size)
            inputs = self._to_device(inputs)
            targets = self._to_device(targets)

            with torch.autocast(
                device_type=self.device.type,
                dtype=self.config.torch_dtype,
                enabled=self._autocast_enabled,
            ):
                _, loss = self.model(inputs, targets)

            # 除以累积步数, 使梯度等于大 batch 的平均梯度
            (loss / self.config.grad_accum).backward()
            loss_accumulator += loss.detach()
            self.state.blocks_seen += self.config.batch_size

        grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.optimizer.step()
        self.scheduler.step()
        self.state.global_step += 1

        step_time = time.perf_counter() - started
        metrics = {
            "step": self.state.global_step,
            "loss": float(loss_accumulator.item() / self.config.grad_accum),
            "lr": lr_used,
            "grad_norm": float(grad_norm),
            "tokens": self.config.tokens_per_step,
            "step_time_s": step_time,
            "tokens_per_s": self.config.tokens_per_step / step_time,
            "peak_mem_gb": torch.cuda.max_memory_allocated() / BYTES_PER_GB if self._autocast_enabled else 0.0,
        }

        if self.log_path is not None:
            self.append_log(metrics)
        return metrics

    @torch.no_grad()
    def evaluate(self, val_data: TokenBlocks, batch_size: int, max_batches: int | None = None) -> dict[str, float]:
        """在验证块上计算平均交叉熵, 按 token 数加权.

        验证不使用 dropout, 因此 `model.eval()` 与 `model.train()` 在本项目
        配置下结果相同; 仍显式切换, 以免将来加入 dropout 时漏掉.
        """
        self.model.eval()
        total_loss = 0.0
        total_tokens = 0

        for index, (inputs, targets) in enumerate(val_data.iter_val(batch_size)):
            if max_batches is not None and index >= max_batches:
                break
            inputs = self._to_device(inputs)
            targets = self._to_device(targets)
            with torch.autocast(
                device_type=self.device.type,
                dtype=self.config.torch_dtype,
                enabled=self._autocast_enabled,
            ):
                logits, _ = self.model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1),
                reduction="sum",
            )
            total_loss += float(loss)
            total_tokens += targets.numel()

        mean_loss = total_loss / max(total_tokens, 1)
        return {
            "val_loss": mean_loss,
            "val_bits_per_token": mean_loss / math.log(2.0),
        }

    def append_log(self, metrics: dict[str, Any]) -> None:
        """把一行指标追加到 JSONL; 写入失败不应中断训练."""
        assert self.log_path is not None
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")
