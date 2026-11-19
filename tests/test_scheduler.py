"""WSD 调度的单元测试, 对应计划书 11.5 节第 1 步.

四个边界点与分段连续性是最容易写错的地方, 因此逐点验证, 并检查 LambdaLR
实际写入优化器的学习率与公式一致.
"""

from __future__ import annotations

from itertools import pairwise

import pytest
import torch

from src.train.scheduler import build_scheduler, wsd_factor


def test_boundaries_match_formula() -> None:
    total, warmup, ratio = 100, 10, 0.2
    decay_steps = 20
    decay_start = total - decay_steps  # 80

    assert wsd_factor(0, total, warmup, ratio) == 0.0
    assert wsd_factor(5, total, warmup, ratio) == 0.5
    assert wsd_factor(warmup - 1, total, warmup, ratio) == pytest.approx((warmup - 1) / warmup)
    assert wsd_factor(warmup, total, warmup, ratio) == 1.0
    assert wsd_factor(decay_start - 1, total, warmup, ratio) == 1.0
    assert wsd_factor(decay_start, total, warmup, ratio) == 1.0

    # 衰减到一半时: 1 - (1 - 0.1) * 0.5 = 0.55
    assert wsd_factor(decay_start + decay_steps // 2, total, warmup, ratio) == pytest.approx(0.55)
    assert wsd_factor(total, total, warmup, ratio) == pytest.approx(0.1)


def test_decay_is_monotone_and_continuous() -> None:
    values = [wsd_factor(step, 100, 10, 0.2) for step in range(80, 101)]

    assert all(left >= right for left, right in pairwise(values))
    assert values[0] == 1.0
    assert values[-1] == pytest.approx(0.1)


def test_scheduler_writes_expected_lr() -> None:
    """LambdaLR 在每个 optimizer.step 之后把 lr 设为 base * factor(step)."""
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([parameter], lr=1e-3)
    scheduler = build_scheduler(
        optimizer,
        total_steps=50,
        warmup_steps=5,
        decay_ratio=0.2,
        final_ratio=0.1,
    )

    observed = [optimizer.param_groups[0]["lr"]]
    for _ in range(50):
        optimizer.step()
        scheduler.step()
        observed.append(optimizer.param_groups[0]["lr"])

    expected = [1e-3 * wsd_factor(step, 50, 5, 0.2, 0.1) for step in range(51)]
    assert observed == pytest.approx(expected)


def test_invalid_arguments_rejected() -> None:
    with pytest.raises(ValueError):
        wsd_factor(0, total_steps=0, warmup_steps=1, decay_ratio=0.2)
    with pytest.raises(ValueError):
        wsd_factor(0, total_steps=10, warmup_steps=1, decay_ratio=1.0)
