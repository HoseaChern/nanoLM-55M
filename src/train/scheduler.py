"""WSD (Warmup-Stable-Decay) 学习率调度.

公式 (计划书 4.3 节). 设总步数 $S$, warmup $W$, decay 比例 $\\rho$,
衰减步数 $D = \\lfloor \\rho S \\rfloor$, 峰值学习率 $\\eta$:

    lr(t) = eta * t / W                                    , t < W
    lr(t) = eta                                            , W <= t < S-D
    lr(t) = eta * (1 - (1-r) * (t - (S-D)) / D)            , S-D <= t <= S

其中 $r$ = lr_final_ratio = 0.1, 即末段线性降到峰值的 10%.

为什么用 WSD 而不是余弦 (计划书 4.3 节):
    stable 段的取值与总步数无关, 训练在 stable 中途被夜间截断时, 检查点仍然
    是可用的; 只有进入 decay 后, 剩余步数才影响学习率.
"""

from __future__ import annotations

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def wsd_factor(step: int, total_steps: int, warmup_steps: int, decay_ratio: float, final_ratio: float = 0.1) -> float:
    """返回第 step 步相对峰值学习率的倍数.

    边界定义 (与计划书 4.3 节一致):
        factor(0)      = 0
        factor(W)      = 1
        factor(S-D)    = 1
        factor(S)      = final_ratio
    """
    if total_steps <= 0:
        raise ValueError("total_steps 必须为正")
    if warmup_steps < 0 or not 0.0 <= decay_ratio < 1.0:
        raise ValueError("warmup_steps 必须非负, decay_ratio 必须在 [0, 1) 内")
    if not 0.0 <= final_ratio <= 1.0:
        raise ValueError("final_ratio 必须在 [0, 1] 内")

    decay_steps = int(total_steps * decay_ratio)
    decay_start = total_steps - decay_steps

    if step < warmup_steps:
        return step / warmup_steps
    if step < decay_start:
        return 1.0

    # 末段线性衰减; 用 clamp 防止 step 略超总步数时出现负学习率
    progress = (step - decay_start) / max(decay_steps, 1)
    progress = min(progress, 1.0)
    return 1.0 - (1.0 - final_ratio) * progress


def build_scheduler(
    optimizer: Optimizer, total_steps: int, warmup_steps: int, decay_ratio: float, final_ratio: float = 0.1
) -> LambdaLR:
    """构造 LambdaLR.

    LambdaLR 的 state_dict 只含 last_epoch, 与计划书 5.1 节第 3 项对应;
    lr 本身由上式给出, 因此恢复 last_epoch 就恢复了整条曲线.
    """
    lambda_fn = lambda step: wsd_factor(step, total_steps, warmup_steps, decay_ratio, final_ratio)  # noqa: E731
    return LambdaLR(optimizer, lr_lambda=lambda_fn)


def build_warmup_constant(optimizer: Optimizer, warmup_steps: int) -> LambdaLR:
    """短程校准用的调度: 线性升温后保持恒定.

    校准只跑数百步, 短于正式训练的 warmup; 若沿用 WSD, 三组学习率都到不了
    峰值, 比较将失去意义. 这里的 lambda 从第 0 步的 $1/W$ 线性升到 1, 之后
    一直保持 1, 因此每组在相同步数内到达各自峰值.
    """
    if warmup_steps <= 0:
        raise ValueError("warmup_steps 必须为正")
    return LambdaLR(optimizer, lr_lambda=lambda step: min(1.0, (step + 1) / warmup_steps))
