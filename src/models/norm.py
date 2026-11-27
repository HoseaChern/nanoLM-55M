"""RMSNorm: 只做均方根归一化, 不减均值.

公式 (设计说明 3.3 节):

    RMSNorm(x) = x / sqrt( (1/d) * sum_i x_i^2 + eps ) * gamma

与 LayerNorm 的差别:
    LayerNorm 先减去均值再除以标准差; RMSNorm 省去减均值, 并把标准差换成
    均方根. 因此它对每个 token 的 d 维向量独立计算, 只依赖该向量的二阶矩.

为什么 eps 写在根号内:
    根号内是 $(1/d)\\|x\\|_2^2$, 当 x 全零时其值为 0, 除法发散; 加 eps 后
    分母的下界为 $\\sqrt{eps}$. 本项目 eps = 1e-6, 相对常见的均方值可忽略.

数值细节:
    平方和与开方在 fp32 下完成, 再把结果降回输入 dtype. bf16 的尾数只有
    8 位, 直接在 bf16 上求平方和会带来约 $2^{-8}$ 的相对误差; fp32 中间计算
    是 Llama 系列实现的通行做法, 也是设计说明 3.4 节对精度要求的同一理由.
"""

from __future__ import annotations

import torch
from torch import nn


class RMSNorm(nn.Module):
    """逐 token 的 RMS 归一化, 参数量为 d_model.

    参数:
        weight: 形状 (d_model,), 逐维缩放 gamma, 初始化为 1.
               gamma = 1 时, 输出的每个 token 满足 $\\|y\\|_2 = \\sqrt{d}$,
               该性质是 QK-Norm 上界推导的基础 (设计说明 3.5 节).
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model = d_model
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """输入与输出形状相同, 均为 (..., d_model)."""
        # 1. 升到 fp32 计算均方值: mean_i x_i^2, 形状 (..., 1)
        x32 = x.float()
        mean_square = x32.pow(2).mean(dim=-1, keepdim=True)

        # 2. 用 rsqrt 代替 1/sqrt, 少一次除法; eps 在根号内
        normalized = x32 * torch.rsqrt(mean_square + self.eps)

        # 3. 降回输入 dtype 后再乘 gamma. 若直接乘 fp32 的 weight, 输出会被
        #    提升为 fp32, 与 bf16 训练的显存预期不符.
        return normalized.to(x.dtype) * self.weight.to(x.dtype)
