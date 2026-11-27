"""因果多头自注意力: QK-Norm + RoPE + SDPA.

公式 (设计说明 3.5 与 3.6 节):

    Attn(Q, K, V) = softmax( Q K^T / sqrt(d_h) + M ) V

    M_{ij} = -inf,  j > i   (严格上三角, 屏蔽未来)
    M_{ij} =  0,    j <= i  (含对角线, token 必须能看到自身)

数据流:
    x -> W_q/W_k/W_v -> 拆头 -> QK-Norm -> RoPE -> 缩放点积注意力 -> 合并头
      -> W_o

为什么 QK-Norm 在 RoPE 之前 (设计说明 3.5 节):
    gamma = 1 时 RMSNorm 保证 $\\|q\\|_2 = \\|k\\|_2 = \\sqrt{d_h}$, 于是

        q^T k / sqrt(d_h) <= d_h / sqrt(d_h) = sqrt(d_h),

    softmax 的输入被限制在 $[-\\sqrt{d_h}, +\\sqrt{d_h}]$. 旋转是正交变换,
    保范数, 因此该上界在 RoPE 前后都成立; 选在 RoPE 之前是为了让 gamma 作用
    在未旋转的坐标基上, 与 Qwen3 等参考实现一致.

实现分工:
    - 前向使用 `torch.nn.functional.scaled_dot_product_attention`, 由 PyTorch
      选择 flash / memory-efficient 后端 (设计说明 3.6 节);
    - `reference_attention` 是逐步照抄公式的手写实现, 仅供测试做数值对照,
      不进入训练路径.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from nanolm.models.norm import RMSNorm
from nanolm.models.rope import RoPE


def reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
) -> torch.Tensor:
    """按公式逐项实现注意力, 作为 SDPA 的数值参照.

    参数形状均为 (B, H, T, d_h). 该函数不追求性能, 只追求与公式一一对应:
        1. 计算 QK^T / sqrt(d_h);
        2. 严格上三角填 -inf;
        3. 沿 key 维 softmax;
        4. 与 V 相乘.
    """
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    if is_causal:
        seq_len = q.size(-2)
        future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), diagonal=1)
        scores = scores.masked_fill(future, float("-inf"))

    weights = torch.softmax(scores, dim=-1)
    return torch.matmul(weights, v)


class CausalSelfAttention(nn.Module):
    """多头因果注意力. 主实现为标准 MHA (查询头数等于 KV 头数)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        context_length: int,
        rope_base: float = 10000.0,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model={d_model} 不能被 n_heads={n_heads} 整除")

        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.context_length = context_length
        self.dropout = dropout

        # 三个投影与输出投影都不带偏置: 偏置在语言模型上收益有限, 且会额外
        # 增加 4*d_model 个参数, 与本项目"参数可追溯"的目标不符.
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

        # QK-Norm 的归一化维度是 head_dim, 不是 d_model
        self.q_norm = RMSNorm(self.head_dim, rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, rms_norm_eps)

        self.rope = RoPE(self.head_dim, context_length, rope_base)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, d_model) -> (B, H, T, head_dim)."""
        batch, seq_len, _ = x.shape
        return x.view(batch, seq_len, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        *,
        reference: bool = False,
        past: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """输入输出均为 (B, T, d_model).

        reference=True 时改用 `reference_attention`, 只用于测试对照.
        past 为上一段的 (k, v) 缓存, 形状 (B, H, T_past, head_dim); 给出时
        只允许 T=1(增量解码), 因为因果掩码在 T>1 且带缓存时需要显式构造.
        use_cache=True 时额外返回本段的 (k, v).
        """
        batch, seq_len, _ = x.shape
        if seq_len > self.context_length:
            raise ValueError(f"序列长度 {seq_len} 超过 context_length={self.context_length}")
        if past is not None and seq_len != 1:
            raise ValueError("带缓存时只支持单 token 增量解码")

        # 1. 投影并拆头: Q/K/V 都是 (B, H, T, head_dim)
        q = self._split_heads(self.q_proj(x))
        k = self._split_heads(self.k_proj(x))
        v = self._split_heads(self.v_proj(x))

        # 2. QK-Norm: 逐 token、逐头地归一化 head_dim 维向量
        q = self.q_norm(q)
        k = self.k_norm(k)

        # 3. RoPE: 只旋转 Q 与 K. 有缓存时, 新 token 的位置从缓存长度开始.
        offset = 0 if past is None else past[0].size(-2)
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        # 4. 拼接缓存的 K/V; 无缓存时 T 段内部用因果掩码.
        if past is not None:
            k = torch.cat([past[0], k], dim=-2)
            v = torch.cat([past[1], v], dim=-2)
        # 返回的缓存是拼接后的完整 K/V, 下一次继续在其后追加.
        present = (k, v)

        # 5. 因果注意力. 训练时 dropout 为 0 (设计说明 3.1 节未列 dropout, 默认关闭).
        #    带缓存时新 token 位于末尾, 可看到全部已缓存位置, 因此不施加掩码.
        if reference:
            out = reference_attention(q, k, v, is_causal=past is None)
        else:
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=past is None,
            )

        # 6. 合并头并做输出投影
        out = out.transpose(1, 2).reshape(batch, seq_len, self.d_model)
        out = self.o_proj(out)
        return (out, present) if use_cache else out
