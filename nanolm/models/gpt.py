"""完整 GPT 模型: 嵌入 -> N x DecoderBlock -> 末端 RMSNorm -> lm_head.

参数量 (设计说明 3.9 节):

    N = V d + L (2 d^2 + 2 d H_kv d_h + 3 d d_ff + 2d + 2 d_h) + d

在 3.1 节的配置 (V=32768, d=512, L=12, d_ff=1408) 下:

    N = 16,777,216 + 38,548,992 + 512 = 55,326,720.

布局说明:
    nanolm/models/ 下的文件按依赖方向自底向上: norm -> rope -> attention -> ffn
    -> block -> gpt. 本文件只负责把块堆叠起来, 不包含任何子层公式, 因此
    "改一个公式只需改一个文件" 成立.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml
from torch import nn

from nanolm.models.block import DecoderBlock
from nanolm.models.norm import RMSNorm

# 初始化尺度, 与公开基线 [1] 的 initializer_range 一致 (设计说明 3.8 节)
INIT_STD = 0.02


@dataclass(frozen=True)
class ModelConfig:
    """模型结构配置, 字段与 configs/model_55m.yaml 一一对应."""

    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    ffn_hidden: int
    context_length: int = 1024
    rope_base: float = 10000.0
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model={self.d_model} 不能被 n_heads={self.n_heads} 整除")
        if self.vocab_size <= 0 or self.n_layers <= 0:
            raise ValueError("vocab_size 与 n_layers 必须为正")

    @classmethod
    def from_yaml(cls, path: Path) -> ModelConfig:
        """从 YAML 读取配置.

        未知字段直接报错而不是忽略: 配置里多写的键通常是改名或笔误,
        静默忽略会让实际模型与读者预期不一致.
        """
        with path.open(encoding="utf-8") as handle:
            data = yaml.safe_load(handle)

        known = {field.name for field in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{path} 含未知字段: {sorted(unknown)}")
        return cls(**data)


class GPT(nn.Module):
    """Decoder-only 语言模型."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    d_model=config.d_model,
                    n_heads=config.n_heads,
                    ffn_hidden=config.ffn_hidden,
                    context_length=config.context_length,
                    rope_base=config.rope_base,
                    rms_norm_eps=config.rms_norm_eps,
                )
                for _ in range(config.n_layers)
            ]
        )
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # 初始化顺序: 先初始化所有线性层与嵌入, 再绑定权重. 若先绑定, 同一张
        # 量会被初始化两次; 虽然结果分布相同, 但读者难以判断参数被改写过几次.
        self.apply(self._init_weights)
        if config.tie_embeddings:
            # 绑定后 lm_head 不再单独占用参数, 参数量与 3.2 节的公式一致.
            self.lm_head.weight = self.token_embedding.weight

        self._scale_residual_projections()

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        """线性层与嵌入取 N(0, 0.02), 与公开基线 [1] 的 initializer_range 一致.

        RMSNorm 的 gamma 由模块自身初始化为一, 不在此处理.
        """
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=INIT_STD)

    def _scale_residual_projections(self) -> None:
        """把残差分支的输出投影乘 $1/\\sqrt{2L}$.

        依据 (设计说明 3.8 节): 残差流方差随层数线性增长, 每个分支都向同一
        方向累加 $L$ 次; 乘 $1/\\sqrt{2L}$ 后, 每层主分支 (注意力与前馈) 的
        贡献方差大致相等, 初始激活的均方值不随深度单调增长.

        该系数是经验选择, 不是理论必然; 单元测试只检查"不随深度爆炸".
        """
        scale = 1.0 / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            block.attn.o_proj.weight.data.mul_(scale)
            block.ffn.down_proj.weight.data.mul_(scale)

    def hidden_states(self, input_ids: torch.Tensor) -> torch.Tensor:
        """返回末端 RMSNorm 之后的隐藏状态, 形状 (B, T, d_model).

        分类微调需要这个表示而不是词表 logits, 因此单独暴露一个方法; 语言模型
        的前向只是在它之上再乘 lm_head.
        """
        x = self.token_embedding(input_ids)
        for block in self.blocks:
            x = block(x)
        return self.final_norm(x)

    def forward_cached(
        self,
        input_ids: torch.Tensor,
        past: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """带 KV cache 的增量前向.

        参数:
            input_ids: (B, T). 首次调用为新 prompt, 之后每次只传新 token(T=1).
            past: 每层一份 (k, v) 缓存; 首次调用为 None.

        返回:
            logits: (B, T, vocab_size)
            新的缓存列表, 长度等于层数.

        缓存只保存注意力中的 K/V, 不保存隐藏状态; 位置偏移由 RoPE 的
        offset 参数给出, 因此新 token 的旋转位置等于已缓存长度.
        """
        batch, seq_len = input_ids.shape
        if seq_len > self.config.context_length:
            raise ValueError(f"序列长度 {seq_len} 超过 context_length={self.config.context_length}")

        caches = past if past is not None else [None] * len(self.blocks)
        if len(caches) != len(self.blocks):
            raise ValueError(f"缓存层数 {len(caches)} 与模型层数 {len(self.blocks)} 不一致")

        cached_len = 0 if caches[0] is None else caches[0][0].size(-2)
        if cached_len + seq_len > self.config.context_length:
            raise ValueError("缓存长度加新 token 超过 context_length")

        x = self.token_embedding(input_ids)
        presents: list[tuple[torch.Tensor, torch.Tensor]] = []
        for block, cache in zip(self.blocks, caches, strict=True):
            x, present = block(x, past=cache, use_cache=True)
            presents.append(present)
        x = self.final_norm(x)
        return self.lm_head(x), presents

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """参数:
            input_ids: (B, T) 的 int64 token 编号
            targets:   可选, (B, T) 的下一个 token. 给出时同时返回标量 loss.

        返回:
            logits: (B, T, vocab_size)
            loss:   交叉熵, 按 token 平均; 未给 targets 时为 None
        """
        hidden = self.hidden_states(input_ids)
        logits = self.lm_head(hidden)

        loss = None
        if targets is not None:
            # 交叉熵在 (B*T, V) 上按 token 平均, 与设计说明 6 节的验收一致
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
