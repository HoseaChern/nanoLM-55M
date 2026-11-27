"""自回归采样.

解码规则 (设计说明 10 节):
    给定前缀 $x_{<t}$, 模型输出 $p(\\cdot | x_{<t})$. 采样时先用温度缩放
    logits, 再保留概率最高的 k 个候选, 最后按归一化概率抽样:

        p_i = softmax(z_i / T),  i in TopK(z)

    temperature 越低越接近贪心; top_k 限制候选, 避免从长尾取到明显不合理的词.

默认使用 KV 缓存: 首次前向 prompt 后只送入新 token, 历史 K/V 复用; 传入
use_cache=False 时每步重新前向整个窗口, 作为等价性对照. 两条路径的 logits
在相同前缀上一致, 由 tests/test_cache.py 验证.
"""

from __future__ import annotations

import re

import torch
from torch import nn

# 分词器的字节回退 token 形如 <0x0A>; 解码后需要还原为字节再按 UTF-8 解释
_BYTE_TOKEN = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def encode(tokenizer: object, text: str) -> list[int]:
    """把文本编码为 token id 列表."""
    return tokenizer.encode(text, add_special_tokens=False).ids


def decode(tokenizer: object, ids: list[int]) -> str:
    """把 id 解码为文本.

    该分词器的 tokenizer.json 没有配置 decoder, 需要两步还原:
        1. `▁` 是空格占位符, 替换为空格;
        2. `<0x0A>` 等字节回退 token 还原为字节, 再整体按 UTF-8 解码.
    这些处理只影响阅读, 不改变训练数据.
    """
    text = tokenizer.decode(ids, skip_special_tokens=True).replace("▁", " ")
    if "<0x" not in text:
        return text

    raw = bytearray()
    for part in re.split(r"(<0x[0-9A-Fa-f]{2}>)", text):
        match = _BYTE_TOKEN.fullmatch(part)
        if match:
            raw.append(int(match.group(1), 16))
        else:
            raw += part.encode("utf-8")
    return raw.decode("utf-8", errors="replace")


@torch.no_grad()
def generate(
    model: nn.Module,
    prompt_ids: list[int],
    *,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    context_length: int,
    device: torch.device,
    eos_id: int | None = None,
    use_cache: bool = True,
) -> list[int]:
    """从 prompt_ids 出发采样, 返回完整序列(含前缀).

    use_cache=True 时只把新 token 送入模型, 历史 K/V 复用; False 时每个
    新 token 都重新前向整段窗口, 用于对照.
    """
    model.eval()
    ids = list(prompt_ids)
    caches = None

    if use_cache:
        window = ids[-context_length:]
        logits, caches = model.forward_cached(torch.tensor([window], dtype=torch.long, device=device))
    else:
        logits = None

    for _ in range(max_new_tokens):
        if not use_cache:
            window = ids[-context_length:]
            logits, _ = model(torch.tensor([window], dtype=torch.long, device=device))

        next_logits = logits[0, -1].float()

        if temperature <= 0:
            next_id = int(torch.argmax(next_logits))
        else:
            scaled = next_logits / temperature
            if top_k > 0:
                k = min(top_k, scaled.numel())
                threshold = torch.topk(scaled, k).values[-1]
                scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
            probabilities = torch.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(probabilities, num_samples=1))

        ids.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break

        if use_cache:
            logits, caches = model.forward_cached(
                torch.tensor([[next_id]], dtype=torch.long, device=device),
                past=caches,
            )

    return ids
