"""自回归采样.

解码规则 (计划书 8.1 节):
    给定前缀 $x_{<t}$, 模型输出 $p(\\cdot | x_{<t})$. 采样时先用温度缩放
    logits, 再保留概率最高的 k 个候选, 最后按归一化概率抽样:

        p_i = softmax(z_i / T),  i in TopK(z)

    temperature 越低越接近贪心; top_k 限制候选, 避免从长尾取到明显不合理的词.

本实现不使用 KV 缓存: 每次重新前向整个窗口. 在 55 M 参数、长度 1024 的规模
下, 生成数十个 token 的开销可以接受, 换来的是与训练完全相同的代码路径.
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
) -> list[int]:
    """从 prompt_ids 出发采样, 返回完整序列(含前缀)."""
    model.eval()
    ids = list(prompt_ids)

    for _ in range(max_new_tokens):
        window = ids[-context_length:]
        inputs = torch.tensor([window], dtype=torch.long, device=device)
        logits, _ = model(inputs)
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

    return ids
