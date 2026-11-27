"""命令行入口: 用检查点生成样例.

样例用于设计说明 10 节的"生成样例"观察量: 固定 prompt, 比较不同训练阶段的
输出是否从重复字符过渡到局部词组.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import torch
from tokenizers import Tokenizer

from nanolm.eval.loader import load_model, resolve_checkpoint
from nanolm.eval.sample import decode, encode, generate
from nanolm.models.gpt import ModelConfig

DEFAULT_PROMPTS = [
    "中国的首都是",
    "人工智能的发展",
    "Once upon a time,",
    "The meaning of life is",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="用检查点生成样例")
    parser.add_argument("--ckpt", default="latest", help="检查点路径或 latest")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--no-cache", action="store_true", help="每步重算整段, 用于与 KV cache 对照")
    parser.add_argument("--prompts", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig.from_yaml(args.model_config)
    checkpoint = resolve_checkpoint(args.ckpt, args.out_dir)
    model, meta = load_model(checkpoint, config, device)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    eos_id = tokenizer.token_to_id("</s>")
    prompts = args.prompts or DEFAULT_PROMPTS
    torch.manual_seed(args.seed)

    lines = [
        f"# 生成样例 (step {meta['global_step']})",
        "",
        f"- 检查点: `{checkpoint}`",
        f"- 解码: temperature={args.temperature}, top_k={args.top_k}, max_new_tokens={args.max_new_tokens}",
        f"- 日期: {date.today().isoformat()}",
        "",
    ]

    for prompt in prompts:
        prompt_ids = encode(tokenizer, prompt)
        output_ids = generate(
            model,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            context_length=config.context_length,
            device=device,
            eos_id=eos_id,
            use_cache=not args.no_cache,
        )
        completion = decode(tokenizer, output_ids[len(prompt_ids) :])
        print(f"\n[prompt] {prompt}\n[output] {completion}")
        lines += [f"## {prompt}", "", "```text", completion.strip(), "```", ""]

    out_path = args.out or Path("experiments/run") / f"samples-{date.today().isoformat()}.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n样例已写入 {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
