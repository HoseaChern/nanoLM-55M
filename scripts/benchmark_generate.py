"""推理基准: 对比 KV cache 与整段重算.

指标为每秒生成 token 数, 只统计解码阶段(首次 prefill 计入但占比很小).
两种实现使用同一模型、同一 prompt 与同一采样参数; 采样本身有随机性, 因此
计时前固定种子, 不对生成内容做比较.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

from nanolm.eval.loader import load_model, resolve_checkpoint
from nanolm.eval.sample import encode, generate
from nanolm.models.gpt import ModelConfig


def time_generate(model, tokenizer, prompt_ids, args, device, use_cache: bool) -> float:
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    generate(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        context_length=args.context_length,
        device=device,
        use_cache=use_cache,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter() - started


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KV cache 推理基准")
    parser.add_argument("--ckpt", default="latest")
    parser.add_argument("--out-dir", type=Path, default=Path("out"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/tokenizer/tokenizer.json"))
    parser.add_argument("--prompt", default="中国的首都是")
    parser.add_argument("--prompt-repeats", type=int, default=1, help="重复 prompt 以拉长上下文")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ModelConfig.from_yaml(args.model_config)
    args.context_length = config.context_length
    checkpoint = resolve_checkpoint(args.ckpt, args.out_dir)
    model, meta = load_model(checkpoint, config, device)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    prompt_text = args.prompt * args.prompt_repeats
    prompt_ids = encode(tokenizer, prompt_text)
    print(f"prompt token 数 {len(prompt_ids)}")

    results = {}
    for use_cache in (True, False):
        # 预热一次, 避免首次分配与内核选择计入
        time_generate(model, tokenizer, prompt_ids, args, device, use_cache)
        times = [time_generate(model, tokenizer, prompt_ids, args, device, use_cache) for _ in range(args.repeats)]
        best = min(times)
        results["cache" if use_cache else "recompute"] = {
            "seconds": best,
            "tokens_per_s": args.max_new_tokens / best,
        }

    speedup = results["recompute"]["seconds"] / results["cache"]["seconds"]
    payload = {
        "checkpoint": str(checkpoint),
        "global_step": meta["global_step"],
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "repeats": args.repeats,
        "device": str(device),
        **results,
        "speedup": speedup,
    }

    print(f"检查点 {checkpoint} (step {meta['global_step']})")
    print(f"生成 {args.max_new_tokens} token, 取 {args.repeats} 次最小值")
    for name in ("cache", "recompute"):
        item = results[name]
        print(f"  {name:<10} {item['seconds']:.3f} s  {item['tokens_per_s']:.1f} tok/s")
    print(f"  加速比     {speedup:.2f}x")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"结果已写入 {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
