---
license: apache-2.0
language:
  - zh
library_name: pytorch
tags:
  - text-generation
  - causal-lm
  - from-scratch
  - gpt
  - chinese
metrics:
  - bits-per-token
  - accuracy
  - f1
---

# nanoLM-55M

This is an educational reproduction project: a 55,326,720-parameter
decoder-only Chinese language model trained from scratch on a single RTX 4060
Laptop (8 GB). The goal is to understand and verify the full pipeline under a
realistic budget, not to propose a new architecture. This repository contains
the final pretrained weights after 1.50 B tokens (step 15,274).

The implementation, experiment logs, and report are kept in the
[GitHub repository](https://github.com/HoseaChern/nanoLM-55M); the report is
also available as
[report.pdf](https://github.com/HoseaChern/nanoLM-55M/blob/main/docs/report/report.pdf).

## Model description

| Item | Value |
| --- | --- |
| Parameters | 55,326,720 (tied embeddings) |
| Layers / width | 12 / 512 |
| Heads / head dim | 8 / 64 |
| FFN | SwiGLU, hidden 1408 |
| Context | 1024 tokens |
| Vocabulary | 32,768 (SentencePiece BPE) |
| Normalization | Pre-LN RMSNorm |
| Position | RoPE, base 10000 |
| Attention | causal SDPA with QK-Norm |
| Precision | fp32 weights; bf16 used during training |

## Training

| Item | Value |
| --- | --- |
| Corpus | tinybrain dataset (nano split, ModelScope), 986.7 M train tokens |
| Tokens seen | 1.50 B (15,274 steps) |
| Effective batch | 98,208 tokens/step |
| Optimizer | AdamW, betas (0.9, 0.95), weight decay 0.1 |
| Schedule | WSD, peak lr 1e-3, 300-step warmup, 20% decay |
| Hardware | RTX 4060 Laptop, 8 GB, 15.04 h |
| Throughput | 50.6 K tok/s with `torch.compile` |

## Evaluation

| Metric | Value |
| --- | --- |
| Validation loss | 2.9349 nats/token |
| Bits per token | 4.2342 |
| Corpus unigram entropy $H_1$ | 11.8063 bit/token |
| THUCNews 14-class macro-F1 (full fine-tune) | 0.9381 ± 0.0009 |
| ChnSentiCorp macro-F1 (full fine-tune) | 0.9150 ± 0.0071 |

Classification numbers are means over three seeds; see the report for random
initialization, linear probe and LoRA baselines.

## Usage

The architecture is implemented in the accompanying repository; install its
environment first:

```bash
git clone https://github.com/HoseaChern/nanoLM-55M
cd nanoLM-55M
uv sync
```

Load the weights (download this repository, then point `local_dir` to it):

```python
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from nanolm.eval.sample import decode, encode, generate
from nanolm.models.gpt import GPT, ModelConfig

local_dir = "hf-nanolm-55m"
config = ModelConfig.from_yaml(f"{local_dir}/config.yaml")
model = GPT(config)
model.load_state_dict(load_file(f"{local_dir}/model.safetensors"), strict=False)
model.eval()

tokenizer = Tokenizer.from_file(f"{local_dir}/tokenizer.json")
prompt = encode(tokenizer, "中国的首都是")
ids = generate(
    model,
    prompt,
    max_new_tokens=32,
    temperature=0.8,
    top_k=50,
    context_length=config.context_length,
    device=torch.device("cpu"),
)
print(decode(tokenizer, ids))
```

The checkpoint ties the input embedding and the output projection, so only
`token_embedding.weight` is stored; `strict=False` ignores the absent
`lm_head.weight`, and the two parameters remain tied after loading. For GPU
inference, call `model.to("cuda").to(torch.bfloat16)` after loading. The
sampler uses a KV cache by default.

## Limitations

- 55 M parameters and 1.5 B tokens support only local fluency; expect topic
  drift and repetition in long generations.
- Context length is fixed at 1024; length extrapolation is not validated.
- The tokenizer and corpus are Chinese-first; English quality is incidental.
- Classification tasks used in the report are relatively easy, so transfer
  gains should not be generalized to harder tasks.

## Citation

If you use the code or weights, please cite both artifacts:

```bibtex
@misc{nanolm55m2026,
  title        = {nanoLM-55M: A 55M-Parameter Chinese GPT Trained from Scratch
                  on a Single 8 GB GPU},
  author       = {HoseaChern},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/HoseaChern/nanoLM-55M},
  note         = {Model weights: \url{https://huggingface.co/HoseaChern/nanoLM-55M}}
}
```

## License

Apache-2.0, Copyright 2026 HoseaChern. The pretraining corpus (tinybrain
dataset) and the downstream classification datasets retain their original
licenses.
