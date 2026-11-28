# A 55 M Chinese GPT: From-Scratch Implementation and Educational Reproduction

## Scope

This is an educational reproduction project. Its purpose is not to propose a
new architecture or to reach state-of-the-art numbers, but to carry out the
complete pipeline of training a Chinese GPT from scratch within a realistic
budget and to check every design choice against measurements.

- Resources: one RTX 4060 Laptop GPU (8 GB), about 15 hours of training, a
  public 0.99 B-token Chinese corpus, and no extra compute or annotation.
- Work: a 55,326,720-parameter decoder-only model trained on 1.50 B tokens,
  with resumable training, fine-tuning on two Chinese classification tasks,
  KV-cache inference, and architecture ablations.
- Artifacts: reproducible code and configs, per-milestone raw logs, 75 unit
  tests, eight figures generated from checkpoints, and a full report.

Code, weights, and the report are published on
[GitHub](https://github.com/HoseaChern/nanoLM-55M),
[Hugging Face](https://huggingface.co/HoseaChern/nanoLM-55M), and
[report.pdf](docs/report/report.pdf) under Apache-2.0.

## Key results

| Item                     | Result                                                            |
| ------------------------ | ----------------------------------------------------------------- |
| Parameters               | 55,326,720 (d=512, 12 layers, 8 heads, context 1024, vocab 32768) |
| Pretraining              | 1.50 B tokens, 15,274 steps, 15.04 h, 27.7 K tok/s                |
| Validation loss          | 2.9349 nats/token = 4.2342 bit/token (corpus $H_1$ = 11.8063)     |
| Compilation speedup      | 1.82x throughput, peak memory 6.16 → 3.93 GB                      |
| Inference cache          | 3.37x with KV cache (600-token context)                           |
| THUCNews (14 classes)    | full fine-tuning macro-F1 0.9381 ± 0.0009                         |
| ChnSentiCorp (2 classes) | full fine-tuning macro-F1 0.9150 ± 0.0071                         |

## Five-minute check

Run `uv sync` once at the repository root, then:

```bash
uv run python -m scripts.env_check
uv run python -m tools.count_params --verify-vertex
PYTHONPATH= uv run pytest tests -q
```

Expected: five environment checks pass; 55,326,720 parameters and the public
baseline 33,924,224 both reproduce; 75 tests pass. The full pipeline is in
`docs/reproduction.md` (Chinese).

## Environment

| Item     | Value                                                               |
| -------- | ------------------------------------------------------------------- |
| GPU      | NVIDIA GeForce RTX 4060 Laptop, 7.66 GiB visible                    |
| Software | Python 3.12, torch 2.11.0+cu128, CUDA 12.8                          |
| Project  | Standalone uv project; runtime dependencies are in `pyproject.toml` |

## Layout

```plaintext
nanoLM-55M/
├── pyproject.toml  dependencies and tooling
├── LICENSE         Apache-2.0
├── configs/        model, pretraining, and fine-tuning configs
├── nanolm/         data / models / train / eval
├── scripts/        command-line entry points
├── tools/          parameter count, benchmarks, summaries
├── tests/          75 unit tests
├── experiments/    run (mutable) / logs (read-only archive)
├── data/           raw data and token blocks (not versioned)
└── out/            checkpoints and logs (not versioned)
```

## Documentation

| Document                                           | Content                                              |
| -------------------------------------------------- | ---------------------------------------------------- |
| [docs/index.md](docs/index.md)                     | Reading guide and document dependencies              |
| [docs/design.md](docs/design.md)                   | Assumptions, formulas, architecture, training design |
| [docs/reproduction.md](docs/reproduction.md)       | Stage-by-stage commands and acceptance               |
| [docs/experiments.md](docs/experiments.md)         | Measured M0–M9 records and criteria                  |
| [docs/report/report.pdf](docs/report/report.pdf)   | Full report (PDF)                                    |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Environment and runtime issues                       |
| [docs/references.md](docs/references.md)           | References                                           |
| [README.md](README.md)                             | Chinese version of this file                         |

## Data and licenses

| Data                                   | Use                             | Source                                     |
| -------------------------------------- | ------------------------------- | ------------------------------------------ |
| tinybrain dataset nano (0.99 B tokens) | pretraining                     | ModelScope `caiwangzsnm/tinybrain-dataset` |
| THUCNews                               | 14-class news topic fine-tuning | Hugging Face `SirlyDreamer/THUCNews`       |
| ChnSentiCorp                           | binary sentiment fine-tuning    | Hugging Face `lansinuote/ChnSentiCorp`     |

Data and checkpoints are not versioned. The final pretraining checkpoint is
`out/ckpt_0015274.pt` (885 MB) and can be regenerated.

## License

Code is released under the Apache-2.0 license; see `LICENSE`. Data and
checkpoints are not part of this repository; see the data sources above.
