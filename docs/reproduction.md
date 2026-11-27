# 复现步骤

本文是命令的唯一来源. 每节给出目的、命令、产物与验收; 设计依据见
[design.md](design.md), 实测数值见 [experiments.md](experiments.md). 代码注释
中的"复现步骤 §N"指向本文对应的节号.

## 0. 环境与约定

工作区根目录 `/home/changli/Documents/Python_project` 是一个 uv 工程, 已包含
`pyproject.toml`、`uv.lock` 与 `.venv`; 本项目不建立独立环境.

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 可见 7.66 GiB |
| Python | 3.12 |
| torch | 2.11.0+cu128 |
| CUDA | 12.8 |

首次使用或依赖变化后, 在根目录执行:

```bash
cd /home/changli/Documents/Python_project
uv sync
```

约定:

1. 所有命令在 `DeepLearning/Transformer/` 下执行; `python -m` 把当前目录加入
   `sys.path`, 因此 `src` 可被导入.
2. `uv run --project ../..` 指定根工程, 不创建第二个环境.
3. 若 shell 已 source ROS 2, pytest 会加载其插件并因缺少 `lark` 失败; 测试
   命令前加 `PYTHONPATH=`.

环境自检:

```bash
cd /home/changli/Documents/Python_project/DeepLearning/Transformer
uv run --project ../.. python -m scripts.env_check
```

验收: 五项检查(设备可用、CUDA 版本非空、计算能力 ≥ 8.0、bf16 可用、可见显存
≥ 7 GiB)全部为 OK.

## 1. M0 参数与算力标定

目的: 用两条独立路径核对参数量, 并实测 bf16 峰值算力.

```bash
uv run --project ../.. python -m tools.count_params --verify-vertex
uv run --project ../.. python -m tools.bench_peak --out experiments/run/m0.json
```

`--detail` 逐模块打印参数清单; `--out` 写入 JSON. `bench_peak` 的 `--size`、
`--reps`、`--warmup` 默认 4096、20、200; 预热次数低于 200 时 GPU 尚未升频,
测得的峰值会被低估.

产物: `experiments/run/m0.json`.

验收:

1. `count_params` 输出 55,326,720, 且公开基线复算为 33,924,224;
2. 峰值算力 28 TFLOPS 量级, 计划有效算力对应的 MFU 落在 [0.15, 0.50].

## 2. M1 数据管线

目的: 从 nano parquet 生成训练/验证 token 流、块序置换与统计.

下载分词器与数据(GitHub 直连不通时用 jsDelivr 镜像; 数据集通过项目环境临时
加载 modelscope):

```bash
mkdir -p data/tokenizer
curl -L -o data/tokenizer/tokenizer.json \
    https://cdn.jsdelivr.net/gh/logitcai/tinybrain@main/tokenizer/tokenizer.json

uv run --project ../.. --with modelscope modelscope download \
    --dataset caiwangzsnm/tinybrain-dataset pretrain_nano.parquet --local_dir data
```

先用 5000 篇冒烟, 再全量构建:

```bash
uv run --project ../.. python -m scripts.prepare \
    --parquet data/pretrain_nano.parquet \
    --tokenizer data/tokenizer/tokenizer.json \
    --out data/tokens_smoke --limit 5000

uv run --project ../.. python -m scripts.prepare \
    --parquet data/pretrain_nano.parquet \
    --tokenizer data/tokenizer/tokenizer.json \
    --out data/tokens
```

产物: `data/tokens/{train.bin, val.bin, block_order.npy, stats.json}`,
`data/raw/MANIFEST.json`.

验收:

```bash
PYTHONPATH= uv run --project ../.. pytest tests/test_data.py -q
```

测试重新读入 `stats.json` 与两个 memmap 并核对四条记账恒等式; 验证集占比为
$1\%\pm0.1\%$.

## 3. M2 模型模块与测试

目的: 验证形状、因果性、RoPE 相对性与参数量.

```bash
PYTHONPATH= uv run --project ../.. pytest tests -q
uv run --project ../.. python -m tools.count_params
```

验收: 63 项测试通过(含分类与 LoRA), 参数量为 55,326,720.

## 4. M3 训练循环与续训

目的: 验证 50 步逐位恢复, 并用真实模型复核预算.

```bash
# 50 步冒烟
uv run --project ../.. python -m scripts.train \
    --max-steps 50 --out out/m3_smoke --checkpoint-every 1000

# 逐位续训测试
PYTHONPATH= uv run --project ../.. pytest tests/test_checkpoint.py -q

# 200 步预算复核与汇总
uv run --project ../.. python -m scripts.train \
    --max-steps 200 --out out/m3 --checkpoint-every 1000 --log-every 50
uv run --project ../.. python -m tools.summarize_run \
    --log out/m3/log.jsonl --out experiments/run/m3.json --skip 20
```

验收: 参数与 Adam 状态逐位一致; step time 与预算相差小于 20%; 峰值显存
小于 6.5 GB.

## 5. M4 学习率校准与预训练

目的: 确定峰值学习率, 完成 1.50 B token 预训练.

校准(三组各 300 步, 约 1 h):

```bash
uv run --project ../.. python -m scripts.lr_sweep --steps 300
```

结果写入 `experiments/run/lr_sweep.json`; 选定的峰值学习率写入
`configs/train_wsd.yaml`.

三个夜间会话, 每夜退到 250 的倍数; 训练正常结束后可自动汇总与关机:

```bash
# 第 1 夜: 0 -> 6000
uv run --project ../.. python -m scripts.train \
    --max-steps 6000 --checkpoint-every 250 --log-every 200 --eval-every 2000 \
    2>&1 | tee experiments/run/run_$(date +%Y%m%d_%H%M).log

# 第 2 夜: 6000 -> 12000
uv run --project ../.. python -m scripts.train \
    --max-steps 12000 --resume latest \
    --checkpoint-every 250 --log-every 200 --eval-every 2000 \
    2>&1 | tee experiments/run/run_$(date +%Y%m%d_%H%M).log

# 第 3 夜: 12000 -> 15274; 第 15274 步不是 250 的倍数, 退出时补存检查点
uv run --project ../.. python -m scripts.train \
    --max-steps 15274 --resume latest \
    --checkpoint-every 250 --log-every 200 --eval-every 2000 \
    2>&1 | tee experiments/run/run_$(date +%Y%m%d_%H%M).log
```

只收集数据不关机用 `--collect`; 无人值守时用 `--shutdown`(隐含 `--collect`),
训练正常结束且到达目标步数时先汇总、再追加每夜记录、最后倒计时关机. 演练时
设置 `SHUTDOWN_DRY_RUN=1`.

训练结束后评估最终检查点并生成样例:

```bash
uv run --project ../.. python -m scripts.evaluate \
    --ckpt latest --out experiments/run/eval_final.json

uv run --project ../.. python -m scripts.sample \
    --ckpt latest --out experiments/run/samples-$(date +%Y-%m-%d).md

uv run --project ../.. python -m tools.nightly_report \
    --log out/log.jsonl --from-step 12001 --to-step 15274 --append
```

产物: `out/ckpt_0015274.pt`, `out/log.jsonl`, `experiments/logs/nightly.md`.

验收: 验证损失比 $H_1$ 低至少 0.5 bit/token; 每夜恢复后前 20 步与上一夜末
20 步的平均损失相差小于 0.02; 生成样例从重复字符过渡到局部词组.

## 6. M5 提速对照

目的: 比较 eager 与 `torch.compile` 的吞吐与显存.

```bash
uv run --project ../.. python -m scripts.train \
    --max-steps 500 --checkpoint-every 1000 --log-every 50 --out out/speed_eager
uv run --project ../.. python -m scripts.train \
    --max-steps 500 --checkpoint-every 1000 --log-every 50 --out out/speed_compile --compile

uv run --project ../.. python -m tools.summarize_run \
    --log out/speed_eager/log.jsonl --skip 20 --out experiments/speed/eager.json
uv run --project ../.. python -m tools.summarize_run \
    --log out/speed_compile/log.jsonl --skip 20 --out experiments/speed/compile.json

uv run --project ../.. python -m scripts.profile_step \
    --out experiments/run/profile.json
```

两组从头开始、种子相同, 因此吞吐可比; 500 步的吞吐与权重数值无关.

验收: step time 降低 ≥ 5% 且峰值显存 ≤ 6.5 GB 时启用编译; 逐组件计时给出
输出层与注意力、前馈的占比.

## 7. M6 分类微调

### 7.1 主任务 THUCNews

```bash
# 下载 5 个分片(约 1.34 GB). 单连接会被中途断开, 因此并行 + 断点续传
mkdir -p data/cls/raw
for i in 0 1 2 3 4; do
  ( url="https://hf-mirror.com/datasets/SirlyDreamer/THUCNews/resolve/refs%2Fconvert%2Fparquet/default/train/000$i.parquet"
    until curl -sS -L --retry 5 -C - -o data/cls/raw/train_000$i.parquet "$url"; do sleep 2; done ) &
done
wait

uv run --project ../.. python -m scripts.prepare_cls --source thucnews \
    --raw-dir data/cls/raw --out data/cls_thucnews \
    --train 400 --val 120 --test 120 --max-len 512

for variant in full probe random; do
  for seed in 0 1 2; do
    uv run --project ../.. python -m scripts.finetune_cls --variant $variant \
        --seed $seed --data data/cls_thucnews \
        --out experiments/run/cls_thuc_${variant}_s${seed}.json
  done
done

for seed in 0 1 2; do
  uv run --project ../.. python -m scripts.finetune_lora --seed $seed \
      --data data/cls_thucnews --out experiments/run/cls_thuc_lora_s${seed}.json
done

uv run --project ../.. python -m tools.aggregate_cls \
    --pattern "experiments/run/cls_thuc_*.json" \
    --out experiments/run/m6_thucnews_summary.json
```

### 7.2 对照任务 ChnSentiCorp

```bash
mkdir -p data/cls_senti/raw
for split in train validation test; do
  curl -L --retry 3 -o data/cls_senti/raw/$split.parquet \
    "https://huggingface.co/datasets/lansinuote/ChnSentiCorp/resolve/refs%2Fconvert%2Fparquet/default/$split/0000.parquet"
done

uv run --project ../.. python -m scripts.prepare_cls --source chnsenticorp \
    --raw-dir data/cls_senti/raw --out data/cls_senti \
    --train 2000 --val 600 --test 600 --max-len 128
```

基线与 LoRA 的命令与 7.1 相同, 只需把 `--data` 换成 `data/cls_senti`, 输出
前缀换成 `cls_senti_`; 汇总用
`--pattern "experiments/run/cls_senti_*.json"`.

验收: 全参微调的 macro-F1 高于随机初始化基线, 且差距大于两者标准差的较大者;
测试集只评估一次.

## 8. 交付前检查

```bash
uv run ruff format --check DeepLearning/Transformer
uv run ruff check DeepLearning/Transformer
PYTHONPATH= uv run --project ../.. pytest tests -q
markdownlint-cli2 DeepLearning/Transformer/README.md DeepLearning/Transformer/README_EN.md \
    DeepLearning/Transformer/docs/*.md
```

预期: 格式化无差异, lint 无告警, 63 项测试通过, Markdown 0 报错.
