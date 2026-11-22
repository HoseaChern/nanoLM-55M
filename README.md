# Transformer: 55 M 参数 GPT 从零实现

本目录是在单张 RTX 4060 Laptop(8 GB)上从零实现并训练一个 55 M 参数
Decoder-only 语言模型的完整工程. `Plan.md` 是设计与验收依据, 本文件是
**操作手册**: 每个阶段给出工作目录、命令、目的、预期输出与判读方法.

当前进度:

| 阶段 | 内容               | 状态   | 完成日期   |
| ---- | ------------------ | ------ | ---------- |
| M0   | 环境与预算标定     | 已完成 | 2026-11-19 |
| M1   | 数据管线           | 已完成 | 2026-11-19 |
| M2   | 模型模块与单元测试 | 已完成 | 2026-11-19 |
| M3   | 训练循环与逐位续训 | 已完成 | 2026-11-19 |
| M4   | 学习率校准与预训练 | 已完成 | 2026-11-21 |
| M5   | 提速对照           | 已完成 | 2026-11-21 |
| M6   | 分类微调           | 已完成 | 2026-11-21 |
| M7   | 报告               | 未开始 | -          |

维护约定: 每完成一个里程碑, 把上表的状态与日期改掉, 在该阶段小节末尾追加
实测输出与偏差说明. 未完成阶段的命令标注为"待实现", 不要按未标注的命令
判断工程已可用.

## 目录

<!-- omit in toc -->

- [Transformer: 55 M 参数 GPT 从零实现](#transformer-55-m-参数-gpt-从零实现)
  - [目录](#目录)
  - [1. 项目概况](#1-项目概况)
  - [2. 环境与运行约定](#2-环境与运行约定)
  - [3. 三分钟自检](#3-三分钟自检)
  - [4. 分阶段执行手册](#4-分阶段执行手册)
    - [4.1 M0 环境与预算标定(已完成)](#41-m0-环境与预算标定已完成)
    - [4.2 M1 数据管线(已完成)](#42-m1-数据管线已完成)
    - [4.3 M2 模型模块与单元测试(已完成)](#43-m2-模型模块与单元测试已完成)
    - [4.4 M3 训练循环、逐位续训与预算复核(已完成)](#44-m3-训练循环逐位续训与预算复核已完成)
    - [4.5 M4 学习率校准与预训练(已完成)](#45-m4-学习率校准与预训练已完成)
    - [4.6 M5 提速对照(已完成)](#46-m5-提速对照已完成)
    - [4.7 M6 分类微调(已完成)](#47-m6-分类微调已完成)
    - [4.8 M7 报告(未开始)](#48-m7-报告未开始)
  - [5. 训练会话管理](#5-训练会话管理)
    - [5.1 一夜的规模](#51-一夜的规模)
    - [5.2 命令行参数](#52-命令行参数)
    - [5.3 训练结束后的自动收集与关机](#53-训练结束后的自动收集与关机)
    - [5.4 手动补记](#54-手动补记)
    - [5.5 暂停与恢复](#55-暂停与恢复)
    - [5.6 多夜排期示例(1.5 B token)](#56-多夜排期示例15-b-token)
    - [5.7 常见故障](#57-常见故障)
  - [6. 产物与记录文件](#6-产物与记录文件)
  - [7. 常见问题](#7-常见问题)
  - [8. 文档维护规则](#8-文档维护规则)

## 1. 项目概况

| 项目           | 取值                         | 依据                     |
| -------------- | ---------------------------- | ------------------------ |
| 参数量         | 55,326,720                   | `Plan.md` 3.2 节闭式公式 |
| 隐藏维 / 层数  | 512 / 12                     | 1.2 节显存与 FLOPs 预算  |
| 查询头 / KV 头 | 8 / 8(标准 MHA)              | 1.3 节                   |
| 前馈中间维     | 1408                         | 3.7 节 SwiGLU 等参数量点 |
| 上下文长度     | 1024                         | 3.1 节                   |
| 词表           | 32768(tinybrain BPE)         | 2.2 节                   |
| 有效 batch     | 98,304 token/步              | 4.1 节                   |
| 数据           | tinybrain nano, 0.99 B token | 2.1 节                   |

架构为 Pre-LN + RMSNorm + RoPE + QK-Norm + SwiGLU + 绑定嵌入, 与原始
Transformer 解码器的对应关系见 `Plan.md` 1.3 节.

## 2. 环境与运行约定

工作区根目录 `/home/changli/Documents/Python_project` 本身就是一个 uv 工程,
已包含 `pyproject.toml`、`uv.lock` 与 `.venv`, torch 按 cu128 安装.
**本目录不新建工程**: 没有 `pyproject.toml`, 也没有独立的虚拟环境.

首次使用(依赖改变时也要执行):

```bash
cd /home/changli/Documents/Python_project
uv sync
```

所有命令都在本目录下执行, 并用 `uv run --project ../..` 指定根工程:

```bash
cd /home/changli/Documents/Python_project/DeepLearning/Transformer
uv run --project ../.. python -m <模块> <参数>
```

四条约定:

1. 必须 `cd` 到本目录. `python -m` 把当前目录放进 `sys.path`, `src` 才能被
   当作包导入; 在仓库根目录直接运行脚本会报 `ModuleNotFoundError: src`.
2. `--project ../..` 让 uv 使用根 `.venv`, 不创建第二个环境.
3. 记录产物写在 `data/`、`out/`、`experiments/` 下. `data/`、`out/` 与
   `experiments/run/` 被 `.gitignore` 忽略; `experiments/logs/` 是只读归档,
   入库. 归档规则见第 8 节.
4. 若当前 shell 已 source ROS 2(本机 `PYTHONPATH` 含 `/opt/ros/jazzy`),
   pytest 会自动加载 ROS 的插件, 并因该环境缺少 `lark` 而报错. 跑测试时加
   `PYTHONPATH=` 前缀清空该变量:

   ```bash
   PYTHONPATH= uv run --project ../.. pytest tests -q
   ```

   训练与数据脚本不受影响, 不需要该前缀.

目录结构(详细版见 `Plan.md` 第 10 章):

```plaintext
Transformer/
├── Plan.md            设计与验收依据
├── README.md          本文件
├── configs/           模型与训练配置
├── src/               data / models / train / eval
├── scripts/           命令行入口, python -m scripts.<name>
├── tools/             参数计数与峰值算力标定
├── tests/             单元测试(随里程碑补充)
├── experiments/run/   可变输出: m0.json, m3.json, 训练日志(不入库)
├── experiments/logs/  只读归档: m0-2026-11-19.json, decisions.md
├── data/              不进版本控制
└── out/               不进版本控制
```

## 3. 三分钟自检

确认环境、参数量与算力三项基本事实:

```bash
cd /home/changli/Documents/Python_project/DeepLearning/Transformer

uv run --project ../.. python -m scripts.env_check
uv run --project ../.. python -m tools.count_params --verify-vertex
uv run --project ../.. python -m tools.bench_peak --out experiments/run/m0.json
```

三条命令分别回答: 能不能在本机训练、配置算出的参数量对不对、本机算力够不够
支撑计划中的时间预算. M0 的详细判读见 4.1 节.

## 4. 分阶段执行手册

每个小节固定四段: 目的、命令、预期输出、产物与失败处理. 未开始的阶段其脚本
尚未存在, 命令为设计稿, 不可执行.

### 4.1 M0 环境与预算标定(已完成)

**目的**: 把计划书中三个依赖硬件的量从假设变为实测, 避免在后面才发现
torch 是 CPU 版本、参数量算错或时间预算不可达.

**命令与预期输出**:

第一步, 环境自检:

```bash
uv run --project ../.. python -m scripts.env_check
```

```plaintext
设备信息:
  GPU                 NVIDIA GeForce RTX 4060 Laptop GPU
  torch               2.11.0+cu128
  CUDA runtime        12.8
  计算能力            8.9
  显存(空闲/总量)     7.16 / 7.66 GiB

检查项:
  [OK] torch.cuda.is_available()
  [OK] CUDA 版本号非空  (12.8)
  [OK] 计算能力 >= 8.0  (8.9)
  [OK] bf16 可用
  [OK] 可见显存 >= 7 GiB  (7.16 / 7.66 GiB)

结论: 环境满足 bf16 训练条件.
```

判读: 任一项为 `FAIL` 时脚本以非零状态退出, 先修环境, 不要继续.

第二步, 参数计数:

```bash
uv run --project ../.. python -m tools.count_params --verify-vertex
```

```plaintext
分量占比:
  embedding      16,777,216   30.32%
  attention      12,584,448   22.75%
  swiglu         25,952,256   46.91%
  norm               12,800    0.02%
  总计           55,326,720

结构: d_model=512, n_layers=12, n_heads=8, n_kv_heads=8, head_dim=64, ffn_hidden=1408
单层参数: 3,212,416

闭式公式: 55,326,720
参数清单: 55,326,720

[交叉验证] 公开基线: 公式 33,924,224 vs 实际 33,924,224 -> OK
```

判读: 脚本用两条独立路径算同一个数. "闭式公式"直接实现 `Plan.md` 3.2 节的
公式; "参数清单"逐模块列出每个权重张量的形状后求和. 两数不等说明配置或公式
之一写错, 脚本以非零状态退出. 最后一行用公开基线的实际参数量校验公式本身.
加 `--detail` 会逐模块打印参数清单, 用于与 M2 真实模型的 `named_parameters`
对照.

第三步, 峰值算力:

```bash
uv run --project ../.. python -m tools.bench_peak --out experiments/run/m0.json
```

```plaintext
矩阵乘: (4096, 4096) x (4096, 4096), bf16
迭代: 20 次, 预热 200 次
耗时中位数: 4.89 ms
峰值算力:   28.1 TFLOPS (最大 28.1)
显存峰值:   0.10 GiB

按计划书 1.1 的 P_eff = 1.27e13 FLOP/s 推算:
  参数量            55,326,720
  每 token FLOPs    4.0746e+08
  有效 batch        98,304 token/步
  预测 step time    3.15 s
  预测吞吐          31169 tok/s
  所需 MFU          0.45
  是否落在 [0.15, 0.5]: 是
```

判读: 峰值是"大矩阵乘的上界", 训练实际利用率只会更低. `所需 MFU` 等于
计划有效算力除以实测峰值, 它回答"计划中的 31 K tok/s 需要多高的利用率".
本机实测为 0.45, 在窗口内但偏高; 若 M3 的真实训练只达到 0.30, 则 1 B token
需要约 12.5 h, 按 `Plan.md` 12 章风险表处理.

`--size` 控制方阵边长(默认 4096), `--reps` 控制计时次数(默认 20),
`--warmup` 控制预热次数(默认 200). 预热次数不要改回 5: 笔记本 GPU 空闲时
SM 频率约 210 MHz, 30 ms 的预热只会测到 22.8 TFLOPS, 把峰值低估约 25%.
该结论记录在 `experiments/logs/decisions.md`.

**产物**:

| 文件                                  | 内容                                                                             |
| ------------------------------------- | -------------------------------------------------------------------------------- |
| `experiments/run/m0.json`             | 可变: 设备、torch 版本、峰值 TFLOPS、根 `uv.lock` 哈希、预测 step time、隐含 MFU |
| `experiments/logs/m0-2026-11-19.json` | 只读归档: 上述结果的完成快照                                                     |
| `experiments/logs/decisions.md`       | 预热次数的改动与影响面                                                           |

**失败处理**:

| 现象                     | 原因                   | 处理                                                                              |
| ------------------------ | ---------------------- | --------------------------------------------------------------------------------- |
| `[FAIL] CUDA 版本号非空` | uv 解析到 CPU wheel    | 根目录 `uv sync --reinstall`, 仍失败则检查 `pyproject.toml` 的 `pytorch-cu128` 源 |
| 闭式公式与清单不等       | 配置或公式笔误         | 先改到相等再训练, 不要跳过                                                        |
| 所需 MFU 大于 0.50       | 机器降频或其他进程占用 | 插电、关闭占用 GPU 的程序后重测                                                   |
| `uv add` 报 429          | 镜像限流               | 等待后重试, 不要改用手工 `pip install`                                            |

### 4.2 M1 数据管线(已完成)

**目的**: 从 tinybrain 的 nano parquet 得到可随机访问、文档级无泄漏的
训练与验证 token 流.

**命令**:

第一步, 下载分词器与数据. GitHub 直连不通时, `tokenizer.json` 走 jsDelivr
镜像; 数据集用项目环境临时加载 `modelscope`(`uvx` 走 PyPI 会绕开项目镜像源,
因此改用 `uv run --with`):

```bash
mkdir -p data/tokenizer
curl -L -o data/tokenizer/tokenizer.json \
    https://cdn.jsdelivr.net/gh/logitcai/tinybrain@main/tokenizer/tokenizer.json

uv run --project ../.. --with modelscope modelscope download \
    --dataset caiwangzsnm/tinybrain-dataset pretrain_nano.parquet --local_dir data
```

预期文件: `data/tokenizer/tokenizer.json`(2.4 MB, SHA-256 以 `7968774e`
开头)与 `data/pretrain_nano.parquet`(2.05 GB).

第二步, 生成训练块. 先取 5000 篇冒烟, 确认列名与分词器正常(`--limit`
只处理前 N 篇):

```bash
uv run --project ../.. python -m scripts.prepare \
    --parquet data/pretrain_nano.parquet \
    --tokenizer data/tokenizer/tokenizer.json \
    --out data/tokens_smoke --limit 5000
```

冒烟通过后删除 `data/tokens_smoke`, 执行全量:

```bash
uv run --project ../.. python -m scripts.prepare \
    --parquet data/pretrain_nano.parquet \
    --tokenizer data/tokenizer/tokenizer.json \
    --out data/tokens
```

```plaintext
分词器: vocab=32768, eos_id=2
数据: data/pretrain_nano.parquet (1.91 GiB)

统计:
  文档     train 535,177 / val 5,439
  token    train 986,746,776 / val 9,955,930
  块数     train 963,619 / val 9,722
  残段     train 920 / val 602
  验证占比 0.9989%
  H1       11.806 bit/token
  耗时     110.0 s

记账恒等式: 通过
```

第三步, 跑测试:

```bash
PYTHONPATH= uv run --project ../.. pytest tests/test_data.py -v
```

预期: 8 项通过, 其中 `test_real_stats_satisfy_identities` 会重新读入
`stats.json` 与两个 memmap 文件核对形状.

**判读**:

1. 记账恒等式: `963,619*1024 + 9,722*1024 + 920 + 602 = 996,702,706`,
   等于两条流的 token 总和; EOS 计数等于文档数 540,616.
2. 验证占比 0.9989%, 与 1% 的设计相差 0.0011 个百分点, 属于哈希划分的正常
   波动(验证集 5,439 篇).
3. $H_1 = 11.806$ bit/token 是"不看上下文"的最优预测, 与均匀分布的 15
   bit/token 相比已经很低, 因此 M4 的验收以 $H_1$ 为参照, 不以 $\ln V$ 为参照.
4. 切块后 train 的有效 token 为 $963{,}619 \times 1024 = 986.7$ M, 丢弃 920
   token, 即 0.0001%.

**产物**:

| 文件                                  | 性质         | 内容                        |
| ------------------------------------- | ------------ | --------------------------- |
| `data/tokens/train.bin`               | 可变, 不入库 | 986.7 M token, uint16       |
| `data/tokens/val.bin`                 | 可变, 不入库 | 9.96 M token, uint16        |
| `data/tokens/block_order.npy`         | 可变, 不入库 | 963,619 个块号的置换, int32 |
| `data/tokens/stats.json`              | 可变, 不入库 | 计数、哈希、$H_1$           |
| `data/raw/MANIFEST.json`              | 可变, 不入库 | 数据与分词器的 SHA-256      |
| `experiments/logs/m1-2026-11-19.json` | 只读归档     | `stats.json` 的完成快照     |

**说明**: 该分词器的 `tokenizer.json` 没有配置 decoder, 因此 `decode()` 的
结果里空格显示为 `▁`, 中文呈现为逐字加空格. 这不影响训练, 只影响人工阅读;
需要预览时把 `▁` 替换为空格即可. 抽查块 819677 与块 1 可见 EOS 恰好落在
中文古籍与英文技术文档的交界处, 文档边界正确.

**失败处理**:

| 现象                                | 原因                 | 处理                                         |
| ----------------------------------- | -------------------- | -------------------------------------------- |
| `找不到 data/pretrain_nano.parquet` | 未下载               | 按本节第一步执行                             |
| `eos_id` 解析失败                   | 换了分词器           | 检查 `tokenizer.json` 的 vocab 是否含 `</s>` |
| 记账恒等式失败                      | 写入被中断或参数改动 | 删除 `data/tokens` 后重跑, 不要手工修补      |
| 验证占比偏离 1% 超过 0.1 个百分点   | `--val-percent` 被改 | 恢复默认值 1                                 |

### 4.3 M2 模型模块与单元测试(已完成)

**目的**: 自底向上实现计划书 3.10 节的七个模块, 每个模块先写测试再写实现.
实现顺序固定为 `norm -> rope -> attention -> ffn -> block -> gpt`, 后一层只
依赖前一层.

**命令**:

```bash
PYTHONPATH= uv run --project ../.. pytest tests -v
uv run --project ../.. python -m tools.count_params
```

预期输出: 37 项测试通过; 参数计数输出 55,326,720.

**测试与公式的对应关系**:

| 测试文件                  | 覆盖的性质                                                                               |
| ------------------------- | ---------------------------------------------------------------------------------------- |
| `tests/test_norm.py`      | 形状不变; $\gamma=1$ 时 $\|y\|_2=\sqrt{d}$; $\gamma$ 梯度非零; bf16 输入输出同 dtype     |
| `tests/test_rope.py`      | 位置 0 为恒等; 旋转保范数; $\langle R_m q,R_n k\rangle$ 只依赖 $m-n$; 单对维度的矩阵形式 |
| `tests/test_attention.py` | SDPA 与手写 softmax 一致; 因果性(改未来不影响过去); QK-Norm 形状; 超长序列报错           |
| `tests/test_block.py`     | 子层置零后块退化为恒等映射(残差上无归一化); SwiGLU 数值与参数量                          |
| `tests/test_model.py`     | 输出 $(B,T,V)$; loss 等于手写交叉熵; 嵌入绑定; 参数量; 初始化后激活不随深度爆炸          |

**M2 实测**:

| 项目                            | 结果                       |
| ------------------------------- | -------------------------- |
| 测试                            | 37 passed                  |
| 参数量                          | 55,326,720(与闭式公式一致) |
| 初始化后激活均方根(首层 / 末层) | 0.0192 / 0.0212, 比值 1.10 |
| torch                           | 2.11.0+cu128               |

**判读**:

1. 残差恒等测试把注意力和前馈替换为零函数, 若残差路径上有归一化, 输出会
   变成 $\mathrm{norm}(x)$ 而不是 $x$; 该测试通过, 说明 Pre-LN 的雅可比
   $I + J_f J_{LN}$ 中的恒等项确实保留.
2. 参数量 55,326,720 与 `tools/count_params.py` 的闭式值逐位一致, 三条路径
   (闭式公式、参数清单、真实模块) 相互印证.
3. RoPE 的相对性测试固定 $m-n$ 遍历 20 个绝对位置, 分数散布小于 $10^{-5}$;
   这是 8.1 节"RoPE 相似度结构"观察量的基础.
4. 初始化比值 1.10 说明 $1/\sqrt{2L}$ 的残差缩放工作正常; 该系数是经验选择,
   测试只排除"随深度爆炸"这一失效模式.

**产物**:

| 文件                                  | 性质     | 内容                                  |
| ------------------------------------- | -------- | ------------------------------------- |
| `src/models/norm.py`                  | 入库     | RMSNorm, fp32 中间计算                |
| `src/models/rope.py`                  | 入库     | fp32 位置表、`rotate` 与 `RoPE` 模块  |
| `src/models/attention.py`             | 入库     | QK-Norm + RoPE + SDPA, 含手写参照实现 |
| `src/models/ffn.py`                   | 入库     | SwiGLU                                |
| `src/models/block.py`                 | 入库     | Pre-LN 解码器块                       |
| `src/models/gpt.py`                   | 入库     | 配置、初始化、绑定嵌入、完整模型      |
| `tests/test_*.py`                     | 入库     | 37 项单元测试                         |
| `experiments/logs/m2-2026-11-19.json` | 只读归档 | 参数量与初始化比值                    |

**实现约定**:

1. 主线为**标准 MHA**, 因此 `configs/model_55m.yaml` 不设 `n_kv_heads`;
   `tools/count_params.py` 仍支持 GQA, 用于核对采用 GQA 的公开基线.
2. 归一化与旋转都在 fp32 下完成, 再降回输入 dtype; 这两处是 bf16 稳定性的
   关键, 改动前先看 `src/models/norm.py` 与 `src/models/rope.py` 的注释.
3. `CausalSelfAttention.forward(x, reference=True)` 走手写实现, 只用于测试
   对照, 训练路径始终是 SDPA.
4. 权重初始化: 线性层与嵌入取 $\mathcal{N}(0, 0.02)$, 残差分支的输出投影
   乘 $1/\sqrt{2L}$; 顺序是"先初始化, 再绑定嵌入".

**失败处理**:

| 现象                                            | 原因                                    | 处理                                                                 |
| ----------------------------------------------- | --------------------------------------- | -------------------------------------------------------------------- |
| `test_parameter_count_matches_closed_form` 失败 | 改了结构但未更新公式                    | 用 `tools/count_params.py` 定位是哪个分量不一致                      |
| `test_causality_blocks_future_information` 失败 | 掩码写成非严格上三角, 或误用非因果 SDPA | 检查 `is_causal=True` 与 `reference_attention` 的 `triu(diagonal=1)` |
| RoPE 相对性散布超标                             | 旋转在 bf16 下完成                      | 确认 `RoPE.forward` 里先 `x.float()`                                 |
| 初始化比值超过 2                                | 残差缩放被移除                          | 检查 `GPT._scale_residual_projections`                               |

### 4.4 M3 训练循环、逐位续训与预算复核(已完成)

**目的**: 得到可中断、可恢复、恢复后与不间断运行逐位一致的训练循环, 并用
真实模型与真实数据复核 M0 的预算.

**命令**:

```bash
# 50 步冒烟 (模型与训练配置用默认路径)
uv run --project ../.. python -m scripts.train \
    --max-steps 50 --out out/m3_smoke --checkpoint-every 1000

# 逐位续训测试 (CPU, 约 3 s)
PYTHONPATH= uv run --project ../.. pytest tests/test_checkpoint.py -v

# 200 步预算复核 + 汇总
uv run --project ../.. python -m scripts.train \
    --max-steps 200 --out out/m3 --checkpoint-every 1000 --log-every 50
uv run --project ../.. python -m tools.summarize_run \
    --log out/m3/log.jsonl --out experiments/run/m3.json --skip 20
```

说明: `scripts/train.py` 的参数是 `--model-config` 与 `--train-config`, 默认
分别是 `configs/model_55m.yaml` 与 `configs/train_wsd.yaml`, 通常无需显式给出.

**实测** (200 步, 丢弃前 20 步预热, 取后 180 步中位数):

| 项目                       | 结果                      | 与计划对比            |
| -------------------------- | ------------------------- | --------------------- |
| step time                  | 3.574 s                   | 预测 3.15 s, 高 13.5% |
| 吞吐                       | 27,479 tok/s              | 预测 31,169, 为 88%   |
| 显存峰值                   | 6.16 GB                   | 上限 6.5 GB           |
| 有效算力                   | 1.119e13 FLOP/s           | 计划 1.27e13          |
| MFU                        | 0.399                     | M0 推算 0.45          |
| 损失 (step 50/100/150/200) | 7.38 / 6.67 / 6.42 / 5.86 | 单调下降              |

按 27.5 K tok/s 折算: 1 B token 约 10.1 h, 1.5 B 约 15.2 h. 计划书 12 章的
风险阈值是 26 K tok/s, 当前高于阈值, 因此目标保持 1.5 B.

**判读**:

1. step time 与预测相差 13.5%, 落在验收的 20% 以内. 差距来自两方面: 微批从
   12 降到 6, GEMM 并行度下降; MFU 从 0.45 降到 0.40.
2. 显存峰值 6.16 GB 中, 参数与优化器状态占 0.89 GB, 块内激活按下式估算约
   1.36 GB, 输出层与交叉熵的临时张量约 2.0 GB ($10\,BTV$ 字节), 余下为
   allocator 与算子工作区. 因此 `summarize_run` 反推的 $c \approx 70$ 只能
   当作上界, 不能与 1.2 节的激活系数比较.
3. 逐位续训: 50 步不间断与"25 步 + 保存 + 重建 + 恢复 + 25 步"的参数、
   Adam 一阶矩、二阶矩、步数全部逐位相等, 测试通过.
4. 损失从 10.47 降到 5.86, 学习率在 200 步时仅为峰值的 2/3 (warmup 300 步),
   曲线形状符合预期.

**产物**:

| 文件                                  | 性质     | 内容                        |
| ------------------------------------- | -------- | --------------------------- |
| `src/data/blocks.py`                  | 入库     | memmap + 置换 + blocks_seen |
| `src/train/config.py`                 | 入库     | 训练配方与数值校验          |
| `src/train/optimizer.py`              | 入库     | 参数分组与 AdamW            |
| `src/train/scheduler.py`              | 入库     | WSD 分段函数                |
| `src/train/checkpoint.py`             | 入库     | 七项状态与原子写            |
| `src/train/loop.py`                   | 入库     | 梯度累积与日志              |
| `scripts/train.py`                    | 入库     | 入口, `--resume latest`     |
| `tools/summarize_run.py`              | 入库     | 日志汇总与预算反推          |
| `tests/test_scheduler.py`             | 入库     | WSD 四个边界点              |
| `tests/test_checkpoint.py`            | 入库     | 50 步逐位续训               |
| `tests/test_train.py`                 | 入库     | 检查点轮转与 `latest` 解析  |
| `experiments/logs/m3-2026-11-19.json` | 只读归档 | 200 步的预算复核结果        |

**两条实测约束**:

1. 微批不能取 12 或 8: 交叉熵要把 $(B, 1023, 32768)$ 的 logits 上转 fp32,
   反向再存一份同尺寸梯度; 微批 12 时峰值超过 7 GB, 第 2 步即 OOM. 现用
   微批 6 x 累积 16, 有效 batch 98,208, 与计划的 98,304 相差 0.1%.
2. 检查点单份 885 MB (16 字节/参数). 首次跑通时 `--checkpoint-every 1000`,
   正式训练改为 250 步一次, 保留最近 3 份.

**失败处理**:

| 现象                   | 原因                   | 处理                         |
| ---------------------- | ---------------------- | ---------------------------- |
| 第 2 步 OOM            | 微批过大, 交叉熵主导   | 微批 6 / 累积 16, 不改上下文 |
| 逐位不一致             | 确定性未开启或状态缺项 | 按 `Plan.md` 5.1 逐项隔离    |
| `--resume latest` 报错 | `out/` 下没有检查点    | 先跑至少一个检查点边界       |
| 恢复后 loss 跳变       | 配置与数据指纹不符     | 检查点会拒绝加载, 核对配置   |

### 4.5 M4 学习率校准与预训练(已完成)

**目的**: 确定峰值学习率, 并在 stable 阶段持续训练到 1-1.5 B token.

**命令**:

```bash
# 1. 学习率校准: 三种峰值, 各 300 步, 恒定段比较损失, 约 54 min
uv run --project ../.. python -m scripts.lr_sweep --steps 300

# 2. 第一夜 (0 -> 6000)
uv run --project ../.. python -m scripts.train \
    --max-steps 6000 --checkpoint-every 250 --log-every 200 --eval-every 2000 \
    2>&1 | tee experiments/run/run_$(date +%Y%m%d_%H%M).log

# 3. 第二夜 (6000 -> 12000)
uv run --project ../.. python -m scripts.train \
    --max-steps 12000 --resume latest \
    --checkpoint-every 250 --log-every 200 --eval-every 2000 \
    2>&1 | tee experiments/run/run_$(date +%Y%m%d_%H%M).log

# 4. 第三夜 (12000 -> 15274, 第 12220 步起进入 decay)
uv run --project ../.. python -m scripts.train \
    --max-steps 15274 --resume latest \
    --checkpoint-every 250 --log-every 200 --eval-every 2000 \
    2>&1 | tee experiments/run/run_$(date +%Y%m%d_%H%M).log
```

**本项目的推荐取值**(含义见 [5.2](#52-命令行参数)):

| 参数                       | 取值                 | 依据                                     |
| -------------------------- | -------------------- | ---------------------------------------- |
| `--max-steps`              | 6000 / 12000 / 15274 | 前两夜 6 h 取 250 的倍数; 第三夜为总步数 |
| `--checkpoint-every`       | 250                  | 崩溃后最多回退约 15 min                  |
| `--log-every`              | 200                  | 与检查点、验证在 2000 步处对齐           |
| `--eval-every`             | 2000                 | 每夜约 3 次验证                          |
| `--eval-batches`           | 200                  | 约 2 M token, 约 70 s                    |
| `--resume`                 | `latest`             | 第 2、3 夜续训                           |
| `--out`                    | `out`                | 检查点与 `log.jsonl`                     |
| `--collect` / `--shutdown` | 无人值守时开启       | 见 [5.3](#53-训练结束后的自动收集与关机) |

**校准结果(2026-11-19)**:

| 峰值学习率 | 末 50 步损失 | 梯度峰值 | 结论                       |
| ---------- | ------------ | -------- | -------------------------- |
| 1e-3       | 5.4922       | 8.51     | 选定                       |
| 2e-3       | 5.4998       | 24.92    | 损失差 0.14%, 梯度明显更大 |
| 3e-3       | 5.6965       | 12.39    | 差 3.7%                    |

三组均未发散. 1e-3 与 2e-3 的损失差在单次运行的噪声内, 选梯度更稳的 1e-3;
最优点落在扫描下边界, 但更低的学习率在 300 步内以收敛速度换取稳定性, 不再
下探. 结果已写入 `configs/train_wsd.yaml` 与
`experiments/logs/lr_sweep-2026-11-19.json`.

**参数与会话操作**: 各参数的含义与默认值见
[5.2 命令行参数](#52-命令行参数); 暂停与恢复见 [5.5](#55-暂停与恢复);
结束后的自动收集与关机见 [5.3](#53-训练结束后的自动收集与关机).

**记录周期**: 日志 200 步、验证 2000 步、检查点 250 步, 最小公倍数为 2000,
三者每 2000 步对齐一次; 周期按绝对步数计算, 续训不重置, 细则见 5.2.

**M4 结果(2026-11-22)**:

| 项目             | 结果                                 |
| ---------------- | ------------------------------------ |
| 训练步数 / token | 15,274 / 1.50 B                      |
| 最终检查点       | `out/ckpt_0015274.pt`(step 15,274)   |
| 验证损失         | 2.9349 nats/token = 4.2342 bit/token |
| 语料 $H_1$       | 11.8063 bit/token                    |
| 低于 $H_1$       | 7.5721 bit                           |
| 三夜墙钟合计     | 15.04 h                              |

三个夜间会话:

| 夜  | 步数             | 耗时 h | tok/s  | 验证损失(nats) |
| --- | ---------------- | ------ | ------ | -------------- |
| 1   | 1 到 6,000       | 5.91   | 27,718 | 3.2336         |
| 2   | 6,001 到 12,000  | 5.91   | 27,711 | 3.1250         |
| 3   | 12,001 到 15,274 | 3.22   | 27,718 | 3.0132         |

最终检查点的验证损失在第 2 夜之后继续下降, decay 结束时的 2.9349 nats
比第 3 夜最后一次训练中评估(第 14,000 步, 3.0132)更低.

生成样例见 `experiments/logs/samples-2026-11-22.md`, 固定 prompt 与温度为
0.8、top_k 为 50. 样例表现为局部词组连贯, 例如:

```text
人工智能的发展 -> 历程
在 20 世纪 80 年代, "中国制造" 一词的含义是 "以制造产品为基本单位"...
```

模型仍会偏离主题、复述上文, 这与 55 M 参数、1.5 B token 的预算相符; M4 的
验收只要求从重复字符过渡到局部词组, 该条件成立, 事实性留给 M6 的下游任务.

**产物**:

| 文件                                     | 性质         | 内容                         |
| ---------------------------------------- | ------------ | ---------------------------- |
| `out/ckpt_0015274.pt`                    | 可变, 不入库 | 最终权重, 885 MB             |
| `experiments/logs/m4-2026-11-22.json`    | 只读归档     | 最终评估、三夜汇总、数据指纹 |
| `experiments/logs/samples-2026-11-22.md` | 只读归档     | 四个固定 prompt 的生成样例   |
| `scripts/evaluate.py`                    | 入库         | 在验证子集上评估检查点       |
| `scripts/sample.py`                      | 入库         | 固定 prompt 采样             |
| `src/eval/{evaluate,loader,sample}.py`   | 入库         | 评估与采样的实现             |

**评估与样例**:

```bash
# 在固定验证子集(前 200 批)上评估任意检查点
uv run --project ../.. python -m scripts.evaluate \
    --ckpt latest --out experiments/run/eval_final.json

# 固定 prompt 采样, 默认温度 0.8、top_k 50
uv run --project ../.. python -m scripts.sample \
    --ckpt latest --out experiments/run/samples-$(date +%Y-%m-%d).md
```

`scripts.evaluate` 输出:

```plaintext
检查点 out/ckpt_0015274.pt (step 15274)
验证损失 2.9349 nats/token = 4.2342 bit/token
语料 H1  11.8063 bit/token; 低于 H1 7.5721 bit
```

`scripts.sample` 默认使用四个中英文 prompt, 可用 `--prompts` 覆盖;
`--max-new-tokens` 控制长度. 两者都只读检查点, 不修改训练状态.

两个入口分别调用 `src/eval/evaluate.py` 与 `src/eval/sample.py`;
`src/eval/loader.py` 负责加载权重并核对配置, 它没有独立命令行, 只被这两个
入口以及其他评估代码调用.

**验收**: 最终验证损失 4.2342 bit/token, 比 $H_1$ 低 7.57 bit, 满足"低于
$H_1$ 至少 0.5 bit"; 三夜日志的验证损失单调下降; 每夜恢复后的损失连续.

### 4.6 M5 提速对照(已完成)

**目的**: 在相同配置与相同初始权重下, 比较 eager 与 `torch.compile` 的
500 步平均吞吐与显存.

**命令**:

```bash
# 两种条件都从头开始, 种子相同, 数据顺序相同
uv run --project ../.. python -m scripts.train \
    --max-steps 500 --checkpoint-every 1000 --log-every 50 --out out/speed_eager
uv run --project ../.. python -m scripts.train \
    --max-steps 500 --checkpoint-every 1000 --log-every 50 --out out/speed_compile --compile
```

为什么从头开始而不是从检查点恢复: 恢复时检查点会核对训练配置, 而 `--out`
不同会导致 `--resume latest` 找不到文件; 且 500 步的吞吐与权重数值无关.
两种条件用同一种子与同一数据顺序, 比较仍然公平.

**实测(2026-11-22, 各 500 步, 丢弃前 20 步, 取后 480 步中位数)**:

| 条件    | step time | 吞吐         | 峰值显存 | MFU    |
| ------- | --------- | ------------ | -------- | ------ |
| eager   | 3.539 s   | 27,753 tok/s | 6.16 GB  | 0.403  |
| compile | 1.942 s   | 50,563 tok/s | 3.93 GB  | 0.734  |
| 变化    | 降 45%    | 升 82%       | 降 36%   | 升 82% |

**结论: 启用编译**. step time 降低 45%, 远高于 5% 的门槛; 峰值显存 3.93 GB,
低于 6.5 GB 的上限. 编译同时降低了显存占用(算子融合减少了中间张量), 因此
后续训练与微调默认加 `--compile`.

与计划的差异: 计划书 7.2 节按公开记录预期 10-20%, 并预计小模型上编译可能
无收益. 实测为 1.82 倍, 说明该判断对本配置不成立. 编译期间 inductor 会打印
`Not enough SMs to use max_autotune_gemm mode`, 即自动调优被跳过; 即使如此
仍有上述提升. 该结论记录在 `experiments/logs/decisions.md`.

**数值一致性**: 编译改变内核实现, 两条轨迹不会逐位相同. 第 1 到 5 步的损失
差小于 $10^{-4}$, 第 500 步差 0.0043(0.1%), 中段最大差 0.042. 这是浮点重排
导致的正常分叉, 不是错误.

对照组跑完后汇总, 各丢弃前 20 步预热:

```bash
uv run --project ../.. python -m tools.summarize_run \
    --log out/speed_eager/log.jsonl --skip 20 --out experiments/speed/eager.json
uv run --project ../.. python -m tools.summarize_run \
    --log out/speed_compile/log.jsonl --skip 20 --out experiments/speed/compile.json
```

**逐组件计时**: 用 CUDA event 分别测量嵌入、RMSNorm、注意力、SwiGLU 与输出层:

```bash
uv run --project ../.. python -m scripts.profile_step --out experiments/run/profile.json
```

6 x 1023 的前向实测: 输出层 7.49 ms、注意力 2.44 ms、SwiGLU 1.68 ms、
RMSNorm 0.17 ms、嵌入 0.03 ms. 单块组件乘以 12 层后, 注意力与 SwiGLU 合计
约占前向的八成, 输出层约占八分之一. 组件只测前向内核, 时间之和小于完整
训练步, 因为后者还含反向与优化器更新.

**产物**:

| 文件                                       | 性质     | 内容                             |
| ------------------------------------------ | -------- | -------------------------------- |
| `experiments/speed/eager.json`             | 入库     | eager 的吞吐、显存、有效算力     |
| `experiments/speed/compile.json`           | 入库     | compile 的同一组指标             |
| `experiments/logs/m5-2026-11-22.json`      | 只读归档 | 两组结果、加速比、判定与数值差异 |
| `experiments/logs/profile-2026-11-22.json` | 只读归档 | 逐组件计时                       |
| `scripts/profile_step.py`                  | 入库     | 逐组件计时入口                   |

**判定**: 编译使 step time 降低 45%(门槛 5%), 峰值 3.93 GB(门槛 6.5 GB),
两项均满足, 启用编译; 微批 12/16 的扫描因 8 GB 显存限制不做, 见
`experiments/logs/decisions.md`.

### 4.7 M6 分类微调(已完成)

**任务**: 主任务为 THUCNews 新闻主题分类(该数据变体为 14 类), 对照任务为
ChnSentiCorp 情感二分类. 两者共用同一套数据管线、分类头与训练循环. 主任务
首次下载受阻时先用情感任务跑通流程, 之后补跑主任务, 经过见
`experiments/logs/decisions.md`.

**数据**:

| 任务 | 类别数 | 每类 训练/验证/测试 | max_len | 平均有效长度 |
| --- | --- | --- | --- | --- |
| THUCNews | 14 | 400/120/120 | 512 | 394 |
| ChnSentiCorp | 2 | 2000/600/600 | 128 | 69 |

**命令(主任务 THUCNews)**:

```bash
# 1. 下载 5 个分片 (约 1.34 GB). 单连接会在中途被服务器断开, 因此并行下载
#    并用 -C - 断点续传, 失败自动重试
mkdir -p data/cls/raw
for i in 0 1 2 3 4; do
  ( url="https://hf-mirror.com/datasets/SirlyDreamer/THUCNews/resolve/refs%2Fconvert%2Fparquet/default/train/000$i.parquet"
    until curl -sS -L --retry 5 -C - -o data/cls/raw/train_000$i.parquet "$url"; do sleep 2; done ) &
done
wait

# 2. 构建 14 类数据
uv run --project ../.. python -m scripts.prepare_cls --source thucnews \
    --raw-dir data/cls/raw --out data/cls_thucnews \
    --train 400 --val 120 --test 120 --max-len 512

# 3. 三条基线 x 3 个种子
for variant in full probe random; do
  for seed in 0 1 2; do
    uv run --project ../.. python -m scripts.finetune_cls --variant $variant \
        --seed $seed --data data/cls_thucnews \
        --out experiments/run/cls_thuc_${variant}_s${seed}.json
  done
done

# 4. LoRA 附录对照
for seed in 0 1 2; do
  uv run --project ../.. python -m scripts.finetune_lora --seed $seed \
      --data data/cls_thucnews --out experiments/run/cls_thuc_lora_s${seed}.json
done

# 5. 汇总
uv run --project ../.. python -m tools.aggregate_cls \
    --pattern "experiments/run/cls_thuc_*.json" \
    --out experiments/run/m6_thucnews_summary.json
```

**命令(对照任务 ChnSentiCorp)**:

```bash
mkdir -p data/cls_senti/raw
for split in train validation test; do
  curl -L --retry 3 -o data/cls_senti/raw/$split.parquet \
    "https://huggingface.co/datasets/lansinuote/ChnSentiCorp/resolve/refs%2Fconvert%2Fparquet/default/$split/0000.parquet"
done

uv run --project ../.. python -m scripts.prepare_cls --source chnsenticorp \
    --raw-dir data/cls_senti/raw --out data/cls_senti \
    --train 2000 --val 600 --test 600 --max-len 128

# 基线与 LoRA 的命令同上, 只需把 --data 换成 data/cls_senti,
# 输出前缀换成 cls_senti_; 汇总用 --pattern "experiments/run/cls_senti_*.json"
```

**结果(2026-11-22, 三个种子, macro-F1)**:

THUCNews(14 类, 5600/1680/1680):

| 变体 | 可训练参数 | 准确率 | macro-F1 |
| --- | --- | --- | --- |
| full: 预训练 + 全参数微调 | 55,334,414 | 0.9381 ± 0.0010 | 0.9381 ± 0.0009 |
| random: 随机初始化 + 全参数微调 | 55,334,414 | 0.9026 ± 0.0031 | 0.9027 ± 0.0030 |
| probe: 冻结骨干 + 线性探针 | 7,694 | 0.6808 ± 0.0054 | 0.6802 ± 0.0053 |
| LoRA: 冻结骨干 + 低秩适配器 | 204,302 | 0.8907 ± 0.0030 | 0.8908 ± 0.0030 |

ChnSentiCorp(2 类, 4000/1193/1192):

| 变体 | 可训练参数 | 准确率 | macro-F1 |
| --- | --- | --- | --- |
| full: 预训练 + 全参数微调 | 55,328,258 | 0.9150 ± 0.0071 | 0.9150 ± 0.0071 |
| random: 随机初始化 + 全参数微调 | 55,328,258 | 0.8624 ± 0.0059 | 0.8623 ± 0.0059 |
| probe: 冻结骨干 + 线性探针 | 1,538 | 0.7341 ± 0.0037 | 0.7340 ± 0.0036 |
| LoRA: 冻结骨干 + 低秩适配器 | 198,146 | 0.8680 ± 0.0039 | 0.8680 ± 0.0039 |

**判定**:

- THUCNews: full - random = 0.0354, 大于标准差的较大者 0.0030, 通过.
- ChnSentiCorp: full - random = 0.0527, 大于标准差的较大者 0.0071, 通过.

**判读**:

1. 两个任务都通过计划书 6.2 节的判据, 但随机初始化基线都已超过 0.86,
   说明这两类任务对 55 M 容量偏充足; 迁移收益分别为 3.5 与 5.3 个百分点,
   结论强度有限, 报告中如实写明.
2. 冻结特征的线性探针在两个任务上都明显低于随机初始化全参微调
   (0.680 对 0.903; 0.734 对 0.862). 可见收益主要来自微调对骨干的适配,
   而不是"冻结表示已经线性可分".
3. LoRA 用 0.34%-0.37% 的可训练参数达到 0.891 与 0.868, 接近随机初始化
   全参基线, 仍低于全参微调.
4. 两个任务的难度差异主要体现在随机基线: THUCNews 的类别线索更强,
   随机初始化也能达到 0.903.

**产物**:

| 文件 | 性质 | 内容 |
| --- | --- | --- |
| `data/cls_thucnews/`, `data/cls_senti/` | 可变, 不入库 | 两个任务的数据与类别映射 |
| `experiments/run/cls_thuc_*_s{0,1,2}.json` | 可变, 不入库 | THUCNews 的 12 次运行 |
| `experiments/run/cls_senti_*_s{0,1,2}.json` | 可变, 不入库 | ChnSentiCorp 的 12 次运行 |
| `experiments/logs/m6-thucnews-2026-11-22.json` | 只读归档 | 主任务的数据规格、协议、汇总与逐次结果 |
| `experiments/logs/m6-2026-11-22.json` | 只读归档 | 情感任务的同一组记录 |
| `src/data/cls.py` | 入库 | 读取、采样、切分、tokenize |
| `src/models/classifier.py`, `lora.py` | 入库 | 分类头与低秩适配器 |
| `src/train/finetune.py` | 入库 | 微调配置与训练循环 |
| `src/eval/metrics.py` | 入库 | 准确率、macro-F1、混淆矩阵 |
| `scripts/prepare_cls.py` | 入库 | 两种任务的构建入口 |
| `scripts/finetune_cls.py`, `finetune_lora.py` | 入库 | 三条基线与 LoRA 入口 |
| `tools/aggregate_cls.py` | 入库 | 按变体汇总 |

**偏差**:

1. THUCNews 变体为 14 类, 不是计划书预期的 10 类.
2. 分片下载需要并行与断点续传, 单连接会被服务器中途断开.
3. 情感任务是下载受阻时的临时替代, 现在作为对照保留; 主任务仍按计划.

### 4.8 M7 报告(未开始)

**目的**: 把假设、公式、实现与结果整理成可复核的报告.

**要求**: 必含 loss 曲线(叠加 $H_1$ 水平线)、学习率扫描、吞吐对照、
混淆矩阵、注意力图与 RoPE 相对性; 必含根 `uv.lock` 哈希、数据 SHA-256、
`m0.json` 与全部 `decisions.md` 条目.

## 5. 训练会话管理

训练按"步"推进, 检查点每 250 步写一次. 中断后只能回到最近一个检查点, 因此
暂停与重启都围绕"步数边界"展开. 启动命令见 4.5 节, 本节先说明参数, 再说明
会话行为.

### 5.1 一夜的规模

按 M3 实测 3.574 s/步:

| 量               | 数值                          |
| ---------------- | ----------------------------- |
| 每步 token       | 98,208                        |
| 每步块数         | 96(微批 6 x 累积 16)          |
| 6 h 可跑步数     | 6,044, 取 6,000(250 的整数倍) |
| 一夜 token       | 约 589 M                      |
| 1.5 B 目标总步数 | 15,274                        |
| 检查点间隔       | 250 步, 约 15 min             |
| 单份检查点       | 885 MB, 保留 3 份             |

### 5.2 命令行参数

参数定义在 `scripts/train.py`, 完整列表可用 `python -m scripts.train --help`
查看. 三个周期参数都以 `global_step` 取模, 即**绝对步数**, 续训后不重置.

| 参数                   | 默认                     | 作用               | 行为                                                                          |
| ---------------------- | ------------------------ | ------------------ | ----------------------------------------------------------------------------- |
| `--model-config`       | `configs/model_55m.yaml` | 模型结构           | 未知字段直接报错                                                              |
| `--train-config`       | `configs/train_wsd.yaml` | 训练配方           | 未知字段与类型错误直接报错                                                    |
| `--data`               | `data/tokens`            | 块目录             | 读取 `stats.json` 与两个 memmap                                               |
| `--out`                | `out`                    | 输出目录           | 写 `log.jsonl` 与 `ckpt_*.pt`, 保留 3 份                                      |
| `--max-steps`          | 由 `tokens_target` 换算  | 本次运行的目标步数 | 必须大于当前步数; 中间夜取 250 的倍数, 最后一夜可等于总步数, 退出时补存检查点 |
| `--resume`             | 无                       | 恢复训练           | `latest` 取步数最大的检查点; 也可给完整路径; 加载前校验配置与数据指纹         |
| `--checkpoint-every`   | 250                      | 检查点周期         | 到点先写完检查点再继续                                                        |
| `--log-every`          | 20                       | 训练日志周期       | 正式训练用 200; 写入 `out/log.jsonl`                                          |
| `--eval-every`         | 0                        | 验证周期           | 0 表示关闭; 正式训练用 2000                                                   |
| `--eval-batch-size`    | 8                        | 验证微批           | 只影响评估显存                                                                |
| `--eval-batches`       | 200                      | 每次验证的批数上限 | 固定子集, 保证跨夜可比                                                        |
| `--compile`            | 关                       | `torch.compile`    | 包住模型; 与检查点恢复兼容                                                    |
| `--collect`            | 关                       | 结束后收集         | 汇总本段日志并追加 `nightly.md`                                               |
| `--shutdown`           | 关                       | 结束后关机         | 隐含 `--collect`; 仅正常结束且到达目标时生效                                  |
| `--shutdown-countdown` | 10                       | 关机倒计时         | 期间可 `Ctrl-C` 取消                                                          |
| `--summary-skip`       | 20                       | 汇总丢弃步数       | 只影响汇总统计, 不影响训练                                                    |
| `--note`               | 空                       | 每夜记录备注       | 写入 `nightly.md` 的异常列                                                    |

### 5.3 训练结束后的自动收集与关机

无人值守时在 4.5 节的命令上加 `--shutdown`(只收集数据则加 `--collect`),
训练正常跑完后依次执行:

1. 用 `tools/summarize_run.py` 汇总本段到
   `experiments/run/nightly_<日期>_<起>-<止>.json`;
2. 用 `tools/nightly_report.py` 追加一行到 `experiments/logs/nightly.md`;
3. 倒计时后执行 `systemctl poweroff`.

安全约束:

- 只有训练循环正常结束, 且本段至少产生一步, 才会收集与关机; `Ctrl-C`
  (退出码 130)、OOM、配置错误都不会关机.
- 倒计时期间按 `Ctrl-C` 可取消关机.
- `SHUTDOWN_DRY_RUN=1` 演练: 照常收集数据, 跳过关机.
- 关机依赖系统的 polkit 策略; 若要求 sudo, `systemctl` 会失败并打印错误,
  数据收集已经完成, 不受影响.

### 5.4 手动补记

自动收集失败, 或需要补记某一段时, 才用下面的工具; 正常流程不需要手动调用:

```bash
uv run --project ../.. python -m tools.nightly_report \
    --log out/log.jsonl --from-step 6001 --to-step 12000 --append
```

工具从 `out/log.jsonl` 计算六列并追加到 `nightly.md`: 日期、起止步、耗时、
tok/s、验证损失、异常. `--from-step`/`--to-step` 选定区间; 不加 `--append`
时只打印, 便于先核对.

需要更细的吞吐与显存统计时, 用 `tools.summarize_run.py` 单独运行:

```bash
uv run --project ../.. python -m tools.summarize_run \
    --log out/log.jsonl --from-step 6001 --to-step 12000 \
    --skip 20 --out experiments/run/nightly.json
```

它给出 step time 中位数、tok/s、显存峰值、有效算力与反推的激活系数.

### 5.5 暂停与恢复

**暂停**:

1. 推荐做法: 让 `--max-steps` 到点后自然退出. 训练循环在最后一步写完检查点
   才返回, 不丢失进度.
2. 需要提前停止时, 直接 `Ctrl-C`. 当前步被丢弃, 下次从最近检查点继续,
   最多回退 250 步(约 15 min). 不要在写检查点的瞬间强制断电; 原子写保证
   已有检查点不会被写坏.
3. 训练期间不要删除或移动 `out/ckpt_*.pt`. 轮转只保留最近 3 份, 手动删除
   会减少可回退的深度.

**恢复**: 在 4.5 节的命令基础上, 把 `--max-steps` 设到本次目标边界, 并加
`--resume latest`(或具体检查点路径). 恢复会还原参数、Adam 一阶/二阶矩、
调度器进度、`blocks_seen` 与 RNG.

**恢复后的检查**:

1. 日志首行的 `step` 应等于上一夜的末尾步数加 1.
2. `blocks_seen == 96 x step`.
3. 恢复后前 20 步的平均损失与上一夜末 20 步相差小于 0.02. 超出时先看
   `blocks_seen` 与配置文件, 再按 `Plan.md` 5.1 节逐项排查.
4. `out/` 下有 3 个检查点, 且没有 `.tmp` 残留.

**配置的边界**: 检查点会核对 `TrainConfig` 的全部字段. 中途修改 `batch_size`、
`lr_peak` 或 `decay_ratio` 都会导致恢复被拒绝. 确需修改时, 新建一个 `--out`
目录并按新配置从头训练, 同时在 `experiments/logs/decisions.md` 记录原因.

### 5.6 多夜排期示例(1.5 B token)

| 夜  | 起止步           | 说明                                    |
| --- | ---------------- | --------------------------------------- |
| 1   | 0 到 6,000       | stable 段, 学习率 1e-3                  |
| 2   | 6,000 到 12,000  | stable 段                               |
| 3   | 12,000 到 15,274 | 第 12,220 步起进入 decay, 线性降到 1e-4 |

decay 的起点由 `total_steps - int(total_steps * 0.2) = 15,274 - 3,054 = 12,220`
给出. 第三夜开始前可用更小的 `--eval-every` 观察验证损失, 决定是否提前进入.

第三夜的目标 15,274 不是 250 的倍数: 最后一个检查点落在 15,250, 距目标
还有 24 步. 训练循环退出时会补存 `ckpt_015274.pt`, 因此最终权重不会缺这
24 步; 中途中断仍回到 15,250, 最多重跑 24 步(约 1.5 min).

### 5.7 常见故障

| 现象                            | 原因                  | 处理                                                         |
| ------------------------------- | --------------------- | ------------------------------------------------------------ |
| `恢复自` 后 loss 跳变           | 数据或配置不一致      | 检查点已校验; 核对 `blocks_seen` 与 `data/tokens` 是否被替换 |
| `--resume latest` 报"没有 ckpt" | `out/` 为空或换了目录 | 指定检查点路径, 或从头训练                                   |
| 恢复被拒绝(配置不一致)          | 中途改了配置          | 恢复原配置, 或另起目录                                       |
| `--max-steps` 小于当前步数      | 目标已达成或写错      | 脚本直接退出; 改大边界                                       |
| 训练被 kill 后检查点损坏        | 断电等极端情况        | 原子写只保证旧文件完整; 用上一篇检查点即可                   |

## 6. 产物与记录文件

| 路径                                        | 内容                                                    | 是否入库 |
| ------------------------------------------- | ------------------------------------------------------- | -------- |
| `data/raw/`                                 | 原始 parquet 与 `MANIFEST.json`                         | 否       |
| `data/tokens/`                              | `train.bin`, `val.bin`, `block_order.npy`, `stats.json` | 否       |
| `out/`                                      | 检查点与 `log.jsonl`                                    | 否       |
| `experiments/run/`                          | 可变输出: 汇总 JSON、样例、会话日志                     | 否       |
| `experiments/logs/m0-2026-11-19.json`       | M0 完成快照                                             | 是       |
| `experiments/logs/m1-2026-11-19.json`       | M1 数据统计快照                                         | 是       |
| `experiments/logs/m2-2026-11-19.json`       | M2 参数量与初始化快照                                   | 是       |
| `experiments/logs/m3-2026-11-19.json`       | M3 预算复核快照                                         | 是       |
| `experiments/logs/m4-2026-11-22.json`       | M4 最终评估与三夜汇总                                   | 是       |
| `experiments/logs/lr_sweep-2026-11-19.json` | 学习率扫描                                              | 是       |
| `experiments/logs/samples-2026-11-22.md`    | 最终模型的生成样例                                      | 是       |
| `experiments/logs/decisions.md`             | 偏离计划的改动与原因                                    | 是       |
| `experiments/logs/nightly.md`               | 每夜训练一行记录                                        | 是       |
| `experiments/speed/`                        | 提速对照结果                                            | 是       |

检查点体积按 `16N` 字节估算为 885 MB/份, 保留最近 3 份, 位于 `out/`.
该目录不入库; 需要长期保存时把 `ckpt_*.pt` 复制到 `/media/ssd_backup`.

## 7. 常见问题

| 现象                                         | 原因                                                 | 处理                             |
| -------------------------------------------- | ---------------------------------------------------- | -------------------------------- |
| `ModuleNotFoundError: No module named 'src'` | 未在本目录执行, 或用 `python scripts/x.py` 而非 `-m` | 按 2 节的两条约定执行            |
| `uv run` 使用了错误的 Python                 | 漏掉 `--project ../..`                               | 补上该参数                       |
| 显存不足                                     | 微批过大                                             | 微批 8、累积 12, 有效 batch 不变 |
| 训练变慢                                     | GPU 降频或其他进程占用                               | 插电, `nvidia-smi` 查占用与频率  |
| 训练恢复后 loss 跳变                         | 状态或数据位置未完全恢复                             | 按 `Plan.md` 5.1 逐项排查        |
| 下载数据集被限流                             | ModelScope 限速                                      | 稍后重试, 或改用 mini 档子集     |

## 8. 文档维护规则

1. 每个里程碑完成时, 更新第 1 节的进度表, 并在对应小节追加"实测输出"与
   "偏差说明"; 未通过验收不得把状态改为已完成.
2. 命令、参数或产物发生变化时, 同步修改本文件与 `Plan.md`, 两者不能出现
   不一致的命令.
3. 偏离计划的决定先写入 `experiments/logs/decisions.md`, 再改文档.
4. 本文件不记录临时调试过程; 临时记录放在 `/tmp`, 结论才入库.
5. 归档规则: `experiments/run/` 只放可变输出并被 git 忽略; 里程碑完成时把
   该阶段最终结果复制为 `experiments/logs/<名称>-<YYYY-MM-DD>.json`, 此后
   不再改写. 新结果写新日期文件, 不覆盖旧文件.
