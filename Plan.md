# 计划书: 单卡 8 GB 显存上从零构建 55 M 参数 GPT

<!-- omit in toc -->

**项目定位**: 在 RTX 4060 Laptop(8 GB 显存)上, 以 PyTorch 从零实现一个
55 M 参数的 Decoder-only 语言模型, 完成预训练与分类微调, 并产出一份可将
每一项架构选择追溯至公式或论文的工程报告. 本地为首要执行环境, 租用算力
仅作为附录中的放大对照.

**指导原则**: 块级拓扑以原始 Transformer 解码器为骨架; 组件级替换逐一标注
出处; 训练状态逐位可恢复; 每一项预算(显存、FLOPs、墙钟)先写公式, 再取数.

**引用规范**: 文内引用采用方括号序号, 如 [1]; 文末参考列表按首次出现顺序
编号, 格式为"作者. 标题. 出处, 年份. URL". 定量结论只引可核对的一手来源.

## 目录

<!-- omit in toc -->

- [计划书: 单卡 8 GB 显存上从零构建 55 M 参数 GPT](#计划书-单卡-8-gb-显存上从零构建-55-m-参数-gpt)
  - [目录](#目录)
  - [1. 模型与假设](#1-模型与假设)
    - [1.1 硬件与可复现基线](#11-硬件与可复现基线)
    - [1.2 规模选择](#12-规模选择)
    - [1.3 架构选择与原始论文的对应关系](#13-架构选择与原始论文的对应关系)
  - [2. 数据准备](#2-数据准备)
    - [2.1 数据集选择](#21-数据集选择)
    - [2.2 分词器](#22-分词器)
    - [2.3 预处理流水线](#23-预处理流水线)
  - [3. 模型架构](#3-模型架构)
    - [3.1 配置](#31-配置)
    - [3.2 参数量公式与核对](#32-参数量公式与核对)
    - [3.3 RMSNorm](#33-rmsnorm)
    - [3.4 RoPE](#34-rope)
    - [3.5 QK-Norm](#35-qk-norm)
    - [3.6 因果注意力](#36-因果注意力)
    - [3.7 SwiGLU](#37-swiglu)
    - [3.8 完整块与输出](#38-完整块与输出)
    - [3.9 初始化](#39-初始化)
    - [3.10 实现顺序与验收](#310-实现顺序与验收)
  - [4. 训练配方](#4-训练配方)
    - [4.1 批量与步数](#41-批量与步数)
    - [4.2 优化器与学习率](#42-优化器与学习率)
    - [4.3 WSD 调度](#43-wsd-调度)
    - [4.4 混合精度与编译边界](#44-混合精度与编译边界)
    - [4.5 训练循环验收](#45-训练循环验收)
  - [5. 断点续训](#5-断点续训)
    - [5.1 状态完备性](#51-状态完备性)
    - [5.2 保存与恢复](#52-保存与恢复)
  - [6. 微调](#6-微调)
    - [6.1 任务与数据](#61-任务与数据)
    - [6.2 分类头与三条基线](#62-分类头与三条基线)
  - [7. 性能分析](#7-性能分析)
    - [7.1 以 MFU 定位瓶颈](#71-以-mfu-定位瓶颈)
    - [7.2 提速手段](#72-提速手段)
    - [7.3 记录规范](#73-记录规范)
  - [8. 评估](#8-评估)
    - [8.1 预训练可观察量](#81-预训练可观察量)
    - [8.2 微调可观察量](#82-微调可观察量)
  - [9. 接口与用法](#9-接口与用法)
    - [9.1 运行环境与工作区的关系](#91-运行环境与工作区的关系)
    - [9.2 配置](#92-配置)
    - [9.3 命令](#93-命令)
  - [10. 目录结构](#10-目录结构)
  - [11. 步骤与里程碑](#11-步骤与里程碑)
    - [11.1 总览](#111-总览)
    - [11.2 M0 环境与预算标定 (0.5 夜)](#112-m0-环境与预算标定-05-夜)
    - [11.3 M1 数据管线 (0.5 夜)](#113-m1-数据管线-05-夜)
    - [11.4 M2 模型模块与单测 (1 夜)](#114-m2-模型模块与单测-1-夜)
    - [11.5 M3 训练循环与逐位续训 (1 夜)](#115-m3-训练循环与逐位续训-1-夜)
    - [11.6 M4 学习率校准与预训练 (3-4 夜)](#116-m4-学习率校准与预训练-3-4-夜)
      - [11.6.1 学习率校准 (约 1 h)](#1161-学习率校准-约-1-h)
      - [11.6.2 夜间训练协议](#1162-夜间训练协议)
      - [11.6.3 stable 与 decay](#1163-stable-与-decay)
    - [11.7 M5 提速对照 (1 夜)](#117-m5-提速对照-1-夜)
    - [11.8 M6 分类微调 (2 夜)](#118-m6-分类微调-2-夜)
    - [11.9 M7 报告 (1 夜)](#119-m7-报告-1-夜)
    - [11.10 每夜执行协议](#1110-每夜执行协议)
    - [11.11 执行纪律与变更控制](#1111-执行纪律与变更控制)
  - [12. 风险与备选方案](#12-风险与备选方案)
  - [参考](#参考)

## 1. 模型与假设

### 1.1 硬件与可复现基线

目标硬件为单张 RTX 4060 Laptop(8 GB GDDR6). 同一硬件上存在一份完整公开的
配方 [1], 其数值已逐项核对:

| 项目                 | 数值                                          |
| -------------------- | --------------------------------------------- |
| 参数量(含绑定嵌入)   | 33,924,224                                    |
| 隐藏维度 / 层数      | 384 / 10                                      |
| 注意力               | 6 查询头, 2 个 KV 头(即 GQA), head_dim 64     |
| 前馈中间维 / 上下文  | 1536 / 1024                                   |
| 词表 / 嵌入绑定      | 32000 / 是                                    |
| 数据量               | 1.5 B 唯一 token, 2 轮, 共 3.0 B token        |
| 有效 batch           | $8 \times 1024 \times 12 = 98{,}304$ token/步 |
| 总步数 / 吞吐 / 墙钟 | 30,517 / 50.8 K tok/s / 约 16 h               |

表中各量互相闭合: $98{,}304 \times 30{,}517 = 3.00 \times 10^9$ token,
$3.00 \times 10^9 / 5.08 \times 10^4 = 5.9 \times 10^4$ s $=16.4$ h.
因此该配方可作为本项目的吞吐基准, 而不只是"同一量级"的参照.

训练一步的浮点运算量由参数项与注意力项组成. 每 token 的前向与反向合计为

$$
C_{\text{tok}} = 6N + 12LTd,
$$

其中 $6N$ 为参数矩阵乘(前向 $2N$, 反向 $4N$), $12LTd$ 为注意力中
$QK^\top$ 与 $AV$ 的乘加(前向 $4LTd$, 反向 $2$ 倍). 代入 [1] 的配置得
$C_{\text{tok}} = 2.507 \times 10^8$ FLOP, 于是该次训练的有效算力为

$$
P_{\text{eff}} = C_{\text{tok}} \times 50{,}800
             = 1.27 \times 10^{13}\ \text{FLOP/s}.
$$

$P_{\text{eff}}$ 是唯一从实测反推的硬件常数, 后续所有墙钟估算都以它为输入,
不再单独假设峰值算力与利用率. M3 用同一公式在本机复测一次.

### 1.2 规模选择

规模由两个约束确定: 状态与激活占用的显存, 以及单次实验的墙钟时间. 前者由

$$
M_{\text{state}} = 16N\ \text{B}
$$

给出, 其中 bf16 权重 2 B、bf16 梯度 2 B、fp32 主权重 4 B、Adam 一阶与
二阶矩各 4 B. 激活占用按每个 Transformer 块保存约 $c$ 个 $B \times T \times d$
张量估计:

$$
M_{\text{act}} \approx c\,L\,B\,T\,d \times 2\ \text{B},\qquad c \in [16, 20],
$$

$c$ 的取值在 M3 用 `torch.cuda.max_memory_allocated` 标定, 规划阶段取 18.

训练峰值显存由三项相加:

$$
M_{\text{peak}} \approx 16N + c\,L\,B\,T\,d \times 2 + k\,B\,T\,V .
$$

第三项来自输出层: logits 每 token 有 $V$ 个元素, bf16 占 2 B; 交叉熵把 logits
上转 fp32 占 4 B, 反向保存同尺寸梯度再占 4 B, 故 $k \approx 10$ B. 在
$B=6$, $T=1023$, $V=32768$ 时该项约 2.0 GB, 与块内激活同量级. 该项随 $V$
线性增长, 在小模型、大词表的配置中与 $c$ 项并列.

M3 实测峰值 6.16 GB, 按三项分别为 0.89 GB、约 1.36 GB 与约 2.0 GB, 余量来自
算子工作区与分配器碎片. 三项中只有 $c$ 项与结构细节相关, 其余两项由配置
直接给出, 因此 $c$ 只作上界使用.

训练时间由

$$
t = \frac{D\,(6N + 12LTd)}{P_{\text{eff}}}
$$

给出, $D$ 为训练 token 数. 三个候选规模的计算结果如下($T=1024$,
$B$ 为单次前向微批, 词表统一取 32768; 候选 A 一行在 M3 后用实测值替换):

| 候选 | $N$     | 结构                   | $M_{\text{state}}$ | 块内激活 | $C_{\text{tok}}$ | 吞吐   | 1 B token |
| ---- | ------- | ---------------------- | ------------------ | -------- | ---------------- | ------ | --------- |
| A    | 55.3 M  | $d$=512, $L$=12, $B$=6 | 0.89 GB            | 1.36 GB  | 4.07e8           | 27.5 K | 10.1 h    |
| B    | 110.1 M | $d$=768, $L$=12, $B$=8 | 1.76 GB            | 2.72 GB  | 7.74e8           | 16.4 K | 16.9 h    |
| C    | 33.9 M  | $d$=384, $L$=10, $B$=8 | 0.54 GB            | 1.13 GB  | 2.51e8           | 50.8 K | 5.5 h     |

候选 B 的状态内存为 1.76 GB, 约为候选 A 的两倍, 编译与微调的显存余量
随之下降, 且单次实验 17 h 使架构与超参对照只能做一次. 候选 C 是 [1] 的
已验证配方, 但只占 8 GB 中的约 1.7 GB, 显存利用率不足. 本项目为学习与
实验项目, 迭代次数优先于单次上限, 因此取 **候选 A: 55.3 M 参数**, 其单次
1 B token 训练约 10.1 h(M3 实测), 可由两个夜间完成, 并可在总预算内安排
2–3 次对照实验. 候选 B 保留为报告中租用算力时的放大路线, 候选 C 保留为正确性对照的
规模基准.

按 1 B token 计, 数据量与参数量之比为 $10^9 / 5.53 \times 10^7 = 18$
token/参数, 低于以 20 token/参数为界的计算最优区间 [2]. 因此主线取
**1.5 B token**(27 token/参数), 若验证损失在 1 B 处已进入平台则提前进入
decay 阶段, 见 4.3.

### 1.3 架构选择与原始论文的对应关系

原始解码器块为"自注意力 $\to$ 残差 $\to$ 归一化 $\to$ 前馈 $\to$ 残差
$\to$ 归一化", 即 Post-LN [3]. 本计划的块级拓扑保留"子层 $\to$ 残差"的顺序,
归一化置于子层之前:

$$
x' = x + \mathrm{Attn}\big(\mathrm{Norm}(x)\big),\qquad
y  = x' + \mathrm{FFN}\big(\mathrm{Norm}(x')\big).
$$

Post-LN 的块映射为 $y = \mathrm{LN}\big(x + \mathrm{Attn}(x)\big)$, 其雅可比
为 $J_{\mathrm{LN}}(I + J_{\mathrm{Attn}})$, 所有残差方向都被 $J_{\mathrm{LN}}$
缩放; Pre-LN 的雅可比为 $I + J_{\mathrm{Attn}}$, 恒等项不经归一化, 梯度可
从输出直接回传至嵌入层. 报告中同时给出两式的推导.

组件级替换与依据:

| 组件       | 原始论文 [3]     | 本计划          | 依据                                                   |
| ---------- | ---------------- | --------------- | ------------------------------------------------------ |
| 归一化位置 | Post-LN          | Pre-LN          | 块雅可比含恒等项, 见上式                               |
| 归一化函数 | LayerNorm        | RMSNorm [4]     | 省去均值项, 语言模型上效果相当                         |
| 位置编码   | 正弦编码加到嵌入 | RoPE [5]        | 相对位置以正交旋转进入点积                             |
| 前馈激活   | ReLU 两层        | SwiGLU [6]      | 同参数量下门控优于 ReLU                                |
| 注意力     | MHA              | MHA             | 与注意力公式逐项对应; GQA [9] 面向推理显存, 不进入主线 |
| 嵌入绑定   | 未绑定           | 绑定            | 省去 $Vd$ 参数, 小模型标准做法                         |
| 数值稳定化 | 无               | QK-Norm [7] [8] | 对数几率上界见 3.5                                     |

## 2. 数据准备

### 2.1 数据集选择

预训练主数据集取 **tinybrain dataset 的 nano 档** [10] [11]. 该数据集从
26 个公开来源下载并清洗, 跨来源去重约去掉四分之一, 再按配比与质量分为
1 B / 5 B / 20 B / 60 B 四档; 按质量分从高到低取用, 因此档位越小单篇质量
越高. nano 档的公开规格为:

| 项目                            | 数值                                                             |
| ------------------------------- | ---------------------------------------------------------------- |
| token 数(该仓库 32768 词表实测) | 0.99 B                                                           |
| 文档数                          | 54 万                                                            |
| parquet 体积                    | 2.1 GB                                                           |
| 列                              | `text`, `source`, `category`, `license`, `quality`, `est_tokens` |
| 文档顺序                        | 文件内部已打乱                                                   |

选取理由有三. 其一, token 数与该仓库分词器绑定, 本项目沿用同一分词器,
0.99 B 的计数可以直接迁移, 无需重新估计. 其二, 去重与质量分档已完成,
每篇文档保留来源与许可证字段, 数据可追溯性由 parquet 列直接满足. 其三,
重新执行 26 个来源的下载、清洗、去重、配比是一套独立的数据工程, 与本项目
"验证架构与训练流程"的目标无关, 其工作量与 2.1 GB 的成品文件不成比例.

因此 2.3 节的管线只覆盖从成品 parquet 到训练块的部分, 不重跑上游清洗.

若 1.5 B token 的目标使 nano 档需要重复 2 轮而验证损失持续上升, 备选方案
是取 mini 档(4.96 B token)的子集, 架构与超参不变, 用以区分"数据受限"与
"模型受限".

### 2.2 分词器

使用 tinybrain 配套的 SentencePiece BPE, 词表 32768, 提供逐词一致的 HF
格式 `tokenizer.json` [10]. 该分词器在中文上实测 1.70 字/词, 混合语料
2.38 字/词.

词表大小对两个量有相反作用. 嵌入层参数为 $Vd$, 在 $d=512$ 时,
$V=32768$ 对应 16.78 M(占总量 30.3%), $V=16384$ 对应 8.39 M(17.9%);
但同一文本的 token 数近似与"平均每 token 字符数"成反比, 后者随 $\log V$
缓慢增长(经验观察, 非严格标度律); 因此 $V$ 减半会使同一文本的 token 数
上升, 按 1.1 的公式, 总计算量随之上升($T$ 由配置固定, 增加的 token 数以
块数的形式体现). 在 32768 上
已有"1.70 字/词"的实测, 且该词表与数据集的 token 计数绑定, 故取 32768,
不自行训练 BPE. 词表一旦确定, 预训练与微调之间不得切换, 检查点中记录
词表指纹(见 5.1).

### 2.3 预处理流水线

**步骤 1: 下载.** 执行

```plaintext
modelscope download --dataset caiwangzsnm/tinybrain-dataset \
    pretrain_nano.parquet --local_dir data
```

记录文件 SHA-256, 与 54 万行、2.1 GB 的公开规格核对.

**步骤 2: 文档级划分.** 对每篇文档的规范化文本取 $h=\mathrm{SHA256}$,
若 $\mathrm{int}(h_{0..7}) \bmod 100 < 1$ 则划入验证集, 否则划入训练集.
按文档划分保证同一文档的片段不同时出现在两侧, 验证损失不会被文档内上下文
泄漏低估; 以哈希而非顺序划分, 使结果与文件顺序无关, 且仅凭文本即可复现.
54 万篇中约 5400 篇进入验证集, 按 nano 档平均长度约 9.9 M token.

**步骤 3: tokenize.** 对每篇文档编码后追加 `eos`, 写成 `uint16` 一维流
($V=32768<2^{16}$). `eos` 的 id 由分词器读取, 不硬编码. EOS 同时充当文档
边界标记, 使模型学到"文档在此结束", 该信号在 6 章的截断分类任务中仍然有效.

**步骤 4: 定长切块.** 将两条 token 流分别按 1024 切块, 只在流末尾丢弃不足
一块的残段. 该项丢弃量小于 1024 token. 若改为按文档截断, 在 54 万篇、每篇
最多保留 512 token 的规则下, 可用 token 的上界为
$5.4\times10^5\times512=2.76\times10^8$, 相对 0.99 B 损失约 72\%, 故不采用
截断. 同一块内可含多篇文档, 文档边界以 EOS
标记, 这是 packing 的标准做法 [12].

**步骤 5: 块序置换.** 以 `seed = 20261119 + epoch` 生成块序置换
$\pi$, 存为 `block_order.npy`(int32). 第 $k$ 步读取的块为
$\pi[k \bmod n_{\text{blocks}}]$. 与"每步从 RNG 抽随机偏移"相比, 显式
置换使数据位置由 `blocks_seen` 唯一确定, 与 5 章的逐位恢复直接对接, 且
无需保存 RNG 才能定位数据.

**步骤 6: 验收.**

1. 随机抽 10 个训练块解码, 人工确认文本可读、EOS 出现在文档边界.
2. token 记账闭合: 训练流 + 验证流 + EOS 数 + 尾部残段 = 原始 token 总数.
3. 检查训练块与验证块中不存在同一文档的哈希前缀.

`doc_index.npy` 不再需要: 块级置换已覆盖采样, 文档边界由 EOS 承载.

## 3. 模型架构

### 3.1 配置

| 超参数           | 值    | 说明                                       |
| ---------------- | ----- | ------------------------------------------ |
| `vocab_size`     | 32768 | tinybrain 分词器 [10]                      |
| `d_model`        | 512   | 8 头 $\times$ head_dim 64                  |
| `n_layers`       | 12    | 由 1.2 的预算表确定                        |
| `n_heads`        | 8     | `head_dim = 64`, 不压缩头维度              |
| `ffn_hidden`     | 1408  | $2/3 \times 4d = 1365$, 向上取 64 的整数倍 |
| `context_length` | 1024  | 与 [1] 一致, 覆盖多数文档的前半段          |
| RoPE `base`      | 10000 | 与 [1] [5] 一致                            |
| RMSNorm `eps`    | 1e-6  | 相对均方值可忽略, 仅作除零保护             |
| 嵌入绑定         | 是    | `lm_head.weight is token_embedding.weight` |

`ffn_hidden` 取 64 的整数倍而非 2 的幂: 矩阵乘在 $d_{ff}=1408$ 时仍可被
tensor core 的 tile 整除, 且避免把 1024 这样的取值误当作 SwiGLU 的等参数
点(见 3.7).

### 3.2 参数量公式与核对

对 $H_{kv}$ 个 KV 头的结构, 参数量为

$$
N = Vd + L\Big(2d^2 + 2dH_{kv}d_h + 3dd_{ff} + 2d + 2d_h\Big) + d,
$$

其中 $2d^2$ 为 Q 与输出投影, $2dH_{kv}d_h$ 为 K 与 V 投影, $3dd_{ff}$ 为
SwiGLU, $2d$ 为子层前置 RMSNorm, $2d_h$ 为 QK-Norm. 代入 3.1 的配置
($H_{kv}=H=8$) 得

$$
N = 16{,}777{,}216 + 38{,}548{,}992 + 512 = 55{,}326{,}720.
$$

该公式与 [1] 的检查点逐位吻合: 代入 $V=32000$, $d=384$, $L=10$,
$H_{kv}=2$, $d_h=64$, $d_{ff}=1536$ 得 33,924,224, 与其 `safetensors`
的参数量一致. 公式因此同时可用于本项目与外部基线的核对.

按 3.1 配置, 嵌入层占 30.3%, 块内注意力占 22.7%, 块内 SwiGLU 占 46.9%.
块内参数密度为 3.21 M/层, 高于候选 C 的 1.77 M/层.

### 3.3 RMSNorm

$$
\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
\odot \gamma .
$$

代码中不出现均值减法, $\gamma$ 形状为 `(d_model,)`, $\epsilon$ 写在根号内.
由该式, 当 $\gamma = \mathbf{1}$ 时 $\|x\|_2 = \sqrt{d}$, 此性质在 3.5 的
上界推导中使用.

### 3.4 RoPE

对每一对维度 $(x_{2i}, x_{2i+1})$, 位置 $m$ 处的旋转为

$$
\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix}
= \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\
                  \sin m\theta_i &  \cos m\theta_i \end{pmatrix}
\begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix},
\qquad \theta_i = 10000^{-2i/d_h}.
$$

旋转矩阵 $R_m$ 正交, 故 $R_m^\top R_n = R_{n-m}$, 内积
$\langle R_m q, R_n k\rangle$ 只依赖 $m-n$. 实现要点:

1. $\cos$ 与 $\sin$ 表在 fp32 下预计算并保存为 fp32, 形状
   `(context_length, d_h/2)`; 旋转在 fp32 下完成后再 cast 回 bf16.
   bf16 尾数 8 位, 相对误差约 $2^{-9}$, 在 $\cos \theta \approx 0$ 附近
   绝对误差被放大, 直接以 bf16 存表会使远距离位置的内积失真.
2. RoPE 只作用于 Q 和 K, 不作用于 V [5].
3. 表以 `register_buffer(persistent=False)` 注册, 不进入 `state_dict`,
   避免检查点随上下文长度变化而失效.

### 3.5 QK-Norm

顺序为 $q,k = W_q x, W_k x$; $q,k = \mathrm{RMSNorm}(q),
\mathrm{RMSNorm}(k)$; 再 `apply_rope`; 最后计算注意力. 归一化维度为
$d_h = 64$, $\epsilon$ 同 3.3.

上界推导: 设 $\gamma = \mathbf{1}$, 则 $\|q\|_2 = \|k\|_2 = \sqrt{d_h}$,
由 Cauchy–Schwarz 得 $q^\top k \le d_h$, 缩放后

$$
\frac{q^\top k}{\sqrt{d_h}} \le \sqrt{d_h} = 8 .
$$

softmax 的输入被限制在 $[-8, 8]$, 不随层数或训练步数发散, 这是 QK-Norm
抑制 logits 发散的直接机制. 由于 $R_m$ 正交, 该上界在旋转之后同样成立,
故"先归一化再旋转"与"先旋转再归一化"在 $\gamma=\mathbf{1}$ 时等价; 两者的
差别只在 $\gamma$ 所处的坐标基, 取前者以与 Qwen3 等参考实现一致 [8].

注意: 以"RoPE 会改变范数"作为放置理由并不成立, 因为正交变换保范数. 放置
顺序取 Q/K 投影之后、RoPE 之前, 依据是上述上界与坐标基对齐.

### 3.6 因果注意力

$$
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V,
\qquad M_{ij} = \begin{cases} -\infty, & j > i \\ 0, & j \le i \end{cases}
$$

$M$ 为 **严格** 上三角取 $-\infty$、其余取 0, 对角线必须为 0, 否则每个 token
看不到自身. 实现使用
`torch.nn.functional.scaled_dot_product_attention(..., is_causal=True)`,
由 PyTorch 选择 flash 或 memory-efficient 后端 [13]; 手写
`masked_fill` 版本保留为单元测试的数值参照, 不进入训练路径. 两种实现的
输出在 fp32 下逐元素相对误差应小于 $10^{-5}$.

### 3.7 SwiGLU

$$
\mathrm{FFN}(x) = W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}}x) \odot
(W_{\text{up}}x)\big),\qquad \mathrm{SiLU}(z) = z\sigma(z).
$$

参数量为 $3dd_{ff}$. 令其等于双层 ReLU 前馈 $2d\,d_{ff}^{(0)}$ 在
$d_{ff}^{(0)} = 4d$ 时的参数量, 得 $d_{ff} = \frac{8}{3}d$, 在 $d=512$ 时
为 1365, 取 1408. 注意: $d_{ff}\approx1024$ 是 $d=384$ 时的等参数量点;
在 $d=512$ 下应与 $d_{ff}^{(0)}=4d=2048$ 比较, 两者的对应关系由上式给出,
不能沿用 1024.

### 3.8 完整块与输出

```plaintext
x = x + Attention(RMSNorm(x))     # Attention: Q/K/V -> QK-Norm -> RoPE
x = x + FFN(RMSNorm(x))           # FFN: SwiGLU
```

完整模型为 `Embedding -> 12 x Block -> RMSNorm -> Linear(d, V)`, 输出层
权重与嵌入共享. 输出形状 $(B, T, V)$, 交叉熵按 token 平均.

### 3.9 初始化

除 RMSNorm 的 $\gamma$ 取 1 外, 线性层与嵌入取 $\mathcal{N}(0, \sigma^2)$,
$\sigma = 0.02$ [1]. Pre-LN 结构下残差流方差随层数线性增长, 对每个残差
分支的输出投影(`o_proj`, `down_proj`)再乘 $1/\sqrt{2L}$ [14]. 该项为
经验选择, 其依据是使残差流方差与层数无关; M2 的单元测试包含"初始化后
各层输入激活的均方值随深度不单调增长"这一检查.

### 3.10 实现顺序与验收

`src/models/` 按依赖方向自底向上实现, 每一层先通过形状与数值检查:

| 模块        | 检查项                                                                            |
| ----------- | --------------------------------------------------------------------------------- |
| `RMSNorm`   | 形状不变; $\gamma=\mathbf{1}$ 时 $\|x\|_2=\sqrt{d}$; $\gamma$ 梯度非零            |
| `RoPE`      | 形状不变; $m=0$ 为恒等; $\langle R_m q, R_n k\rangle$ 只依赖 $m-n$                |
| `QK-Norm`   | 逐 token 范数为 $\sqrt{d_h}$; 与 3.6 手写实现数值一致                             |
| `Attention` | 因果性: 改动 $t' > t$ 的输入, $t$ 处输出不变                                      |
| `SwiGLU`    | 中间维为 1408; 门控为逐元素乘, 无广播                                             |
| `Block`     | 残差路径上无归一化; 输出形状不变                                                  |
| `GPT`       | 输出 $(B,T,V)$; `lm_head.weight is token_embedding.weight`; 参数计数为 55,326,720 |

## 4. 训练配方

### 4.1 批量与步数

有效 batch 取 $B_{\text{eff}} = 98{,}304$ token/步, 与 [1] 相同, 使 4.2 的
学习率迁移具有可比前提. 微批取 $B = 12$, $T = 1024$, 梯度累积 8 步:
$12 \times 1024 \times 8 = 98{,}304$. 微批 12 的显存占用按 1.2 的公式为
0.89 + 2.72 = 3.6 GB, 留有编译与碎片余量.

1.5 B token 对应 $1.5 \times 10^9 / 98{,}304 = 15{,}259$ 步; 1 B token 对应
10,173 步. 单步预测墙钟为 $98{,}304 / 31{,}300 = 3.14$ s, 故 1 B token
约 8.9 h, 1.5 B 约 13.4 h. 上述数字在 M3 用实测吞吐替换; M5 后启用编译,
吞吐 50.6 K tok/s, 1 B token 约 5.5 h, 本节估算保留为未编译时的基线.

该估算隐含 $\mathrm{MFU} = P_{\text{eff}} / P_{\text{peak}}$. M0 实测
$P_{\text{peak}}$ 为 28.1-30.5 TFLOPS, 对应 MFU 0.42-0.45. 若训练循环只能
达到 0.30, 则 1 B token 约 12.5 h, 1.5 B 约 18.7 h, 按 12 章风险表第 2 行
处理, 不预先调整排期.

### 4.2 优化器与学习率

AdamW [15], `betas=(0.9, 0.95)`, `weight_decay=0.1`, `grad_clip=1.0` 取自
[1] 在同一硬件上的配方; 峰值学习率由本节的校准实验确定.

该配方在 $N=33.9$ M 上验证, 本项目 $N=55.3$ M, 而 AdamW 的最优学习率随
参数量与批量的变化不满足可外推的简单标度律, 因此 $3\times10^{-3}$ 属于
**经验迁移**, 在 M4 开头用 300 步做三点校准: 取
$\{1,2,3\} \times 10^{-3}$, 以末 50 步的平均损失选取; 三组共用同一初始权重
与同一块序. 校准的 300 步短于正式 warmup 300 步, 若沿用 WSD 三组都到不了
峰值, 因此校准用"50 步升温后恒定"的调度.

2026-11-19 实测: 末 50 步损失为 5.492 ($10^{-3}$)、5.500 ($2\times10^{-3}$)、
5.696 ($3\times10^{-3}$), 三组均未发散. 取 $10^{-3}$: 与 $2\times10^{-3}$ 相差
0.14%, 在单次运行的噪声内, 而其梯度峰值 8.5 明显低于后者的 24.9. 扫描最优点
落在下边界; 更低的学习率在 300 步内以收敛速度换取稳定性, 因此不再下探.

### 4.3 WSD 调度

采用 Warmup–Stable–Decay [16] [17]. 设总步数 $S$, warmup $W = 300$
(约占 2%), decay 比例 $\rho = 0.2$, $D = \lfloor \rho S \rfloor$, 则

$$
\mathrm{lr}(t) = \begin{cases}
\eta \dfrac{t}{W}, & t < W, \\[4pt]
\eta, & W \le t < S-D, \\[4pt]
\eta \left(1 - \dfrac{0.9\,(t-(S-D))}{D}\right), & S-D \le t \le S .
\end{cases}
$$

选择 WSD 而非余弦的理由是 stable 阶段与总步数无关: 夜间训练在 stable 阶段
的任何位置截断, 得到的检查点都可直接用于下一段, 只有进入 decay 后剩余步数
才有意义. 这一点与 5.2 的夜间分段直接对应.

stable 阶段若验证损失在 1 B token 处已连续 2000 步改善小于 0.01, 则提前
进入 decay, 总 token 数记为实际值, 不补足 1.5 B.

### 4.4 混合精度与编译边界

前向使用 `torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)`.
bf16 的指数位与 fp32 相同, 不存在梯度下溢, 因此 **不使用** `GradScaler`;
该假设在代码中以断言与注释显式标注. 优化器使用 `fused=True`.

`torch.compile` 的启用顺序为: 先以 eager 完成 5 章的逐位恢复验证与 loss
曲线, 再用 500 步对照实测吞吐, 以 step time 决定是否保留. M5 实测
(2026-11-22): eager 3.539 s/步, compile 1.942 s/步, 吞吐 1.82 倍, 显存由
6.16 GB 降到 3.93 GB, 已启用. 依据是
[1] 在相同硬件上开启编译后达到 50.8 K tok/s, 该数值已包含编译收益, 但
本项目的层数与批量和它不同, 收益需要重测, 不按"编译一定更快"排期.

### 4.5 训练循环验收

1. 单步输出 $(B,T,V)$, loss 为标量.
2. 因果性: 将 $t' > t$ 的输入替换为随机值, $t$ 处输出不变.
3. 一次 `optimizer.step()` 后至少一个参数变化, 且 `grad_norm` 为有限值.
4. 前 100 步 loss 从 $\ln 32768 = 10.40$ 附近开始总体下降, 该初值由均匀
   分布交叉熵给出, 与初始化尺度 0.02 相容.

## 5. 断点续训

### 5.1 状态完备性

验收标准: 从中断处恢复后的参数与不间断运行 **逐位一致**. 状态包含:

| 序号 | 组件                                          | 缺失后果                                    |
| ---- | --------------------------------------------- | ------------------------------------------- |
| 1    | `model.state_dict()`                          | 权重丢失                                    |
| 2    | `optimizer.state_dict()`                      | Adam 一阶、二阶矩丢失, 动量重新累积         |
| 3    | `scheduler.state_dict()`                      | `last_epoch` 移位, warmup 与 decay 边界错位 |
| 4    | `blocks_seen`                                 | 数据位置错位                                |
| 5    | `global_step`                                 | 日志与 decay 判定错位                       |
| 6    | RNG: `random`, `numpy`, `torch`, `torch.cuda` | dropout 与初始化之外的随机性偏离            |
| 7    | 配置、词表指纹、`block_order.npy` 哈希        | 恢复后的模型与数据不可核对                  |

bf16 下无 `GradScaler`, 故该项不进入状态; 若将来切换到 fp16, 必须补入
`scaler.state_dict()`. 当前配置的 dropout 为 0, 且块序由 `block_order.npy`
给定, 训练步本身不消耗随机数, 因此第 6 项在当前配置下冗余; 保留该项是为了
在引入 dropout 或在线采样时不必再改检查点格式.

逐位一致还需要内核层面的确定性, 仅靠上述七项不充分. 训练启动时固定:

```plaintext
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
CUBLAS_WORKSPACE_CONFIG=:4096:8
```

并以 `torch.nn.attention.sdpa_kernel` 固定注意力后端, 使前后两次运行使用
同一 kernel. 若某后端在反向中仍含非确定性归约, 则以
$\max_i |w_i - w_i'| \le 10^{-6}$ 作为退路判据, 并在报告中注明触发该项的
具体后端.

检查点必须在梯度累积的边界保存, 即 `global_step` 为累积步数的整数倍,
否则优化器内部存在半步状态.

### 5.2 保存与恢复

每隔 250 步保存一次, 保留最近 3 个. 单份状态为 $16N = 885$ MB, 3 份
2.7 GB, 写入 `/media/ssd_backup` 下的项目目录. 保存采用"写临时文件
$\to$ `os.replace`"的原子替换, 避免中断时留下半截文件.

250 步对应 $250 \times 3.14 = 785$ s, 即崩溃最大回退约 13 min.

夜间训练在达到检查点边界时主动退出(收到 SIGINT 后完成当前步与保存再退出),
下一夜以 `--resume latest` 从该边界继续. 注意: 仅靠"定时保存、不手动
中断"无法按夜切分, 因为进程退出必须由外部信号或步数条件触发; 因此训练以
`--max-steps` 退到检查点边界后主动退出.

## 6. 微调

### 6.1 任务与数据

55 M 参数的开放域生成质量有限, 主验证路径取 **分类微调**. 候选数据为
公开中文新闻标题分类(THUCNews, 10 类)与中文情感二分类(ChnSentiCorp),
在 M6 前核对许可证与划分. 监督样本为 `(input_ids, label)`, 每条取单篇
文档的前 1024 token(不足则补齐后掩码), 不跨文档拼接, 以免分类头读到
无关文档.

标题类数据长度约 20–30 token, 与预训练块长度相差一个数量级以上, 因此同时
保留一个长文本任务(新闻正文首段), 用以观察位置外推与长度敏感性.

### 6.2 分类头与三条基线

分类头为 `RMSNorm -> Linear(d, C)`, 取序列中最后一个有效 token 的隐藏状态.
对不足 1024 的序列, 该位置由 `attention_mask` 求和减一给出, 不使用右侧
补齐位置.

对照实验必须包含三条, 否则"预训练表示可迁移"无法判定:

| 基线                          | 目的                           |
| ----------------------------- | ------------------------------ |
| 同架构随机初始化 + 全参数微调 | 分离"预训练"与"架构容量"的贡献 |
| 冻结预训练权重 + 线性探针     | 衡量表示本身的线性可分性       |
| 预训练权重 + 全参数微调       | 主结果                         |

指标为准确率与 macro-F1, 附混淆矩阵. 类别不平衡时以 macro-F1 为主指标.
微调学习率取 $1\times10^{-4}$ 至 $3\times10^{-4}$, 短程 WSD 或线性衰减;
该区间为经验选择, 在验证集上按 4.2 的三点校准确定.

实际执行 (2026-11-22): 分片下载首次受阻时先用 ChnSentiCorp 情感二分类跑通
流程 (每类 2000/600/600, 长度 128); 随后经并行与断点续传补齐 THUCNews,
主任务按计划完成 (14 类, 每类 400/120/120, 长度 512). 两个任务都通过 6.2 节
的判据; 结果与"任务偏易"的限制见 README 4.7 与
`experiments/logs/m6-thucnews-2026-11-22.json`.

LoRA 作为附录对照, 单独实现于 `scripts/finetune_lora.py`, 不进入预训练
代码路径, 报告中给出 rank、target modules 与可训练参数比例.

## 7. 性能分析

### 7.1 以 MFU 定位瓶颈

先测模型算力利用率:

$$
\mathrm{MFU} = \frac{C_{\text{tok}} \times \text{tok/s}}{P_{\text{peak}}},
$$

$P_{\text{peak}}$ 由 M0 用一个 $4096^3$ 的 bf16 矩阵乘在本机实测, 不使用
厂商标称值. 由 1.1, 候选 A 的计划吞吐对应 $C_{\text{tok}} \times \text{tok/s}
= 1.27 \times 10^{13}$ FLOP/s, 若实测值与之相差超过 30%, 则按以下顺序定位:

1. 用 `torch.profiler` 记录一个训练步, 看 GPU 空闲时间与 kernel 占比;
   在 3 s/步的量级下, 数百次 kernel launch 的固定开销为毫秒级, 占比低于
   1%, 不作为首要怀疑对象.
2. 若 GPU 空闲比例高, 检查是否落在数据读取或 Python 循环上; 本项目数据
   已离线 tokenize, 训练时只做 memmap 随机索引, 读取开销可忽略, 因此
   这一项通常可直接排除.
3. 若 GPU 不空闲而 MFU 低, 依次放大微批(12 $\to$ 16)、检查 SDPA 后端、
   再考虑编译.

### 7.2 提速手段

| 手段 | 预期收益 | 代价 | 结论 |
| --- | --- | --- | --- |
| bf16 autocast | 显存减半, 吞吐提升 | 一行上下文管理器 | 主线 |
| SDPA | 免去 $T^2$ 矩阵物化, 自动选后端 [13] | 一行调用 | 主线 |
| 放大微批 | 提高 MFU | 显存增加 | 不纳入: 8 GB 下微批 8 已 OOM |
| `torch.compile` | 实测 1.82 倍吞吐, 显存降至 64% | 一个装饰器 | 已启用 (M5) |
| CUDA Graphs | 摊薄 launch 开销 | 固定形状与地址 | 不纳入: 编译后每步 1.9 s, 收益不可测 |
| 梯度检查点 | 显存下降 | 反向重算, 吞吐下降 | 不纳入: 峰值 3.93 GB 有余量 |
| 自写 Triton FlashAttention | 在 $T \ge 2048$ 时收益明显 | 破坏公式与代码的逐行对应 | 不纳入: SDPA 已覆盖 |

注意力项占比由 $12LTd / C_{\text{tok}} = 75.5/407.5 = 18.5\%$ 给出(含反向);
即使完全消除, 上界收益不足 19%, 且 SDPA 已实现融合, 自写 kernel 的增量
空间远小于该上界.

### 7.3 记录规范

每项改动在 `experiments/speed/` 下留一条记录: 配置、前后各 500 步的平均
step time、tok/s、`max_memory_allocated`、以及同期验证损失. 结论以 500 步
滑动平均与显存峰值为准, 不以单步计时为结论.

## 8. 评估

### 8.1 预训练可观察量

| 观察量         | 方法                                                  | 参照                                     |
| -------------- | ----------------------------------------------------- | ---------------------------------------- |
| 训练与验证损失 | 每 200 步记录, 单位 nats/token 与 bits/token          | 见下                                     |
| 生成样例       | 已见 token 数 = 0.25 / 0.5 / 1.0 B 时固定 prompt 采样 | 人工判读                                 |
| 注意力图       | 固定输入, 比较第 1 层与末层权重分布                   | $\mathrm{softmax}(QK^\top/\sqrt{d_h}+M)$ |
| RoPE 相对性    | 计算 $\langle R_m q, R_n k\rangle$ 随 $m-n$ 的变化    | 只依赖 $m-n$                             |

损失的下界参照由语料的 unigram 熵给出:

$$
H_1 = -\sum_{v} p_v \log_2 p_v ,
$$

$p_v$ 为训练流中 token $v$ 的频率. 该值只需一次计数, 是"不看上下文"的
最优预测, 模型必须以明显幅度低于它, 才能说明模型学到了上下文依赖. 均匀
分布给出 $\log_2 32768 = 15$ bit/token, $H_1$ 通常显著低于该值, 因此
"loss 低于 $\ln V$"不构成有效验收, 以 $H_1$ 为准.

### 8.2 微调可观察量

三条基线的准确率与 macro-F1、混淆矩阵; LoRA 对照给出可训练参数比例与
指标差. 报告需给出各基线在同一划分与同一评估脚本下的结果.

## 9. 接口与用法

### 9.1 运行环境与工作区的关系

工作区 `/home/changli/Documents/Python_project` 已是一个 uv 工程: 根目录有
`pyproject.toml` 与 `uv.lock`, 根 `.venv` 中已按 cu128 装好 torch. 因此
`Transformer/` 只作为源码目录, **不新建** `pyproject.toml`、`.venv` 或
`uv.lock`. 理由:

1. uv 以"最近的 `pyproject.toml`"识别工程; 嵌套工程会产生第二套依赖解析与
   第二个环境, 同一条命令在不同工作目录下可能命中不同的 Python.
2. 两套环境会使 VS Code 解释器、Pylance 与 ruff 的配置来源分裂, 排查问题时
   无法确定实际生效的依赖版本.
3. 根工程已装 torch 2.11.0+cu128, 重复安装只增加磁盘占用与版本漂移风险.

依赖只增两项: `tokenizers`(加载分词器)与 `pytest`(单测). `torch`, `numpy`,
`pyarrow`, `pyyaml`, `matplotlib`, `tqdm` 均已在根工程中. 依赖写入根
`pyproject.toml` 后执行一次 `uv sync`.

命令一律在 `DeepLearning/Transformer/` 下以 `uv run --project ../..` 执行:
该形式使用根环境, 且当前目录进入 `sys.path[0]`, 故 `python -m` 能解析
`src` 包. 为此 `src/` 与 `scripts/` 下每个目录各带一个 `__init__.py`; 另在
`Transformer/conftest.py` 放空文件, 使 pytest 以该目录为 rootdir 并把
`Transformer/` 加入导入路径.

版本控制边界: 记录文件放在 `Transformer/.gitignore`, 内容为 `/data/`,
`/out/`, `/experiments/run/`, `*.bin`, `*.npy`, `__pycache__/`,
`.ruff_cache/`; 不修改根 `.gitignore`. 前三条必须带前导斜杠: 否则 `data/`
会同时匹配 `src/data/`, 使源码目录被忽略.

`experiments/` 分两区: `run/` 存可变输出(被忽略), `logs/` 存只读归档(入库).
里程碑完成时, 把 `run/` 中的最终结果复制为 `logs/<名称>-<YYYY-MM-DD>.json`,
之后不再改写; 新结果写新日期文件, 不覆盖旧文件.

### 9.2 配置

配置分三类, 模型与训练解耦:

```plaintext
configs/model_55m.yaml    # vocab, d_model, n_layers, n_heads, ffn_hidden, ctx
configs/train_wsd.yaml    # batch, accum, lr, warmup, decay_ratio, tokens_target
configs/finetune_cls.yaml # task, data, lr, epochs, class_weights
```

### 9.3 命令

```plaintext
cd DeepLearning/Transformer
uv run --project ../.. python -m scripts.env_check
uv run --project ../.. python -m scripts.prepare --parquet data/pretrain_nano.parquet --out data/tokens
uv run --project ../.. python -m tools.count_params --config configs/model_55m.yaml
uv run --project ../.. python -m tools.bench_peak --size 4096
uv run --project ../.. python -m scripts.lr_sweep --steps 300
uv run --project ../.. python -m scripts.train --resume latest
uv run --project ../.. python -m scripts.train --max-steps 25000
uv run --project ../.. python -m scripts.prepare_cls --dataset thucnews --out data/cls
uv run --project ../.. python -m scripts.finetune_cls --ckpt out/best.pt --config configs/finetune_cls.yaml
uv run --project ../.. python -m scripts.profile_step --config configs/train_wsd.yaml --steps 20
uv run --project ../.. pytest tests
```

`tools/count_params.py` 与 3.2 的闭式值对照, 是配置改动的第一道校验.

## 10. 目录结构

```plaintext
Transformer/
├── README.md
├── .gitignore                # data/, out/, *.bin, *.npy, 缓存
├── conftest.py               # 空文件, 令 pytest 以本目录为导入根
├── configs/
│   ├── model_55m.yaml
│   ├── train_wsd.yaml
│   └── finetune_cls.yaml
├── src/
│   ├── data/
│   │   ├── prepare.py        # parquet -> 划分 -> tokenize -> 切块 -> 置换
│   │   ├── blocks.py         # memmap + 置换索引 + blocks_seen 定位
│   │   └── cls.py            # 分类数据整理与词表对齐
│   ├── models/
│   │   ├── norm.py           # RMSNorm
│   │   ├── rope.py           # fp32 表与 apply
│   │   ├── attention.py      # QK-Norm + RoPE + SDPA 因果注意力
│   │   ├── ffn.py            # SwiGLU
│   │   ├── block.py          # Pre-LN 块
│   │   ├── gpt.py            # 嵌入 -> 块 -> 末端 norm -> 绑定 lm_head
│   │   ├── classifier.py     # 分类头与最后 token 池化
│   │   └── lora.py           # 低秩适配器
│   ├── train/
│   │   ├── config.py         # 训练配方 (TrainConfig)
│   │   ├── optimizer.py
│   │   ├── scheduler.py      # WSD
│   │   ├── checkpoint.py     # 七项状态 + 确定性设置 + 原子写
│   │   ├── loop.py
│   │   └── finetune.py       # 分类微调配置与训练循环
│   └── eval/
│       ├── evaluate.py       # 验证损失
│       ├── loader.py         # 检查点加载与配置核对
│       ├── sample.py         # 自回归采样
│       ├── metrics.py        # 准确率, macro-F1, 混淆矩阵
│       └── attention_viz.py
├── scripts/
│   ├── env_check.py
│   ├── prepare.py
│   ├── prepare_cls.py
│   ├── lr_sweep.py
│   ├── train.py
│   ├── evaluate.py
│   ├── sample.py
│   ├── finetune_cls.py
│   ├── finetune_lora.py
│   └── profile_step.py
├── tests/
│   ├── test_norm.py
│   ├── test_rope.py
│   ├── test_attention.py
│   ├── test_block.py
│   ├── test_model.py         # 参数计数与嵌入绑定
│   ├── test_scheduler.py     # WSD 分段函数
│   ├── test_checkpoint.py    # 50 步逐位恢复
│   └── test_data.py          # token 记账与置换完整性
├── tools/
│   ├── count_params.py
│   ├── bench_peak.py
│   ├── summarize_run.py      # 训练日志汇总
│   ├── nightly_report.py     # 每夜记录行生成
│   └── aggregate_cls.py      # 分类结果按变体汇总
├── experiments/
│   ├── speed/
│   ├── run/                  # 可变: m0.json, m3.json, lr_sweep.json, 训练日志
│   └── logs/                 # 归档: <名称>-<日期>.json, nightly.md, decisions.md
├── data/                     # 不进版本控制
└── out/                      # 不进版本控制
```

上表中的目录若含 Python 模块, 均带 `__init__.py`(`src/`, `src/data/`,
`src/models/`, `src/train/`, `src/eval/`, `scripts/`, `tools/`), 未逐行列出.
`Transformer/` 内不含 `pyproject.toml`, 依赖与 ruff 配置统一取自工作区根目录,
见 9.1.

3.8 节的实现顺序与上表逐项对应: 每个文件只放一个模块, 不设单一的
`transformer.py`.

## 11. 步骤与里程碑

本章是执行凭据. 每个里程碑给出前置、操作、产物与验收; 验收未通过不得进入
下一步. 时间以"夜"为单位, 一夜按 6 h 有效训练计; 按 4.1 的 3.14 s/步,
一夜约 6,750 步, 即 0.66 B token.

### 11.1 总览

| 里程碑 | 内容               | 前置   | 主要产物                                  | 预计   |
| ------ | ------------------ | ------ | ----------------------------------------- | ------ |
| M0     | 环境与预算标定     | 无     | `run/m0.json`, `count_params.py`          | 0.5 夜 |
| M1     | 数据管线           | M0     | `train.bin`, `val.bin`, `block_order.npy` | 0.5 夜 |
| M2     | 模型模块与单测     | M0     | `src/models/`                             | 1 夜   |
| M3     | 训练循环与预算复核 | M1, M2 | `src/train/`, `test_checkpoint.py`        | 1 夜   |
| M4     | 学习率校准与预训练 | M3     | 权重、loss 曲线、生成样例                 | 3-4 夜 |
| M5     | 提速对照           | M4     | `experiments/speed/`                      | 1 夜   |
| M6     | 分类微调与三条基线 | M4     | 指标表、混淆矩阵                          | 2 夜   |
| M7     | 报告               | M5, M6 | 报告与图                                  | 1 夜   |

M5 与 M6 只依赖 M4, 二者可交换顺序; 其余严格串行.

### 11.2 M0 环境与预算标定 (0.5 夜)

目标: 固定环境与依赖, 以两条独立路径核对参数量, 并实测 bf16 峰值算力.
显存常数与真实吞吐要等模型就绪, 在 M3 标定.

1. 环境. 不新建工程. 在根 `pyproject.toml` 的 dependencies 中追加
   `tokenizers` 与 `pytest`, 在根目录执行一次 `uv sync`, 并记录根 `uv.lock`
   的哈希. `uv run --project ../.. python -m scripts.env_check` 打印 GPU
   型号、驱动版本、torch 版本与 `torch.cuda.is_bf16_supported()`, 并断言
   `torch.__version__` 以 `+cu` 结尾, 防止回落到 CPU 版本.
2. 参数计数. `tools/count_params.py` 从 `configs/model_55m.yaml` 构造模型并
   打印参数量, 同时用 3.2 的闭式公式独立计算; 两条路径的结果必须相等.
   脚本另以 [1] 的配置复算 33,924,224, 作为公式的交叉验证.
3. 峰值算力. `tools/bench_peak.py` 对 $(4096,4096)\times(4096,4096)$ 的
   bf16 矩阵乘计时 20 次取中位数, 输出 TFLOPS. 该值是 7.1 中 MFU 的分母,
   并用于把 4.1 的 $P_{\text{eff}}$ 预测换算为 step time.

产物: `experiments/run/m0.json`, 字段为 `device`, `torch`,
`peak_tflops`, `uv_lock_sha256`, `predicted_step_time`,
`predicted_tokens_per_s`.

验收:

1. `python -m tools.count_params` 输出 55,326,720, 且与闭式公式一致.
2. `scripts/env_check.py` 断言 torch 为 CUDA 版本且 bf16 可用.
3. 实测峰值算力下, 计划有效算力 $1.27\times10^{13}$ FLOP/s 对应的 MFU 落在
   $[0.15, 0.50]$.

注意: 200 步实测需要 M2 产出的模型, 因此该项移入 M3 验收(见 11.5), 不在此
里程碑内完成. M0 的实测值与新引入的判据记录在
`experiments/logs/decisions.md`.

### 11.3 M1 数据管线 (0.5 夜)

目标: 得到可随机访问、记账闭合、文档级无泄漏的训练与验证 token 流.

1. 下载. 执行 2.3 节的 `modelscope` 命令, 校验行数(约 54 万)、体积
   (2.1 GB) 与 SHA-256, 写入 `data/raw/MANIFEST.json`.
2. 分词器自检. 读出 `eos` 的 id; 随机抽 100 篇文档编码再解码, 原文一致率
   须不低于 99%. 不一致的样例如超过 1 篇, 记录到 `decisions.md` 后停止,
   不自行修改分词器.
3. 划分. 按 2.3 节的哈希规则以 1% 划出验证集, 打印两侧的文档数与 token 数.
4. tokenize 与切块. 以 `tokenizers` 的批量接口编码, 逐篇追加 `eos`, 写入
   `uint16` memmap; 按 1024 切块, 丢弃末尾不足一块的残段.
5. 置换. 以 `seed = 20261119 + epoch` 生成 `block_order.npy`(int32).

产物: `data/tokens/{train.bin, val.bin, block_order.npy, stats.json}`,
`tests/test_data.py`.

验收, 四条恒等式必须同时成立:

1. `train_tokens + val_tokens + tail_dropped = 总 token 数(含 EOS)`;
2. `train_blocks * 1024 + tail_dropped_train = train_tokens`;
3. `val_blocks * 1024 + tail_dropped_val = val_tokens`;
4. `eos 计数 = 文档数`.

另需 `python -m pytest tests/test_data.py` 通过, 且验证集 token 占比为
$1\%\pm0.1\%$.

### 11.4 M2 模型模块与单测 (1 夜)

目标: 自底向上实现 3.10 的七个模块, 每层先过测试再进入下一层. 顺序固定为
`norm.py -> rope.py -> attention.py -> ffn.py -> block.py -> gpt.py`.

1. 每个模块的测试项取 3.10 表的对应行, 先写测试再写实现.
2. `attention.py` 同时保留 SDPA 路径与手写 `masked_fill` 路径; 测试要求
   两者在 fp32 下的最大相对误差小于 $10^{-5}$.
3. `rope.py` 的测试包含相对性: 随机取 $q,k$, 检查
   $\langle R_m q, R_n k\rangle$ 在相同 $m-n$、不同 $m$ 下的标准差小于
   $10^{-6}$.
4. `gpt.py` 的测试包含参数计数与 `lm_head.weight is token_embedding.weight`.
5. 初始化检查: 前向一次后, 各层输入激活的均方值随深度不单调增长.

产物: `src/models/` 六个文件,
`tests/test_{norm,rope,attention,block,model}.py`.

验收: `pytest tests/` 全绿; `tools/count_params.py` 仍输出 55,326,720;
因果性测试(改动 $t'>t$ 的输入, $t$ 处输出不变)通过.

### 11.5 M3 训练循环与逐位续训 (1 夜)

目标: 得到可中断、可恢复、且恢复后与不间断运行逐位一致的单机训练循环.

1. 调度器. 实现 4.3 的分段函数, 单测在 $t=W-1$, $t=W$, $t=S-D$,
   $t=S$ 四点与公式逐点一致, 并检查分段处连续.
2. 循环. 实现梯度累积、`clip_grad_norm_(1.0)`、bf16 autocast、JSONL 日志,
   日志字段为 `step`, `loss`, `lr`, `grad_norm`, `tok/s`, `peak_mem_gb`.
3. 检查点. 按 5.1 保存七项状态与三项确定性设置, 使用临时文件加
   `os.replace` 原子替换; 同时写入配置、词表指纹与 `block_order.npy` 哈希.
4. 逐位测试. 两次 50 步: 一次不间断, 一次在第 25 步保存并重建进程后恢复;
   把全部参数与优化器状态搬到 CPU 后逐元素比较.
5. 预算复核. 用真实模型跑 200 步(batch 12, 累积 8, 数据接 M1 的块), 记录
   step time 中位数与 `max_memory_allocated`, 按

   $$
   c = \frac{M_{\text{act}}}{2\,L\,B\,T\,d},\qquad
   P_{\text{eff}} = C_{\text{tok}} \times \text{tok/s}
   $$

   反推两个常数, 写入 `experiments/run/m3.json`.

产物: `src/train/` 五个文件, `tests/test_scheduler.py`, `tests/test_checkpoint.py`, `run/m3.json`.

验收: 4.5 的四项; `max |Δw| = 0`; 若不为 0, 按 5.1 逐项隔离, 最终判据写入
`decisions.md`, 且不得以"接近"替代"相等"进入 M4. 另需:

1. 实测 step time 与 M0 预测相差小于 20%;
2. `peak_mem_gb` 小于 6.5;
3. 记录按 1.2 式反推的 $c$, 但只作对照: 峰值里含输出层与交叉熵的临时张量,
   不能与激活系数直接比较;
4. 若吞吐低于 26 K tok/s, 先测微批与 compile; 仍不达标则把目标降为 1 B
   token, 并在 `decisions.md` 记录原因.

### 11.6 M4 学习率校准与预训练 (3-4 夜)

#### 11.6.1 学习率校准 (约 1 h)

从同一初始权重与同一块序出发, 各跑 300 步, 只改峰值学习率
$\{1,2,3\}\times10^{-3}$. 取最后 50 步平均训练损失最小者写入
`train_wsd.yaml`.

验收: 三条曲线写入 `experiments/run/lr_sweep.json` 与同名 png; 若
$3\times10^{-3}$ 仍为最优, 保留该值并在报告中注明扫描上界未闭合.

#### 11.6.2 夜间训练协议

每夜以 `--max-steps` 退到最近的 250 的整数倍(检查点边界), 保存后退出.
最后一夜直接取总步数; 若总步数不是 250 的倍数, 训练循环退出时补存一份
检查点, 保证最终权重落盘.
次日恢复后, 前 20 步的平均训练损失与上一夜末 20 步相差小于 0.02 视为
轨迹连续; 超过该阈值则停止训练, 按 5.1 排查.

#### 11.6.3 stable 与 decay

每 200 步记录训练损失, 每 2000 步在验证流上计算一次. 三个周期(日志 200,
检查点 250, 验证 2000)均以 global_step 取模, 即绝对步数, 续训后不重置;
三者的最小公倍数为 2000. 达到 1 B token, 或
连续 2000 步验证损失改善小于 0.01, 则进入 decay; decay 占实际总步数的
20%, 线性降到 $3\times10^{-4}$.

验收:

1. 验证损失(bits/token)比 `stats.json` 中的 $H_1$ 低至少 0.5;
2. stable 段的验证损失整体下降, 且不出现连续 3 次评估上升;
3. 固定 prompt 的生成从重复字符过渡到局部词组(人工判读, 附原文).

### 11.7 M5 提速对照 (1 夜)

两种条件各跑 500 步: eager 与 `torch.compile`, 配置与种子相同. 微批 12 与
16 在 8 GB 卡上会因输出层 fp32 logits 而 OOM(见 decisions.md), 因此不做
微批扫描. 每种条件记录平均 step time、tok/s、`peak_mem_gb` 与同期
验证损失.

决策规则: 若编译使 500 步平均 step time 降低不足 5%, 或峰值显存超过
6.5 GB, 则不启用编译. 放大的微批若使吞吐提升超过 5% 且显存不超过 6.5 GB,
则写入配置.

产物: `experiments/speed/*.json` 与 7.2 表的最终取值.

### 11.8 M6 分类微调 (2 夜)

1. 数据. `scripts/prepare_cls.py` 整理 THUCNews 与 ChnSentiCorp, 固定
   训练/验证/测试划分, 记录类别分布与许可证; 类别不平衡时记录类别权重.
2. 分类头. 按 6.2 实现; 取最后一个有效 token 的隐藏状态.
3. 三条基线. 随机初始化全参数微调、冻结权重线性探针、预训练权重全参数
   微调; 每条基线三个种子.
4. LoRA 对照. 按附录配置 rank 与 target modules.

验收: 主结果的 macro-F1 高于随机初始化基线, 且差距超过三个种子的标准差;
测试集只使用一次, 不参与任何选择.

### 11.9 M7 报告 (1 夜)

结构按"假设与预算 $\to$ 公式推导 $\to$ 实现 $\to$ 结果 $\to$ 局限". 必含
图: loss 曲线(叠加 $H_1$ 水平线)、学习率扫描、吞吐对照、混淆矩阵、注意力
图与 RoPE 相对性. 必含复现信息: 根 `uv.lock` 哈希、数据 SHA-256、`m0.json`、
全部 `decisions.md` 条目.

### 11.10 每夜执行协议

1. `git status` 必须干净; 未提交的实验性改动先提交或 stash.
2. `nvidia-smi` 记录起始显存与温度.
3. 启动训练并 `tee` 到 `experiments/run/run_<日期>_<时分>.log`; 该文件保存
   终端输出与报错, 指标另见 `out/log.jsonl`.
4. 结束时检查: 实际步数、检查点三件套齐全、loss 连续性、`peak_mem_gb`.
5. 在 `experiments/logs/nightly.md` 追加一行: 日期、起止步、耗时、tok/s、
   验证损失、异常. 第 5 步与关机由 `scripts/train.py` 的 `--collect` 与
   `--shutdown` 完成: 训练正常结束且本段有进展时先汇总、再追加记录、最后
   倒计时关机; 中断或失败不关机.

### 11.11 执行纪律与变更控制

1. 一次只改一个变量; 失败按版本控制回退, 不在原文件上修补.
2. 任何偏离本计划的改动写入 `experiments/logs/decisions.md`, 字段为日期、
   原计划、改动、原因、影响面. 未记录的偏离不视为计划的一部分.
3. 本计划书只在里程碑评审后修改; 修改须同步更新目录与相关交叉引用.
4. 里程碑的验收命令必须可重复执行, 不接受"人眼确认"作为唯一证据(生成
   样例的人工判读除外, 该项须保存原文与日期).
5. 归档区只读: `experiments/logs/` 中的文件生成后不再改写; 可变输出一律写
   `experiments/run/`, 该目录不入库.

## 12. 风险与备选方案

| 风险                        | 触发条件                               | 备选                                                                     |
| --------------------------- | -------------------------------------- | ------------------------------------------------------------------------ |
| 微批 12 显存不足            | `max_memory_allocated` 超过 7 GB       | 微批 8, 累积 12, 有效 batch 不变                                         |
| 实测吞吐低于 26 K tok/s     | M3 的 step time 超过 3.8 s             | 降低目标到 1 B token, 或放大微批提升 MFU                                 |
| $3\times10^{-3}$ 学习率发散 | 前 300 步 loss 上升或 `grad_norm` 爆炸 | 取三点校准中的更低值, 记录为经验选择                                     |
| 逐位恢复失败                | M3 的 $\max \vert\Delta w\vert > 0$    | 按 5.1 顺序逐项隔离, 先模型与优化器, 再数据位置、RNG、后端               |
| $H_1$ 与模型损失差距过小    | 差距小于 0.5 bit/token                 | 检查数据与掩码; 若仍成立, 说明模型未学到上下文依赖, 需从架构与优化器查起 |
| nano 档 1 轮不足            | 1 B token 后验证损失仍下降             | 取 mini 档子集补足 1.5 B token, 架构不变                                 |
| 分类数据许可证不明          | M6 前未确认                            | 改用 nano 档 `category` 与 `source` 列构造弱标签, 并注明其监督质量       |

## 参考

[1] VertexResearch. Vertex-0.6-35M-Base. Hugging Face, 2026.
<https://huggingface.co/VertexResearch/Vertex-0.6-35M-Base>

[2] Hoffmann J, Borgeaud S, Mensch A, et al. Training Compute-Optimal Large
Language Models. *arXiv preprint arXiv:2203.15556*, 2022.
<https://arxiv.org/abs/2203.15556>

[3] Vaswani A, Shazeer N, Parmar N, et al. Attention Is All You Need.
*Advances in Neural Information Processing Systems*, 2017.
<https://arxiv.org/abs/1706.03762>

[4] Zhang B, Sennrich R. Root Mean Square Layer Normalization. *Advances in
Neural Information Processing Systems*, 2019.
<https://arxiv.org/abs/1910.07467>

[5] Su J, Lu Y, Pan S, et al. RoFormer: Enhanced Transformer with Rotary
Position Embedding. *arXiv preprint arXiv:2104.09864*, 2021.
<https://arxiv.org/abs/2104.09864>

[6] Shazeer N. GLU Variants Improve Transformer. *arXiv preprint
arXiv:2002.05202*, 2020. <https://arxiv.org/abs/2002.05202>

[7] Henry A, Dachapally P R, Pawar S, Chen Y. Query-Key Normalization for
Transformers. *Findings of EMNLP*, 2020. <https://arxiv.org/abs/2010.04245>

[8] Dehghani M, Djolonga J, Mustafa B, et al. Scaling Vision Transformers to
22 Billion Parameters. *International Conference on Machine Learning*, 2023.
<https://arxiv.org/abs/2302.05442>

[9] Ainslie J, Lee-Thorp J, de Jong M, et al. GQA: Training Generalized
Multi-Query Transformer Models from Multi-Head Checkpoints. *arXiv preprint
arXiv:2305.13245*, 2023. <https://arxiv.org/abs/2305.13245>

[10] logitcai. tinybrain: A Chinese-first small language model built from
scratch. GitHub, 2026. <https://github.com/logitcai/tinybrain>

[11] tinybrain dataset. ModelScope, 2026.
<https://www.modelscope.cn/datasets/caiwangzsnm/tinybrain-dataset>

[12] Karpathy A. nanoGPT: The simplest, fastest repository for training
medium-sized GPTs. GitHub, 2022. <https://github.com/karpathy/nanoGPT>

[13] PyTorch. torch.nn.functional.scaled_dot_product_attention. PyTorch
Documentation, 2025.
<https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html>

[14] Radford A, Wu J, Child R, et al. Language Models are Unsupervised
Multitask Learners. OpenAI Technical Report, 2019.
<https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf>

[15] Loshchilov I, Hutter F. Decoupled Weight Decay Regularization.
*International Conference on Learning Representations*, 2019.
<https://arxiv.org/abs/1711.05101>

[16] Hu S, Tu Y, Han X, et al. MiniCPM: Unveiling the Potential of Small
Language Models with Scalable Training Strategies. *arXiv preprint
arXiv:2404.06395*, 2024. <https://arxiv.org/abs/2404.06395>

[17] Wen K, Li Z, Wang J, et al. Understanding Warmup-Stable-Decay Learning
Rates: A River Valley Loss Landscape Perspective. *arXiv preprint
arXiv:2410.05192*, 2024. <https://arxiv.org/abs/2410.05192>
