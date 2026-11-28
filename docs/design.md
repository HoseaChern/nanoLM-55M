# 设计说明

本文记录系统的模型、数据、预算与训练设计, 以及每项选择的依据. 项目定位为
学习性复现: 目标是在固定资源下理解并核查设计, 而非提出新方法. 可执行命令见
[reproduction.md](reproduction.md), 实测数值见 [experiments.md](experiments.md).

代码注释中的"设计说明 X 节"指向本文的对应编号. 旧版 `Plan.md` 的内容已按
主题迁入本目录, 章节号不保持原编号.

## 1. 目标与边界

系统目标: 在单张 8 GB 显卡上, 从零实现并训练一个参数规模足以容纳多头注意力与
门控前馈的 Decoder-only 语言模型, 并完成预训练、续训、生成与分类微调的完整
闭环.

非目标: 追求开放域生成质量、长上下文外推、分布式训练与推理优化. 这些方向需要
更大的参数预算或额外的工程层, 不在本项目的验证范围内.

## 2. 假设与验证

| 假设 | 依据 | 验证方式 | 结果 |
| --- | --- | --- | --- |
| 34 M 级模型可在 8 GB 上训练 | 公开基线 [1] | M0 标定、M3 预算复核 | 成立 |
| bf16 混合精度满足训练稳定性 | 硬件支持与 [1] | M0 环境检查、M4 损失曲线 | 成立 |
| 1.5 B token 足以驱动 55 M 参数 | 计算最优区间 [2] | M4 验证损失 | 成立 |
| `torch.compile` 在本配置上有收益 | 待测 | M5 500 步对照 | 1.82 倍 |
| 预训练表示可迁移到分类任务 | 待测 | M6 三条基线 | 成立, 强度有限 |

## 3. 模型

### 3.1 配置

| 超参数 | 取值 |
| --- | --- |
| 词表 | 32768(tinybrain BPE [10]) |
| 隐藏维 / 层数 | 512 / 12 |
| 查询头 / KV 头 | 8 / 8(标准 MHA) |
| 每头维度 | 64 |
| 前馈中间维 | 1408 |
| 上下文长度 | 1024 |
| RoPE 基数 | 10000 |
| RMSNorm eps | $10^{-6}$ |
| 嵌入绑定 | 是 |

### 3.2 Pre-LN 块

块映射为

$$
x' = x + \mathrm{Attn}\big(\mathrm{Norm}(x)\big),\qquad
y  = x' + \mathrm{FFN}\big(\mathrm{Norm}(x')\big).
$$

Post-LN 的块映射为 $y = \mathrm{LN}(x + \mathrm{Attn}(x))$, 其雅可比是
$J_{\mathrm{LN}}(I + J_{\mathrm{Attn}})$, 残差方向被归一化缩放; Pre-LN 的雅可比
是 $I + J_{\mathrm{Attn}}$, 恒等项保留, 梯度可从输出直接回传至嵌入层 [3].

### 3.3 RMSNorm

$$
\mathrm{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}}
\odot \gamma .
$$

省去均值项后, $\gamma=\mathbf{1}$ 时每个 token 满足 $\|x\|_2=\sqrt{d}$; 该性质
用于 3.5 的上界 [4]. 计算在 fp32 下完成, 再降回输入 dtype.

### 3.4 RoPE

对每对维度 $(x_{2i}, x_{2i+1})$, 位置 $m$ 处的旋转为

$$
\begin{pmatrix} x'_{2i} \\ x'_{2i+1} \end{pmatrix}
= \begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\
                  \sin m\theta_i &  \cos m\theta_i \end{pmatrix}
\begin{pmatrix} x_{2i} \\ x_{2i+1} \end{pmatrix},
\qquad \theta_i = 10000^{-2i/d_h}.
$$

旋转矩阵 $R_m$ 正交, 且 $R_m^\top R_n = R_{n-m}$, 因此
$\langle R_m q, R_n k\rangle$ 只依赖 $m-n$ [5]. 位置表在 fp32 下预计算并保存,
旋转也在 fp32 下完成; RoPE 只作用于 Q 与 K.

### 3.5 QK-Norm

顺序为 Q/K 投影 → 逐头 RMSNorm → RoPE → 注意力. 当 $\gamma=\mathbf{1}$ 时
$\|q\|_2=\|k\|_2=\sqrt{d_h}$, 由 Cauchy–Schwarz 得

$$
\frac{q^\top k}{\sqrt{d_h}} \le \sqrt{d_h} = 8,
$$

softmax 的输入被限制在 $[-8, 8]$. 旋转保范数, 因此该上界在 RoPE 前后都成立;
先归一化再旋转使 $\gamma$ 作用在未旋转的坐标基上, 与 Qwen3 等实现一致
[6] [7] [8].

### 3.6 因果注意力

$$
\mathrm{Attn}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_h}} + M\right)V,
\qquad M_{ij} = \begin{cases} -\infty, & j > i \\ 0, & j \le i \end{cases}
$$

$M$ 为严格上三角取 $-\infty$, 对角线为 0. 实现调用
`torch.nn.functional.scaled_dot_product_attention(is_causal=True)` [13];
`nanolm/models/attention.py` 另保留逐步实现公式的参照函数, 只用于数值对照.

### 3.7 SwiGLU

$$
\mathrm{FFN}(x) = W_{\text{down}}\big(\mathrm{SiLU}(W_{\text{gate}}x) \odot
(W_{\text{up}}x)\big),\qquad \mathrm{SiLU}(z) = z\sigma(z).
$$

参数量为 $3dd_{ff}$. 令其等于 $d_{ff}^{(0)}=4d$ 的两层 ReLU 前馈
$2dd_{ff}^{(0)}$ 的参数量, 得 $d_{ff}=8d/3=1365.3$, 向上取 64 的倍数得 1408
[6].

### 3.8 初始化

线性层与嵌入取 $\mathcal{N}(0, 0.02)$ [1]; 残差分支的输出投影乘
$1/\sqrt{2L}$, 使初始激活的均方值不随深度单调增长. 该项为经验选择, 依据是
残差流方差的累加 [14].

### 3.9 参数量

$$
N = Vd + L\Big(2d^2 + 2dH_{kv}d_h + 3dd_{ff} + 2d + 2d_h\Big) + d .
$$

代入 3.1 的配置得 $N=55{,}326{,}720$. 同一公式代入公开基线 [1] 的配置
(V=32000, d=384, L=10, $H_{kv}$=2, $d_{ff}$=1536)得 33,924,224, 与其
`safetensors` 的实际参数量一致.

## 4. 数据

### 4.1 语料

预训练使用 tinybrain dataset 的 nano 档 [10] [11]: 0.99 B token, 54 万篇,
按质量分从高到低选取, 已跨来源去重. 文档内部顺序已打乱, 每篇保留来源与
许可证字段.

### 4.2 划分

对每篇文档的规范化文本取 SHA-256, 前 8 个十六进制位对 100 取模, 小于 1 的
划入验证集. 划分只依赖文本, 与文件顺序无关, 且同一文档的片段不会同时出现在
两侧. 实际得到 535,177 / 5,439 篇.

### 4.3 packing 与块序

文档以 EOS 拼接后按 1024 定长切块, 只在流末尾丢弃残段. 若改为按文档截断,
54 万篇、每篇最多 512 token 时的上界为 $2.76\times10^8$, 低于 1 B 目标, 因此
采用 packing [12].

块序由 `seed + epoch` 生成置换并存盘. 第 $k$ 步读取 $\pi[k]$, 数据位置由
`blocks_seen` 唯一确定, 检查点因此不必保存采样器状态.

### 4.4 语料熵

$$
H_1 = -\sum_v p_v \log_2 p_v ,
$$

用训练流词频计算, 得到 11.8063 bit/token. 这是不看上下文的最优预测, 模型的
验证损失以它为主要参照, 而不是均匀分布给出的 $\log_2 V=15$.

## 5. 预算

### 5.1 计算量

每 token 的训练浮点运算量为

$$
C_{\text{tok}} = 6N + 12LTd,
$$

其中 $6N$ 为参数矩阵乘(前向 $2N$, 反向 $4N$), $12LTd$ 为 $QK^\top$ 与 $AV$
的乘加. 公开基线 [1] 的 50.8 K tok/s 对应
$P_{\text{eff}} = 1.27\times10^{13}$ FLOP/s, 该值作为本项目的时间预估基准.

### 5.2 显存

峰值显存由三项相加:

$$
M_{\text{peak}} \approx 16N + c\,L\,B\,T\,d \times 2 + k\,B\,T\,V .
$$

第一项是 bf16 权重、bf16 梯度、fp32 主权重与 Adam 一/二阶矩(16 字节/参数);
第二项是块内激活, 规划取 $c=18$; 第三项是输出层的临时张量, logits 与交叉熵
的 fp32 输入、梯度合计 $k\approx10$ 字节/token/词表项. 在 $B=6$, $T=1023$,
$V=32768$ 时三项分别约 0.89、1.36、2.0 GB, 实测峰值 6.16 GB, 余量为算子
工作区与分配器碎片.

### 5.3 选定配置

| 量 | 取值 |
| --- | --- |
| 参数 | 55,326,720 |
| 有效批量 | 98,208 token/步(6×1023×16) |
| 预训练 token | 1.50 B(15,274 步) |
| 实测吞吐 | 27.7 K tok/s(未编译) |

## 6. 训练配方

优化器为 AdamW [15], `betas=(0.9, 0.95)`, `weight_decay=0.1`,
`grad_clip=1.0`. 峰值学习率由 300 步三点校准确定: $10^{-3}$、$2\times10^{-3}$、
$3\times10^{-3}$ 的末 50 步平均损失分别为 5.4922、5.4998、5.6965, 取
$10^{-3}$; 前两者的损失差在噪声内, 而 $10^{-3}$ 的梯度峰值 8.5 明显低于
$2\times10^{-3}$ 的 24.9.

调度采用 WSD [16] [17]. 设总步数 $S$, warmup $W=300$, decay 比例 0.2,
衰减步数 $D=\lfloor0.2S\rfloor$, 峰值 $\eta$:

$$
\mathrm{lr}(t) =
\begin{cases}
\eta\, t/W, & t < W, \\
\eta, & W \le t < S-D, \\
\eta\left(1 - 0.9\,(t-(S-D))/D\right), & S-D \le t \le S.
\end{cases}
$$

前向使用 bf16 autocast, 不使用 GradScaler(bf16 的指数位与 fp32 相同); 梯度
累积 16 步. 最终学习率为 $10^{-4}$.

## 7. 断点续训

检查点保存七项状态: 模型权重、优化器状态、调度器状态、`blocks_seen`、
`global_step`、四个随机源、配置与数据指纹. 确定性由
`torch.use_deterministic_algorithms(True)`、关闭 cuDNN benchmark 与固定
SDPA 后端保证. 检查点采用临时文件加 `os.replace` 原子替换, 保留最近 3 份,
每份 885 MB.

逐位一致的判据是参数与 Adam 一/二阶矩全部 `torch.equal`; 50 步不间断与
"25 步 + 保存 + 重建 + 恢复 + 25 步"的结果相同.

## 8. 分类微调

分类头为 `RMSNorm → Linear(d, C)`, 取序列中最后一个有效 token 的隐藏状态:

$$
h = H_{t^*},\quad t^* = \sum_t m_t - 1,
$$

其中 $m_t$ 为 attention mask. 分类目标用交叉熵, 主指标为 macro-F1.

三条基线分别是: 预训练权重全参微调、冻结骨干的线性探针、随机初始化全参微调.
LoRA 对照把 $W$ 替换为 $W + (\alpha/r)BA$, $A\in\mathbb{R}^{r\times d_{in}}$、
$B\in\mathbb{R}^{d_{out}\times r}$, $B$ 初始化为零, 因此训练开始时与预训练
权重等价. 本项目取 $r=8$, $\alpha=16$, 作用于每层的 `q_proj` 与 `v_proj`.

## 9. M7 推理与 KV cache

自回归解码每生成一个 token 需要一次前向. 无缓存时第 $t$ 步重算长度为 $t$
的前缀, 注意力代价 $O(t^2 d_h H)$、前馈代价 $O(t d^2)$, 总代价随生成长度
平方增长; 缓存 K/V 后第 $t$ 步只处理一个新 token, 注意力代价
$O(t d_h H)$, 前馈代价 $O(d^2)$, 与 $t$ 近似无关.

缓存的形状为每层 $(B, H, T_{\text{past}}, d_h)$. 新 token 的位置由 RoPE 的
offset 给出: $m = T_{\text{past}}$, 因此只需在位置表上切片, 不改变旋转公式.
带缓存时新 token 位于末尾, 可看到全部已缓存位置, 因果掩码退化为无掩码; 一次
送入多个新 token 时需要显式三角掩码, 当前实现只支持单 token 增量.

实测 (600 token prompt, 生成 32 token, 55 M 模型): 带缓存 220.6 tok/s,
整段重算 65.4 tok/s, 加速 3.37 倍. 从 128 到 960 token, 缓存吞吐由 228.4
降到 193.6 tok/s, 加速比由 1.18 升到 4.94; 上下文越长收益越大, 短上下文时
参数矩阵乘占主导.

## 10. M8 消融方法

架构选择由单组件替换实验支撑. 对每个变体, 保持数据顺序、批大小、学习率
调度与 token 预算不变, 只替换一个组件, 比较同一验证子集上的损失. 因为训练
预算固定为 120 步 ($1.18 \times 10^7$ token), 该实验只回答"同预算下哪一
组件更快降低损失", 不回答收敛后的最优结构; 参数量变化的变体 (GELU 前馈、
解绑词嵌入) 还混入容量差异, 结论强度更低.

变体与替换关系:

| 变体 | 替换 |
| --- | --- |
| `post_ln` | 归一化移到残差相加之后 |
| `layernorm` | RMSNorm 换为 LayerNorm, 其余不变 |
| `no_rope` | 去掉 RoPE, 不引入其他位置编码 |
| `no_qk_norm` | 去掉 QK-Norm |
| `gelu` | SwiGLU 换为两层 GELU, 中间维 2048 |
| `untied` | 输出层与词嵌入解绑 |

## 11. M9 评估与可视化

预训练以 nats/token 与 bit/token 记录验证损失, 与 $H_1$ 比较; 分类以准确率
与 macro-F1 记录, 并在测试集上只评估一次. 判据: 全参微调的 macro-F1 高于
随机初始化基线, 且差距大于两者标准差的较大者.

可观察量还包括损失曲线、逐层注意力热图、RoPE 相似度矩阵、混淆矩阵、
逐类 F1、推理吞吐曲线与消融条形图, 由 `scripts/visualize.py` 从检查点和
日志生成, 不参与训练决策. 每张图的来源与观察见
[experiments.md](experiments.md) 第 11 节.

## 12. 已知限制

1. 两个分类任务对 55 M 容量都偏容易, 随机初始化基线超过 0.86, 迁移结论的
   强度有限.
2. THUCNews 使用的数据变体为 14 类, 与常见的 10 类划分不同.
3. 编译改变内核数值, 与 eager 的轨迹在第 500 步相差 0.1%.
4. 缓存解码只支持单 token 增量; 一次送入多 token 需要显式三角掩码, 未实现.
5. 上下文固定为 1024, 未验证长度外推.
6. 消融只训练 120 步, 且 `gelu` 与 `untied` 同时改变参数量, 结构效应与
   容量效应不可分离.

## 13. 参考

文献列表见 [references.md](references.md).
