# 跨时代研究纲领 v0.1
## Uncertainty-Conditioned Computation: A 5-Year Program

> 写给纲领执行者（PI / 研究组 / 未来的自己）的硬约定：
> - 这不是一篇论文的计划，是一个**多轨道、多年期、有杀死机制**的研究项目。
> - "跨时代"是历史评价，不是自我宣告。本纲领唯一的自我评价机制是 §10 的"杀死/通过"门。
> - 任何把"我们在做跨时代的工作"放进 abstract、grant、PR 的行为，按 §11 的反作弊条款处理。
> - 三年内必须产生 ≥ 2 个其他研究组**独立复现并扩展**的具体技术；否则按 §10 的 K5 条款关闭项目。

---

## 0. 摘要（一段）

我们押注一个论断：**深度学习的下一个数量级进展不会来自更大的模型，而来自让"计算量"成为"不确定性"的函数**。Transformer 对每个 token 花费同等 FLOPs，本质上把所有输入当作等难度处理；这是当前架构最深的结构性浪费。本纲领提出一个 5 年、4 条并行轨道的研究计划，把"基于自估计不确定性的动态计算"从一个零碎的工程 trick（Mixture-of-Depths, PonderNet, early-exit）升级为一个**有理论根基、可量化、有硬件协同**的计算范式。年-1 的可交付物是 3 篇工作论文 + 1 个开源 benchmark；年-5 的判定实验在 §13 给出，结果只有两种：要么本纲领催生了一个新的子领域，要么诚实地写一份 post-mortem 关闭项目。

---

## 1. 历史校准：什么叫"跨时代"

把过去 70 年 ML 公认的"跨时代"事件做一个对账，提取出**必要条件**（注意不是充分）：

| 事件 | 年份 | 新的计算原语 | 持续 10 年的 measurable advantage | 触发了独立子领域 | 协同硬件 |
|---|---|---|---|---|---|
| 反向传播 | 1986 | 链式法则自动化 | ✅ | ✅ | ❌ |
| CNN + GPU | 2012 (AlexNet) | 卷积权值共享 + 并行训练 | ✅ | ✅ | ✅ |
| Transformer | 2017 | self-attention 全配对 | ✅ | ✅ | ✅ |
| Scaling laws | 2020 | "更大就是更好"成可预测函数 | ✅ | ✅ | ✅ |
| Diffusion | 2020 | score-matching 生成 | ✅ | ✅ | △ |

**四个共同特征（缺一不可）**：
1. **引入一个新的计算原语**，不是已有原语的重组。
2. 优势是 **measurable** 的，在公开 benchmark 上能被对手复现并攻击。
3. **触发独立子领域**：其他人能在不联系原作者的情况下做有意义的延伸。
4. 与硬件演化**双向耦合**：要么吃满当时硬件（CNN + GPU），要么定义下一代硬件（Transformer → TPU 内存层级）。

> **重要校准**：信息几何 / Ricci flow / 范畴论 → 神经网络架构，**历史上没有一次满足 §1 的四项**。这不证明它不可能，但它是一个**强先验下的低概率方向**。本纲领明确避开这个路径。

### 1.1 你过去工作在这把尺子上的位置

诚实标定（按你提供的 LambdaFlow project_summary）：

| 项目 | 引入新原语？ | Measurable advantage？ | 触发子领域？ | 硬件耦合？ |
|---|---|---|---|---|
| HormonicFormer | 否（CGL → NN 是已知 PINN 模式） | ❌（PPL 805 vs 18） | ❌ | ❌ |
| Hetero-PC | 部分（inter-layer σ² probe） | △（OOD AUROC 改进但小） | △ | ❌ |
| Λ-Flow (phase-1) | 否（对角度量退化为 per-channel 温度） | △（−0.16% PPL，gate 不严的 OOD 数字） | ❌ | ❌ |

**这不是失败评价，是诊断**：你掌握的"σ² 信号"是真东西，但你试图把它包装成"几何范式"的努力没通过 §1 的尺子。本纲领把 σ² 的真实价值剥离出来，放到一个能通过这把尺子的更大计划里。

---

## 2. 单一论断（Thesis）

> **Compute should be a function of self-estimated uncertainty, not of input length.**

展开版（一段）：当前 Transformer 在 L 个 token、D 维、N 层的前向上花 O(N·L²·D) FLOPs，与每个 token 的"难度"无关。大量证据（次线性熵分布、token-level perplexity 的长尾、reasoning 步骤的稀疏关键性）显示**实际信息处理需求是高度不均匀的**。如果我们能在每一步做出**有理论保证的**计算预算分配——即基于"模型对自己下一步预测的可信度"的连续动态决策——预期可解锁：

- **效率**：在固定 FLOPs 预算下提升任务能力 1–2 个数量级（与 MoE/MoD 类似但更普适）。
- **可控反思**：reasoning 模型的 thinking budget 不再是外部超参，而是内生的、可解释的。
- **在线学习**：高不确定区域成为权重更新的触发器（bridge to predictive coding）。
- **硬件协同**：动态稀疏计算与下一代 reconfigurable accelerator（如 Cerebras WSE-3、Groq LPU）天然耦合。

### 2.1 论断的可证伪形式

**如果**到 2031 年我们仍然观察到所有 SOTA 模型在 inference 时对每个 token 花费基本恒定的 FLOPs（容差 ±20%），**则本论断被证伪**。我们目前的判读是：MoD 和 reasoning-token-budget 类工作已经在朝这个方向走，但都是工程 hack，缺乏 §3 列出的理论基础。

### 2.2 论断被预证伪（steelman）

最强的反对意见（必须写在 grant 里）：
1. **Scaling laws 论**："只要继续把模型变大，token 同质对待的浪费会被 scale 吸收。" → 反驳路径见 Track C。
2. **硬件不友好论**："动态计算 graph 在 GPU 上跑不快，理论再好也输给静态。" → 反驳路径见 Track D。
3. **不确定性估计不靠谱论**："LLM 自己估的不确定性又是另一个学习问题，递归无底洞。" → 反驳路径见 Track A。
4. **MoE 已经解决问题论**："Mixture-of-Experts 就是 sparse compute，结案。" → 反驳：MoE 是 **per-token static routing**，不是 **per-token dynamic budget**。Track B 给出分离实验。

---

## 3. 四条并行轨道

四条轨道**互相独立**：任何一条可以被 §10 的 kill criteria 单独关闭，不会拖垮其他三条。但 §6 给出了它们的依赖图，按推荐顺序激活。

```
┌─────────────────────────────────────────────────────────────┐
│  Track A: Uncertainty Estimation as a Primitive             │
│  σ²(h) 作为可训练、可校准、有理论上界的内部信号                │
└──────────────────┬──────────────────────────────────────────┘
                   │ provides signal
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Track B: Uncertainty-Conditioned Routing & Depth           │
│  把 σ² 接到 dynamic compute graph：early-exit, deep-think,   │
│  token-skip, expert-routing                                 │
└──────────────────┬──────────────────────────────────────────┘
                   │ produces measurable gain
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Track C: Scaling Laws of Adaptive Compute                  │
│  在 100M → 70B 区间画出"adaptive vs static"的 FLOPs-loss     │
│  scaling 曲线，证明优势随 scale 保留或扩大                    │
└──────────────────┬──────────────────────────────────────────┘
                   │ informs hardware
                   ▼
┌─────────────────────────────────────────────────────────────┐
│  Track D: Hardware-Software Co-Design                       │
│  与 ≥1 个加速器项目（学术 chip 或商业 LPU）合作，把动态计算 │
│  graph 的 wall-clock advantage 在真实硬件上落地             │
└─────────────────────────────────────────────────────────────┘
```

每个 track 单独可发 3–5 篇 NeurIPS/ICML 级论文。

---

## 4. Track A — Uncertainty Estimation as a Primitive

### 4.1 研究问题
能否构造一个内部信号 $u(h_\ell)$，使得：
- (A1) **校准**：$P(\text{correct} \mid u) = f(u)$，$f$ 单调，校准误差 ECE < 0.03。
- (A2) **可微**：可用作下游模块的梯度门控。
- (A3) **代价 < 5% backbone FLOPs**。
- (A4) **理论上界**：在某 PAC-Bayes 框架下有泛化界。

### 4.2 与你已有工作的衔接
- Hetero-PC 的 σ² probe 是 Track A 的 v0 实现。
- Λ-Flow 的 ψ-Bregman 路径（前一份 roadmap）是 Track A 的 v1。
- v2/v3 见 §4.4 milestones。

### 4.3 候选机制（按风险递增）
1. **异方差预测残差**（Hetero-PC 继承）：$u_\ell = \log \sigma^2_\ell$。
2. **Bregman potential 曲率**：$u_\ell = \mathrm{tr}(\nabla^2 \psi_\theta(h_\ell)) - d$。
3. **Conformal prediction in latent space**：layer-wise nonconformity score。
4. **Deep evidential regression**（Amini et al. 2020）扩展到 token-level。
5. **Spectral signature**：$u_\ell = \|h_\ell\|^2 / \mathrm{tr}(\mathrm{Cov}_\ell)$，无参数 baseline。

### 4.4 Milestones
| ID | 内容 | 通过判据 | 杀死阈值 |
|---|---|---|---|
| A-M1 | 5 种候选机制的统一 benchmark | 所有 5 种在同协议下 ECE / AUROC / FLOPs 三维对比表 | n/a |
| A-M2 | 至少 1 种机制满足 (A1)–(A3) | ECE < 0.03 & overhead < 5% & AUROC > best baseline + 0.05 | 全 5 种均 fail → 杀 Track A |
| A-M3 | 至少 1 种机制有 PAC-Bayes 上界 | 上界数值在 toy setting 下 non-vacuous | 上界 vacuous（> 1.0）→ Track A 降级为工程贡献 |
| A-M4 | 在 Pythia-1B / Mistral-7B 上保留优势 | 同协议下 ECE / AUROC 与 small scale 相对偏差 < 20% | 大模型上信号消失 → 杀 Track A |

### 4.5 Track A 的论文产出（预期）
- P-A1: *A Unified Benchmark for Internal Uncertainty Signals in LLMs* (NeurIPS D&B, Y1 Q3)
- P-A2: *Bregman Curvature as Calibrated Uncertainty* (ICML, Y2)
- P-A3: *PAC-Bayes Bounds for Heteroscedastic Internal Probes* (COLT, Y2-Y3)

---

## 5. Track B — Uncertainty-Conditioned Routing & Depth

### 5.1 研究问题
给定 Track A 的 $u(h_\ell)$，能否在固定平均 FLOPs 预算下，通过把计算分配到高 $u$ 的 token / 位置 / 步骤，**严格改进**任务能力？

### 5.2 子机制（每个都要独立基线对比）
1. **Adaptive depth**：每个 token 在层 $\ell$ 决定是否 early-exit。基线：PonderNet, Mixture-of-Depths。
2. **Adaptive width**：每个 token 决定激活多少 head / FFN 维度。基线：MoE。
3. **Reasoning budget**：reasoning chain 长度由 cumulative $u$ 控制。基线：constant budget / RL-trained budget。
4. **Cross-layer recomputation**：高 $u$ token 触发已通过层的重新计算（predictive coding 类比）。**这一项目前没有强基线**，是 Track B 的差异化所在。

### 5.3 关键约束
- 必须在**相同总 FLOPs**下对比，不允许"我多花点就赢"。
- 必须报告 wall-clock，而不仅是 FLOPs。
- routing 的 differentiability 必须明确：硬路由用 straight-through / Gumbel-softmax；软路由用 expectation。两种都要跑。

### 5.4 Milestones
| ID | 内容 | 通过判据 | 杀死阈值 |
|---|---|---|---|
| B-M1 | 4 个子机制各自的 prototype | 每个机制在 GPT-2/Pythia-1B 上跑通 | 任一机制做不出 prototype → 该子机制单独删掉 |
| B-M2 | 至少 1 个机制在 fixed-FLOPs 下击败 best static baseline | task loss 改进 ≥ 5% on ≥ 3 benchmarks (MMLU, GSM8K, HumanEval) | 全部 fail → 杀 Track B |
| B-M3 | wall-clock 优势 ≥ 1.3× on ≥ 1 真实硬件 | A100 + H100 + 1 个非 NVIDIA 硬件 | wall-clock 持平或更慢 → Track B 进 Track D 重写 |
| B-M4 | 与 MoE 的正交性验证 | "Track B + MoE" > max(Track B, MoE) at matched FLOPs | 不正交 → Track B 改写 positioning |

### 5.5 论文产出
- P-B1: *Uncertainty-Gated Early Exit Beats Mixture-of-Depths at Matched FLOPs* (ICLR, Y2)
- P-B2: *Cross-Layer Predictive Recomputation: A Path to Compositional Reasoning* (NeurIPS, Y2-Y3)
- P-B3: *Combining Sparse Routing and Adaptive Depth* (ICML, Y3)

---

## 6. Track C — Scaling Laws of Adaptive Compute

### 6.1 研究问题
"adaptive vs static" 的 FLOPs-loss 曲线是 (a) 平行（adaptive 永远比 static 好一个常数），(b) 收敛（scale 大了 advantage 消失），(c) 发散（advantage 随 scale 增长）？

**只有 (c) 能支撑"跨时代"论断**。(a) 是工程改进，(b) 是死刑。

### 6.2 实验设计
- 模型规模：100M, 300M, 1B, 3B, 7B, 13B（**至少 6 个点**才能拟合 scaling law）。
- 数据：固定为 SlimPajama 100B tokens，所有规模等比例采样。
- compute budget：每个规模配 IsoFLOPs 实验（Chinchilla 风格）。
- 对照：static GPT-2 lineage、MoE-Switch、MoD。
- 输出：在 log-log 平面拟合 $L(N, C) = L_0 + a N^{-\alpha} + b C^{-\beta}$，对 adaptive 和 static 分别拟合，**比较 α, β**。

### 6.3 资源需求（**这是 Track C 的生死线**）
- 7B 模型训练一次 ≈ 10⁴ GPU-days (H100)。
- 6 个 scale × 2 个 method (adaptive vs static) × ≥ 3 个 seed = 36 次完整训练。
- 估算 ≈ 50–100k GPU-days。
- **没有 ≥ 5000 GPU 持续访问，Track C 不要启动**。这是 §12 资源模型的硬约束。

### 6.4 Milestones
| ID | 内容 | 通过判据 | 杀死阈值 |
|---|---|---|---|
| C-M1 | 100M–1B 区间的 4-point scaling 曲线 | 拟合 R² > 0.95 | R² < 0.8 → 实验设计有 bug，重做 |
| C-M2 | 1B–13B 扩展 | adaptive 的 $\alpha$ ≥ static 的 $\alpha$ + 0.02 | $\alpha$ 持平 → 论断退化为 (a) 平行 |
| C-M3 | 跨数据集验证 | 在 The Pile 上重跑，趋势一致 | 趋势反转 → 论断被 (b) 收敛证伪，杀全程 |

### 6.5 论文产出
- P-C1: *Scaling Laws of Adaptive Compute: From 100M to 13B* (NeurIPS, Y3)
- P-C2: *Why Static Compute Wastes Train-Time FLOPs* (ICML position paper, Y3-Y4)

---

## 7. Track D — Hardware-Software Co-Design

### 7.1 研究问题
adaptive compute 在 GPU 上的 wall-clock 优势上限是多少？如何设计加速器使这个上限提高？

### 7.2 工作模式
- 与 **≥ 1 个外部加速器项目**正式合作（候选：Cerebras、Groq、SambaNova、学术 chip 项目如 MIT-Eyeriss 后续）。
- 与 **≥ 1 个编译器组**合作（TVM, Triton, MLIR）。
- 不在本组内造硬件——本组负责定义 workload、提供 reference kernel、签 benchmark。

### 7.3 Milestones
| ID | 内容 | 通过判据 | 杀死阈值 |
|---|---|---|---|
| D-M1 | 在 GPU 上的 adaptive kernel 优化 | 比 naive PyTorch 实现快 5×，wall-clock 至少不输给 static 同 FLOPs | 始终慢 → Track B 的工作降级 |
| D-M2 | 外部硬件 PoC | adaptive 的 wall-clock 优势 ≥ 2× | 外部硬件商不签合作 → Track D 转为开源 simulator |
| D-M3 | 公开 spec | 发布 "Adaptive Compute ISA Extension Spec v0.1" | 没人接收 → 改为 academic position paper |

### 7.4 论文产出
- P-D1: *Triton Kernels for Token-Level Dynamic Routing* (MLSys, Y2-Y3)
- P-D2: *Co-Designing an Accelerator for Adaptive Compute* (ISCA, Y4)

---

## 8. 依赖图与时间窗口

```
Y1 Q1-Q2:  Track A v1 (Bregman roadmap 执行)          → P-A1 draft
Y1 Q3-Q4:  Track A v2 (5-mechanism benchmark)         → P-A1 submission
Y2 Q1:     Track B M1 (4 sub-mechanisms)              → 同时启动 D-M1
Y2 Q2-Q4:  Track B M2-M3                              → P-B1
Y2 Q4:     如果 A-M2 + B-M2 都通过 → 启动 Track C M1
Y3:        Track C 主战场 + Track B/D 持续迭代         → P-C1, P-B2
Y4:        Track C M2-M3 + Track D 外部合作            → P-C2, P-D2
Y5:        §13 终极判定实验                            → 大论文 or post-mortem
```

**重要决策点**：
- Y2 Q4：如果 A 或 B 任一杀死，**不启动 Track C**（C 的成本太高，不能在前置假设未坐实时烧）。
- Y3 末：如果 Track C M2 fail，**触发全项目 review**，决定是否进 §13 还是关闭。
- Y4 末：Track D 是否有外部硬件 traction 决定 Y5 的论文 framing。

---

## 9. 单一关键实验（Y5 终局）

### 9.1 实验设计
- 训练两个**等总 FLOPs 预算**的模型：
  - **S** (static): 标准 Transformer，7B 参数，trained on 1T tokens。
  - **A** (adaptive): Track A+B 的最佳配置，参数量 / 数据量调整使总训练 FLOPs 等于 S。
- 在 ≥ 10 个公开 benchmark 上跑 S vs A。
- 在 ≥ 2 个真实硬件上 measure wall-clock for inference at fixed quality。

### 9.2 通过判据（**任一项 fail 即论断被证伪**）
- **W1**：A 在 ≥ 7/10 benchmark 上严格优于 S（p < 0.01 with 3 seeds）。
- **W2**：A 的 inference wall-clock 在 ≥ 1 硬件上 ≤ 0.7 × S 的 wall-clock，at quality matched。
- **W3**：A 的 calibration（ECE）显著优于 S（< 50% of S's ECE）。
- **W4**：外部 ≥ 2 个独立组复现 A 的训练 pipeline，得到 ≥ 0.9× 的相对优势。

### 9.3 结果分支
- W1–W4 全过：**写大论文**（候选场 Nature Machine Intelligence / 提交 arXiv 同时投 NeurIPS Outstanding），同步开源 codebase + spec + 50B-token pretraining run。这是"跨时代"评价的最小证据集。
- W1–W3 过、W4 没过：**写技术论文**（NeurIPS / ICML），承认社区采纳是开放问题，开源所有工件。
- W1–W2 过、W3 没过：**写工程论文**（MLSys），降级 framing 为 "adaptive compute as engineering tool"。
- 全 fail：**写 post-mortem**（开放发表 + 全部数据/代码开源），关闭项目。这是诚实的，不是失败。

---

## 10. 杀死/通过门（Kill Criteria）

| ID | 触发条件 | 后果 |
|---|---|---|
| K1 | Track A M2 / M4 fail | 杀 Track A → 整体论断失去信号来源 → §13 触发提前到 Y3 |
| K2 | Track B M2 fail | 杀 Track B → 用 Track A 重写 framing 为 "uncertainty as evaluation tool" |
| K3 | Track C M2 fail | scaling 不利 → 删除"跨时代"论断，重写为"adaptive compute at small scale" |
| K4 | Track D 外部合作失败 + GPU 上无 wall-clock 优势 | 论断退化为理论 / benchmark，无 deployment 故事 |
| K5 | 3 年内无第二组独立扩展工作 | 表明社区不接受，按 §1 第 3 项缺失，关闭项目 |
| K6 | 任何 milestone 因学术不端 / 数据泄漏被撤稿 | 永久关闭项目 |

**重要**：杀死一个 track 不是失败，是节省。每个 kill criteria 都对应一份必须公开发布的 post-mortem。

---

## 11. 反作弊条款（来自你过去三个项目的失败模式提取）

1. **Math-first ban**：本纲领禁止"先有漂亮数学、后找实验"。任何 track 的新机制必须先有 ≥ 1 个 baseline 上的正向 toy 实验，再写理论。HormonicFormer 模式不许重演。
2. **Renaming-is-not-innovating**：任何把已知机制（如 σ² probe）用新名字（如 metric tensor）重新包装，不允许声称是新原语。审稿时第一关：能否用 ≤ 2 段标准 ML 语言描述它？不能就退回。
3. **Toy-scale generalization fallacy**：任何在 ≤ 1B 模型上的结果，不许进 abstract 的"我们证明了 X"。改写为"在 X scale 下我们观察到 Y"。
4. **Cherry-pick by 'inv'**：任何 evaluation 不许允许方向翻转、不许 layer-by-layer 选 best。固定协议，预注册。
5. **Self-referential review**：本组内部不互审。所有 milestone 通过判定由 ≥ 1 个外部评议人确认。
6. **No 'epoch-making' in writing**：grant、paper、PR 中禁止使用 "paradigm shift / epoch-making / fundamental breakthrough"。让别人去说。
7. **No solo-author paradigm shift**：任何被本纲领判定为 "milestone passed" 的论文必须有 ≥ 2 个作者，且其中至少 1 个不是 PI。这是社区化的 institutional check。

---

## 12. 资源模型

### 12.1 人力（最小可行配置）
- **PI**：1 人，全职 5 年。
- **Track A lead**：1 PhD / postdoc，Y1 起。
- **Track B lead**：1 PhD / postdoc，Y1 Q3 起。
- **Track C lead**：1 senior research scientist + 1 infra engineer，Y2 Q4 起。
- **Track D lead**：1 hardware-aware ML engineer，Y2 起。
- **Total at peak (Y3-Y4)**：5–7 FTE 研究员 + 2 infra/eng。

> 如果你是单人，**只跑 Track A 的 Bregman roadmap**（前一份文档）。Track B+ 需要团队。诚实承认这一点比写不切实际的 grant 重要。

### 12.2 计算（粗估）
| 用途 | GPU-days (H100) | 备注 |
|---|---|---|
| Track A 全程 | ~ 2,000 | 1B 以下规模 |
| Track B 全程 | ~ 8,000 | 多机制对比 + 7B 验证 |
| Track C 全程 | **50,000–100,000** | scaling 实验是最大头 |
| Track D 全程 | ~ 5,000 | kernel 开发 + 真硬件对照 |
| Y5 终局实验 | ~ 30,000 | 两个 7B 模型 + 10 benchmark + 3 seed |
| **Total** | **~ 100,000–150,000 GPU-days** | |

按 H100 spot 价 ~$2/hr 估算：$5M–$7M 计算成本。**这个数字是本纲领的下限**。少于这个，Track C 必须删掉，纲领退化为 Track A+B 的小项目。

### 12.3 资金里程碑
- Y0 (筹备)：单 PI grant / startup package，~$500k，跑 Track A v1。
- Y1 末：基于 P-A1 申请 NSF/ERC / 大厂合作，目标 $2M / 2 年。
- Y3 末：基于 Track C 初步结果申请 large-scale grant（DARPA / 欧盟 EIC / 大厂战略合作），目标 $10M / 3 年。

---

## 13. 治理（Governance）

### 13.1 决策点
- **季度 milestone review**：内部，由 track lead 报告，PI 决策是否触发 kill criteria。
- **年度外部 review**：≥ 3 位外部研究者（建议覆盖 ML、systems、neuroscience），书面 review，公开发表。
- **重大方向变更**：必须有外部 review + 至少 1 个 track 的 milestone 数据支撑，不允许凭直觉转向。

### 13.2 开源协议
- 所有代码 Apache 2.0。
- 所有训练 checkpoint（小于 7B）发布在 HuggingFace。
- 7B 及以上 checkpoint 在 §9 通过判据达成时发布。
- benchmark 数据 + 评测脚本随论文同步公开。
- 反作弊：任何"现在还不能 release，等下一篇论文"的提议要求 PI 实名签字理由，并在 6 个月内必须释放。

### 13.3 发表策略
- 优先 venue：NeurIPS / ICML / ICLR / COLT / MLSys / ISCA。
- 不投 nature.com 系列除非已经通过 §9 W1–W4 全部判据。
- 所有论文先 arXiv，preprint 与投稿同日。
- 任何工业合作不接受 "embargo > 12 months" 条款。

---

## 14. 与你过去 / 当前工作的迁移路径

| 资产 | 在本纲领中的位置 | 行动 |
|---|---|---|
| HormonicFormer | 死亡，作为 §11.1 的负面案例 | 写一个简短的 retrospective，3 段，进 Track A 的 related work |
| Hetero-PC | Track A 的 v0 baseline | 重新跑在 §4.1 的 (A1)–(A4) 协议下，作为对照 |
| Λ-Flow (phase-1) | Track A 的 v1，部分残骸入 Track B | 保留 σ² probe 实现；删除 Ricci/Christoffel/manifold 所有词汇；论文重写为 "Heteroscedastic Per-Channel Attention Temperature"（前一份诊断中已建议） |
| Bregman roadmap | Track A 的 v2 主线 | 按前一份 roadmap 执行，作为 Track A 的 Y1 主任务 |

**资产收纳的硬约定**：在新纲领下，不允许把旧术语带过来。"covariant SDE / Ricci flow / geodesic" 在新论文中只能作为"过去尝试过但不通"的引用对象出现。

---

## 15. 一页 cheat sheet

```
THESIS:  Compute should be a function of self-estimated uncertainty,
         not of input length.

TRACKS:
  A: σ² as primitive (calibrated, bounded, cheap)
  B: σ² → dynamic compute (depth, width, reasoning, recompute)
  C: scaling laws of adaptive compute (100M → 13B)
  D: hardware/software co-design (Triton + accelerator)

DEPENDENCIES:  A → B → C, D parallel from Y2.

KILL CRITERIA:
  K1: A-M2/M4 fail  → 杀 A, 整体降级
  K2: B-M2 fail     → 杀 B, 改 framing
  K3: C-M2 fail     → "epoch-making" 论断被证伪
  K4: D 无 wall-clock 优势 → 降级为理论
  K5: 3 年内无第二组独立扩展 → 关闭

Y5 TERMINAL:
  W1: A beats S on >=7/10 benchmarks (p<0.01)
  W2: A wall-clock <= 0.7 * S on >=1 hardware
  W3: A's ECE < 50% of S's
  W4: >=2 independent groups reproduce

FORBIDDEN:
  - math-first design
  - renaming as innovation
  - toy-scale generalization
  - direction flipping in eval
  - self-referential review
  - using "paradigm shift" in writing
  - solo-author claims

MIN VIABLE CONFIG (single PI):
  Run ONLY Track A (Bregman roadmap). Track B+ requires team.

MIN COMPUTE FOR FULL PROGRAM:
  ~100,000 H100-days, ~$5M-$7M. Less → drop Track C.
```

---

## 附录 A：第一年（Y1）逐月计划

| 月 | 主要任务 | 产出 |
|---|---|---|
| M1–M2 | 执行 Bregman roadmap S0–S3 | psi.py、attention.py、单元测试、5000-step 训练 |
| M3 | Bregman roadmap S4–S6 (G3/G4/G5) | 完整 OOD 表 + Pythia-410M 验证 |
| M4 | 启动 5-mechanism unified benchmark（Track A-M1） | benchmark 框架开源 |
| M5–M6 | 跑完 Hetero-PC / Bregman / spectral / evidential / conformal 五种机制 | 完整对比表 |
| M7 | 写 P-A1 投 NeurIPS D&B 2027 | 投稿 |
| M8–M9 | A-M3：尝试 PAC-Bayes 上界（理论合作者参与） | 工作论文初稿 |
| M10–M11 | A-M4：在 Mistral-7B 上验证 scale 保留 | 数据 + 工作论文 |
| M12 | Y1 年度 review + 决定 Y2 是否启动 Track B | review 报告 + Y2 plan |

---

## 附录 B：评价者用的快速检查清单

如果你 / 评议人想在 30 分钟内判断本纲领的某个论文 / milestone 是否合格：

1. □ 该工作是否引入了一个**新的计算原语**？（§1.1 第 1 项）
2. □ 优势是否在**公开 benchmark + 至少 1 个独立 baseline** 上 measurable？（§1.1 第 2 项）
3. □ 是否禁用了"几何/范畴/物理类"修辞？（§11.2）
4. □ 是否报告了 wall-clock，而不仅是 FLOPs？（§5.3, §7.3）
5. □ 是否给出了 kill criteria 在 Y5 的位置？（§10）
6. □ 是否承认了至少 1 个 negative result？（§9.3 分支）
7. □ 是否有 ≥ 2 作者 + 外部 review？（§11.7, §13.1）

7/7 通过：合格。少于 5/7：退回重写。

---

**纲领结束。**

> 一句话留给未来读这份文档的你（或下一个 PI）：
> 这份纲领的价值不在于"如果跑完会出一个跨时代成果"——那是 §10 的赌注。
> 它的真实价值在于：**它写下了一套即使全输也不丢人的研究伦理**：
> 押注一个明确的论断、给每一条路线设杀死阈值、提前公开 negative result、
> 不让漂亮数学绑架实验、把"跨时代"留给历史评价而不是自我宣告。
>
> 这种纪律本身比任何具体技术贡献都更跨时代。
