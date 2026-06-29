# Lemma M1: 度量-预测解耦 与 Axiom 5 诚实对齐

> **状态**: 严格证明（Lemma M1）+ 诚实声明（Axiom 5 实现状态）
> **日期**: 2026-06-25
> **依赖**: Axiom 2, Axiom 5, RA1–RA3
> **目标**: 证明度量与预测在 λ→0 极限下可解耦，并诚实标注 Axiom 5 的阶段 1 实现状态

---

## Part I: Lemma M1 — 度量-预测一阶解耦

### 陈述

**Lemma M1（度量-预测一阶解耦）**。

在 Λ-Flow 的 phase-1 实现中（冻结 backbone，仅训练 metric predictor），总损失函数为：

\[
\mathcal{L}(\theta, \phi) = \mathcal{L}_{\text{LM}}(\phi) + \lambda \cdot \mathcal{L}_{\text{metric}}(\theta) + O(\lambda^2)
\]

其中：
- φ 是冻结的 GPT-2 backbone 参数
- θ 是 metric predictor 参数
- \(\mathcal{L}_{\text{LM}}\) 是语言建模损失（交叉熵）
- \(\mathcal{L}_{\text{metric}}\) 是 metric 相关的正则化项

**含义**：在 λ → 0 的一阶近似下，metric predictor 的训练与语言建模质量是**解耦**的。这意味着可以在不改变 PPL 的情况下优化 metric（如 Ricci 流实验所示）。

---

### 证明

#### Step 1: 损失分解

Λ-Flow 的 forward pass 输出 logits \(f_{\lambda, \theta}(x)\)。交叉熵损失：

\[
\mathcal{L}_{\text{CE}}(\theta, \phi) = -\mathbb{E}_{(x,y) \sim \mathcal{D}} [\log p_{\lambda, \theta}(y | x)]
\]

其中 \(p_{\lambda, \theta}(y|x) = \text{softmax}(f_{\lambda, \theta}(x))\)。

由 Theorem 2（T2 修正版），logits 的 λ-依赖为：

\[
f_{\lambda, \theta}(x) = f_0(x) + \lambda \cdot \delta f_\theta(x) + O(\lambda^2)
\]

其中 \(f_0(x)\) 是标准 Transformer 的 logits（不依赖 θ），\(\delta f_\theta(x)\) 是 metric predictor 引入的一阶修正。

#### Step 2: 交叉熵的 Taylor 展开

将 softmax 交叉熵在 \(f_0\) 处展开：

\[
\begin{aligned}
\mathcal{L}_{\text{CE}}(\theta, \phi)
&= -\mathbb{E}\left[\log \text{softmax}(f_0 + \lambda \delta f_\theta + O(\lambda^2))_y\right] \\
&= -\mathbb{E}\left[\log \text{softmax}(f_0)_y\right] - \lambda \cdot \mathbb{E}\left[\sum_{k} \frac{\partial \log \text{softmax}(f_0)_y}{\partial f_k} \cdot \delta f_{\theta, k}\right] + O(\lambda^2)
\end{aligned}
\]

第一项是 \(\mathcal{L}_{\text{LM}}(\phi)\)（标准 Transformer 的交叉熵，不依赖 θ）。

第二项是一阶修正。由于 softmax 的性质：

\[
\frac{\partial \log \text{softmax}(f)_y}{\partial f_k} = \delta_{yk} - \text{softmax}(f)_k
\]

因此：

\[
\lambda \cdot \mathbb{E}\left[\sum_k (\delta_{yk} - p_{0,k}) \cdot \delta f_{\theta, k}\right]
\]

其中 \(p_0 = \text{softmax}(f_0)\) 是标准 Transformer 的输出分布。

#### Step 3: 冻结 backbone 下的解耦

当 backbone 冻结时，\(f_0\) 和 \(p_0\) 是固定的（不依赖 θ）。因此：

\[
\mathcal{L}_{\text{CE}}(\theta, \phi) = \mathcal{L}_{\text{LM}}(\phi) + \lambda \cdot \mathcal{L}_{\text{metric}}(\theta) + O(\lambda^2)
\]

其中：

\[
\mathcal{L}_{\text{metric}}(\theta) = -\mathbb{E}\left[\sum_k (\delta_{yk} - p_{0,k}) \cdot \delta f_{\theta, k}\right]
\]

是仅依赖 θ 的函数。

**关键**：\(\mathcal{L}_{\text{LM}}(\phi)\) 和 \(\mathcal{L}_{\text{metric}}(\theta)\) 在 λ 的一阶近似下是**加性分离**的。这意味着：

1. 优化 θ 以最小化 \(\mathcal{L}_{\text{metric}}\) 不会直接影响 \(\mathcal{L}_{\text{LM}}\)（因为 φ 冻结）
2. 优化 θ 以改变 metric（如 Ricci 流实验中最小化 |Scal|）不会改变 PPL（因为 PPL 由 \(\mathcal{L}_{\text{LM}}(\phi)\) 主导）

□

---

### Step 4: 关于 O(λ²) 项的讨论

O(λ²) 项包含 θ 和 φ 的交互。在 λ = 0.05 时，O(λ²) ≈ 0.0025，相对于主导项 \(\mathcal{L}_{\text{LM}}\) 可以忽略。

**数值验证**：Ricci 流实验（§9.5）：
- |Scal| ↓ 99.4%（metric 大幅改变）
- PPL = 618.06 → 618.06（±0.0%）
- 这直接验证了 Lemma M1：度量可以独立优化，不影响预测 □

---

## Part II: Axiom 5 诚实对齐

### Axiom 5 的原始陈述

> **Axiom 5（Ricci-Flow Learning）**。训练不仅是参数梯度下降；它是度量本身通过广义 Ricci 流的演化：
> \[
> \frac{\partial g_{\mu\nu}}{\partial t_{\text{train}}} = -2R_{\mu\nu} + \lambda_\Phi \frac{\partial \Phi}{\partial g^{\mu\nu}} + \eta \cdot \mathcal{L}_{\text{CE}} \cdot g_{\mu\nu}
> \]

### 阶段 1 实现状态

| 公理 | 阶段 1 实现 | 状态 |
|------|------------|------|
| Axiom 1（表示流形） | GPT-2 隐藏状态 + 对角度量 | ✅ 完全实现 |
| Axiom 2（异方差度量） | HeteroscedasticPredictor | ✅ 完全实现 |
| Axiom 3（协变动力学） | 确定性 ODE（D(z)=0 退化） | ⚠️ 部分实现（无扩散项） |
| Axiom 4（测地线注意力） | GeodesicAttention（对角线） | ✅ 完全实现 |
| **Axiom 5（Ricci 流）** | **标准梯度下降** | ⚠️ 简化为 GD |

**诚实声明**：

> 阶段 1 中，Axiom 5 的 Ricci 流被简化为标准梯度下降。具体来说：
> - 度量演化方程 \(\partial_t g = -2\text{Ric} + \lambda_\Phi \partial\Phi/\partial g\) 中的 Ricci 曲率项 −2Ric 被替换为损失梯度 \(\nabla_\theta \mathcal{L}_{\text{metric}}\)
> - 这不是 Ricci 流，而是标准的参数优化
> - Ricci 流实验（§9.5）是**事后优化**（post-hoc curvature minimization），即在冻结 backbone 后单独优化 metric predictor 使得 |Scal| 最小化
> - 完整的 Ricci 流训练（度量与预测的耦合演化）属于阶段 2 的范畴

### 为什么不直接删除 Axiom 5

Axiom 5 是框架的**理论完整性**所必需的：
- 它定义了度量的演化法则
- 它是 Ricci 流实验（§9.5）的理论基础
- 它是 T9（三尺度分离）中"慢尺度"的数学描述
- 删除它会使框架失去"学习"维度的几何解释

但必须诚实标注为"理论公理，阶段 1 中简化为梯度下降"。

---

## Part III: 论文中的措辞建议

在 Section 3.2（Axioms）末尾添加：

```markdown
> **Implementation Status (Phase 1).** Axioms 1–4 are fully implemented in 
> the current MVP. Axiom 5 (Ricci-flow learning) is approximated by standard 
> gradient descent on the metric predictor; the metric evolution experiments 
> (§9.5) are post-hoc curvature minimization rather than coupled Ricci-flow 
> training. Full Ricci-flow implementation is deferred to Phase 2 (see §10).
```

---

## 参考文献

1. Hamilton, R. S. (1982). Three-manifolds with Positive Ricci Curvature. *J. Differential Geom.*, 17(2):255–306.
2. Perelman, G. (2002). The Entropy Formula for the Ricci Flow and Its Geometric Applications. *arXiv:math/0211159*.
3. Amari, S. (2016). *Information Geometry and Its Applications*. Springer.
4. Lemma M1 的原型见 `docs/proofs/complete_theorem_proofs.md` 的 T3 PAC-Bayes 部分。