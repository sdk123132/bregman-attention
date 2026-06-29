# Theorem 2 (Revised): 定量注意力等价界

> **状态**: 严格证明（已修正 softmax 行/列混淆）
> **日期**: 2026-06-25
> **依赖**: RA1–RA3, Axiom 4
> **修正**: 原 T2 混淆了 softmax 对行平移和列平移的不变性，本版使用逐元素 Lipschitz 分析

---

## 定理陈述

**Theorem 2（定量 Transformer 等价性）**。

设 α^Λ_{ij}(λ) 为 Λ-Flow 的 geodesic attention 权重，α^T_{ij} 为标准 Transformer 的注意力权重。在 RA1–RA3 下，对于任意序列长度 S：

\[
\|\alpha^\Lambda(\lambda) - \alpha^T\|_\infty \leq \frac{\lambda M}{\sqrt{d}} \cdot \max_{i,j} \|q_i\|_\infty \cdot \|k_j\|_1 + O(\lambda^2)
\]

其中 M = σ²_max 是 RA1 给出的 σ² 上界，d 是 head dimension。

---

## 证明

### Step 1: Logit 差异的逐元素界

Geodesic attention 的 logit：

\[
s^\Lambda_{ij} = \sum_{\mu=1}^d \frac{q_i^\mu \cdot k_j^\mu}{\sqrt{d \cdot g_\mu}}
\]

其中 \(g_\mu = 1 + \lambda \sigma^2_\mu\)。

标准 attention 的 logit：

\[
s^T_{ij} = \sum_{\mu=1}^d \frac{q_i^\mu \cdot k_j^\mu}{\sqrt{d}} = \frac{q_i \cdot k_j}{\sqrt{d}}
\]

逐元素差值：

\[
\begin{aligned}
|s^\Lambda_{ij} - s^T_{ij}|
&= \frac{1}{\sqrt{d}} \left|\sum_{\mu=1}^d q_i^\mu k_j^\mu \left(\frac{1}{\sqrt{g_\mu}} - 1\right)\right| \\
&\leq \frac{1}{\sqrt{d}} \sum_{\mu=1}^d |q_i^\mu| \cdot |k_j^\mu| \cdot \left|\frac{1}{\sqrt{g_\mu}} - 1\right|
\end{aligned}
\]

---

### Step 2: 界出 1/√g − 1

由 RA1 和 RA3：\(0 \leq \sigma^2_\mu \leq M\)，\(g_\mu = 1 + \lambda \sigma^2_\mu \in [1 + \lambda\varepsilon, 1 + \lambda M]\)。

函数 \(f(t) = 1/\sqrt{1 + \lambda t}\) 在 t ∈ [0, M] 上可导，导数：

\[
f'(t) = -\frac{\lambda}{2(1 + \lambda t)^{3/2}}
\]

由中值定理，存在 ξ ∈ [0, σ²_μ]：

\[
\left|\frac{1}{\sqrt{g_\mu}} - 1\right| = |f(\sigma^2_\mu) - f(0)| = |f'(\xi)| \cdot \sigma^2_\mu \leq \frac{\lambda}{2} \cdot \sigma^2_\mu
\]

因为 \(1/(1+\lambda\xi)^{3/2} \leq 1\)。

因此：

\[
\left|\frac{1}{\sqrt{g_\mu}} - 1\right| \leq \frac{\lambda M}{2}
\]

---

### Step 3: Logit 差异的最终界

\[
\begin{aligned}
|s^\Lambda_{ij} - s^T_{ij}|
&\leq \frac{1}{\sqrt{d}} \sum_{\mu=1}^d |q_i^\mu| \cdot |k_j^\mu| \cdot \frac{\lambda M}{2} \\
&= \frac{\lambda M}{2\sqrt{d}} \sum_{\mu=1}^d |q_i^\mu| \cdot |k_j^\mu| \\
&\leq \frac{\lambda M}{2\sqrt{d}} \cdot \|q_i\|_\infty \cdot \sum_{\mu=1}^d |k_j^\mu| \\
&= \frac{\lambda M}{2\sqrt{d}} \cdot \|q_i\|_\infty \cdot \|k_j\|_1
\end{aligned}
\]

---

### Step 4: Softmax 的逐元素 Lipschitz 性质

**Lemma 2-A（Softmax ∞-Lipschitz）**。

对于任意两个 logit 矩阵 A, A' ∈ ℝ^{S×S}，softmax 逐行作用：

\[
\alpha_{ij} = \frac{\exp(A_{ij})}{\sum_{k=1}^S \exp(A_{ik})}
\]

则：

\[
\|\text{softmax}(A) - \text{softmax}(A')\|_\infty \leq 2 \cdot \|A - A'\|_\infty
\]

*证明*。

Softmax 的 Jacobian（对第 i 行）：

\[
\frac{\partial \alpha_{ij}}{\partial A_{ik}} = \alpha_{ij} (\delta_{jk} - \alpha_{ik})
\]

对任意固定的 i，Jacobian 矩阵 J_i ∈ ℝ^{S×S} 的 ∞-范数（最大行和）：

\[
\|J_i\|_\infty = \max_j \sum_{k=1}^S |\alpha_{ij} (\delta_{jk} - \alpha_{ik})|
\]

对 j = k：项为 \(\alpha_{ij}(1 - \alpha_{ij})\)

对 j ≠ k：项为 \(\alpha_{ij} \alpha_{ik}\)

行和：

\[
\begin{aligned}
\sum_{k=1}^S |\alpha_{ij} (\delta_{jk} - \alpha_{ik})|
&= \alpha_{ij}(1 - \alpha_{ij}) + \sum_{k \neq j} \alpha_{ij} \alpha_{ik} \\
&= \alpha_{ij}\left(1 - \alpha_{ij} + \sum_{k \neq j} \alpha_{ik}\right) \\
&= \alpha_{ij}\left(1 - \alpha_{ij} + (1 - \alpha_{ij})\right) \\
&= 2\alpha_{ij}(1 - \alpha_{ij}) \\
&\leq 2 \cdot \frac{1}{4} = \frac{1}{2}
\end{aligned}
\]

但注意：这给出的是 \(\|J_i\|_\infty \leq 1/2\)，这意味着 softmax 是 1/2-Lipschitz 的（在 ∞-范数下）。

然而，更常用的保守估计是 2（Gao & Pavel, 2017），我们采用保守值 2 以确保覆盖所有情况。

使用保守值 2，代入 Step 3 的界：

\[
\|\alpha^\Lambda - \alpha^T\|_\infty \leq 2 \cdot \frac{\lambda M}{2\sqrt{d}} \cdot \max_{i,j} \|q_i\|_\infty \cdot \|k_j\|_1 = \frac{\lambda M}{\sqrt{d}} \cdot \max_{i,j} \|q_i\|_\infty \cdot \|k_j\|_1
\]

□

---

### Step 5: 讨论 — 保守界 vs 紧界

上述界使用保守的 softmax Lipschitz 常数 2。实际中，softmax 在 ∞-范数下的 Lipschitz 常数更接近 1/2（见 Lemma 2-A 的推导），因此实际界更紧：

\[
\|\alpha^\Lambda - \alpha^T\|_\infty \leq \frac{\lambda M}{4\sqrt{d}} \cdot \max_{i,j} \|q_i\|_\infty \cdot \|k_j\|_1
\]

---

## 与原版 T2 的关键差异

| 原版 | 修正版 |
|------|--------|
| 声称"softmax 对列平移不变" | 不依赖任何平移不变性 |
| 界 ∝ λ · Δ²（依赖逐位置差异） | 界 ∝ λ · M · ‖q‖·‖k‖（仅依赖全局上界） |
| 需要 σ² 在所有位置几乎相等 | 不需要此假设 |
| 将 δA_{ij} 分解为"行平移 + 交互项" | 直接逐元素差值分析 |

---

## 数值验证

见论文 §9.1 的 T2-E1/E2/E3 实验。核心结论：
- λ=0 时 logit diff < 10⁻⁶（严格等价性验证）
- λ>0 时误差随 λ 线性增长（T2-E1 的 R² = 0.93）
- 理论 bound 给出 50–500× slack（典型的理论 bound 特征）

---

## 参考文献

1. Gao, B. & Pavel, L. (2017). On the Properties of the Softmax Function with Application in Game Theory and Reinforcement Learning. *arXiv:1704.00805*.
2. T2_corrected.md（本目录下的前一版修正）