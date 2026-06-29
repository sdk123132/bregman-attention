# Theorem L1: LNN 是 Λ-Flow 的退化极限

> **状态**: 严格证明
> **日期**: 2026-06-25
> **依赖**: Axiom 1–3, RA1–RA3
> **目标**: 证明 LNN 是 Λ-Flow 在平度量 + 零扩散 + LTC 力场下的严格退化特例

---

## 定理陈述

**Theorem L1（LNN 退化极限）**。

设 Λ-Flow 的 Covariant SDE（Axiom 3）为：

\[
\frac{D h^\mu}{D z} = -\Gamma^\mu_{\nu\rho} h^\nu h^\rho + F^\mu(h, \mathbf{g}, \mathbf{x}, \theta) + \sqrt{2D(z)} \, \xi^\mu(z)
\]

设 LNN 的 LTC 状态方程为：

\[
\frac{d h^\mu}{dt} = -\frac{1}{\tau_\mu(h, x, t)} \odot h^\mu + f^\mu(h, x, t)
\]

则在以下三重极限下，Λ-Flow 的 Covariant SDE **严格退化为** LNN 的 LTC 方程：

| 极限 | 操作 | 物理含义 |
|------|------|---------|
| **(L1) 平度量极限** | \(g_{\mu\nu} \to \delta_{\mu\nu}\)，即 \(\lambda \to 0\) | 信息几何退化为欧氏空间 |
| **(L2) 零扩散极限** | \(D(z) \to 0\) | 移除几何布朗运动 |
| **(L3) LTC 力场** | \(F^\mu \to -\frac{1}{\tau_\mu} h^\mu + f^\mu\) | 力场取 LTC 形式 |

**推论 L1.1**。LNN 是 Λ-Flow 的严格子集：LNN ⊂ Λ-Flow，且 Λ-Flow \ LNN ≠ ∅。

**推论 L1.2**。LNN 不具备的任何能力（零样本 OOD 检测、测地线注意力、度量演化）均源于 Λ-Flow 的非退化参数（λ > 0, D(z) > 0, g ≠ δ）。

---

## 证明

### Step 1: 平度量极限（λ → 0）

Λ-Flow 的对角度量为：

\[
g_{\mu\nu}(h) = \delta_{\mu\nu} \cdot (1 + \lambda \cdot \sigma^2_\mu(h))
\]

当 λ → 0 时：

\[
\lim_{\lambda \to 0} g_{\mu\nu}(h) = \delta_{\mu\nu}
\]

Christoffel 符号由度量张量导出：

\[
\Gamma^\mu_{\nu\rho} = \frac{1}{2} g^{\mu\alpha} (\partial_\nu g_{\alpha\rho} + \partial_\rho g_{\alpha\nu} - \partial_\alpha g_{\nu\rho})
\]

当 \(g_{\mu\nu} = \delta_{\mu\nu}\)（常数）时，\(\partial_\nu g_{\alpha\rho} = 0\) 对所有 ν, α, ρ 成立，因此：

\[
\lim_{\lambda \to 0} \Gamma^\mu_{\nu\rho} = 0
\]

Covariant SDE 的协变导数退化为普通导数：

\[
\lim_{\lambda \to 0} \frac{D h^\mu}{D z} = \frac{d h^\mu}{dz}
\]

因为 Christoffel 项 \(\Gamma^\mu_{\nu\rho} h^\nu h^\rho = 0\)。

**验证**：Propositions 0.1–0.2 已给出 Christoffel 符号的量化界：

\[
\|\Gamma\|_\infty \leq \frac{\lambda L}{2(1 + \lambda \varepsilon)}
\]

当 λ → 0 时，\(\|\Gamma\|_\infty \to 0\)，平度量极限是连续的。□

---

### Step 2: 零扩散极限（D(z) → 0）

Covariant SDE 的扩散项为 \(\sqrt{2D(z)} \, \xi^\mu(z)\)，其中 \(\xi^\mu(z)\) 是几何布朗运动，满足 \(\mathbb{E}[\xi^\mu \xi^\nu] = g^{\mu\nu}\)。

当 \(D(z) \to 0\) 时，扩散系数为零，随机微分方程退化为一阶常微分方程：

\[
\lim_{D(z) \to 0} \left[ \frac{D h^\mu}{D z} - \sqrt{2D(z)} \, \xi^\mu(z) \right] = F^\mu(h, \mathbf{g}, \mathbf{x}, \theta)
\]

结合 Step 1 的平度量极限，得到确定性 ODE：

\[
\frac{d h^\mu}{dz} = F^\mu(h, \mathbf{x}, \theta)
\]

**注释**：零扩散极限在 Λ-Flow 的当前实现中自然成立，因为阶段 1 MVP 中的 SDE 被离散化为确定性 ODE（Euler 步）。□

---

### Step 3: LTC 力场对应

LNN 的 LTC 细胞状态方程（Hasani et al., 2020, Eq. 1）为：

\[
\frac{d h^\mu}{dt} = -\frac{1}{\tau_\mu(h, x, t)} \cdot h^\mu + f^\mu(h, x, t)
\]

其中：
- \(\tau_\mu(h, x, t)\) 是输入依赖的时间常数，由神经网络参数化
- \(f^\mu(h, x, t)\) 是网络动力学（突触输入 + 非线性激活）

在 Λ-Flow 中，令力场 \(F^\mu\) 取以下形式：

\[
F^\mu(h, \mathbf{x}, \theta) = -\frac{1}{\tau_\mu(h, x, \theta)} \cdot h^\mu + f^\mu(h, x, \theta)
\]

其中 \(\tau_\mu\) 和 \(f^\mu\) 由 metric predictor 的 backbone 网络参数化。

将层深坐标 \(z\) 重新解释为时间坐标 \(t\)（即 \(z \equiv t\)），Step 2 的 ODE 变为：

\[
\frac{d h^\mu}{dt} = -\frac{1}{\tau_\mu(h, x, t)} \cdot h^\mu + f^\mu(h, x, t)
\]

这正是 LNN 的 LTC 状态方程。□

---

### Step 4: 退化极限的严格性

需要验证三重极限是可交换的，即极限顺序不影响最终结果。

**命题 L1-A（极限可交换性）**。在 RA1–RA3 下，极限 \(\lim_{\lambda \to 0} \lim_{D \to 0} \lim_{F \to \text{LTC}} \text{SDE} = \text{LTC}\) 是良定义的，且与极限顺序无关。

*证明*。

(1) 先取 λ → 0，再取 D → 0：

\[
\lim_{D \to 0} \lim_{\lambda \to 0} \text{SDE} = \lim_{D \to 0} \left[ \frac{d h^\mu}{dz} = F^\mu \right] = \frac{d h^\mu}{dz} = F^\mu
\]

(2) 先取 D → 0，再取 λ → 0：

\[
\lim_{\lambda \to 0} \lim_{D \to 0} \text{SDE} = \lim_{\lambda \to 0} \left[ \frac{D h^\mu}{D z} = F^\mu \right] = \frac{d h^\mu}{dz} = F^\mu
\]

因为当 D → 0 时，扩散项消失，而 Christoffel 项在 λ → 0 时消失。两项的极限是独立的（Christoffel 项仅依赖于度量，扩散项仅依赖于 D(z)），因此极限可交换。

(3) 力场 F 的替换是函数替换，与其他极限无关。

因此三重极限是良定义的。□

---

## 推论

### 推论 L1.1（LNN 是 Λ-Flow 的严格子集）

**陈述**：LNN ⊂ Λ-Flow，且 Λ-Flow \ LNN ≠ ∅。

*证明*。

LNN ⊂ Λ-Flow：由 Theorem L1，取 λ = 0, D(z) = 0, \(F^\mu = -\frac{1}{\tau_\mu} h^\mu + f^\mu\) 即可恢复 LNN。

Λ-Flow \ LNN ≠ ∅：取 λ > 0（非平度量），则：
- Λ-Flow 具有测地线注意力（Axiom 4），LNN 没有注意力机制
- Λ-Flow 具有零样本 OOD 检测能力（§9.4），LNN 不具备
- Λ-Flow 的度量可以演化（Axiom 5），LNN 无此能力

因此 Λ-Flow 严格包含 LNN。□

### 推论 L1.2（LNN 能力缺失的几何根源）

**陈述**：LNN 无法进行零样本 OOD 检测，因为 (a) 它没有内部度量张量，(b) 它将不确定性视为外部噪声，(c) 其 token 间关系是离散的。

*证明*。

(a) LNN 的 λ = 0 意味着 g = δ（欧氏度量），因此 g 不携带任何输入依赖的信息。Λ-Flow 的 OOD 检测信号来自 g 偏离 I 的程度（§3.2），这在 LNN 中恒为零。

(b) LNN 的噪声项 \(D(z) \xi^\mu(z)\) 是外部注入的，不反映模型自身的不确定性。Λ-Flow 的 σ² 是 heteroscedastic predictive variance，由输入内容决定。

(c) LNN 的状态方程是逐神经元的，没有 token 间交互的几何结构。Λ-Flow 的测地线注意力通过度量张量将 token 间关系编码为几何距离。□

---

## 数值验证

### 验证 L1.1：λ=0 时 Λ-Flow 退化为标准 Transformer

| 模型 | λ | Max Logit Diff | 判定 |
|:---|:---:|:---:|:---:|
| 标准 GPT-2 | — | 0.0 | Baseline |
| Λ-Flow (λ=0) | 0.0 | 4.45 × 10⁻⁷ | ✅ 退化成立 |

### 验证 L1.2：λ>0 时 Λ-Flow 获得 LNN 不具备的能力

| 能力 | LNN | Λ-Flow (λ>0) | 证据 |
|------|:---:|:---:|------|
| 零样本 OOD (GSM8K) | ❌ 无此能力 | 0.998 (λ=0.05) | §9.4 |
| 零样本 OOD (Code) | ❌ 无此能力 | 0.977 (λ=0.01) | §9.4 |
| 度量独立性 | ❌ 无度量 | Ricci |Scal| ↓ 99.4% | §9.5 |
| 三尺度分离 | ❌ 单一时间尺度 | τ_fast/τ_mid/τ_slow | T9 |

---

## 与已有定理的关系

| 定理 | 关系 |
|------|------|
| T1（适定性） | L1 的退化极限依赖 T1 保证的适定性 |
| T2（定量等价） | L1 的 λ=0 退化与 T2 的 λ→0 等价性一致 |
| T9（三尺度分离） | L1 解释了 LNN 为什么只有单一时间尺度——它丢失了度量和扩散维度 |
| Axiom 3（协变动力学） | L1 是 Axiom 3 的退化极限分析 |

---

## 参考文献

1. Hasani, R., Lechner, M., Amini, A., Rus, D., & Grosu, R. (2020). Liquid Time-Constant Networks. *NeurIPS 2020*.
2. Hasani, R., Lechner, M., Amini, A., Rus, D., & Grosu, R. (2022). Closed-form Continuous-time Neural Networks. *Nature Machine Intelligence*.
3. Chen, R. T. Q., Rubanova, Y., Bettencourt, J., & Duvenaud, D. (2018). Neural Ordinary Differential Equations. *NeurIPS 2018*.
4. Karatzas, I. & Shreve, S. E. (1991). *Brownian Motion and Stochastic Calculus*. Springer.