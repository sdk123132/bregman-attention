# 扩散模型的 Wasserstein 几何：第一性原理推导

> **文档状态**：理论基础 v0.1
> **日期**：2026-06-28
> **目标**：从 Otto 微积分出发，严格推导扩散模型的几何基础，识别可攻击的理论 gap
> **诚实原则**：已知结果标注引用，新推导标注 [新]，困难/开放问题明确声明

---

## 第一部分：Wasserstein 空间的黎曼结构（Otto 微积分）

### 1.1 概率测度空间与 Wasserstein 距离

**定义 1.1**（概率测度空间）。设 $\mathcal{P}_2(\mathbb{R}^d)$ 为 $\mathbb{R}^d$ 上具有有限二阶矩的概率测度集合：

$$\mathcal{P}_2(\mathbb{R}^d) = \left\{ \rho \in \mathcal{P}(\mathbb{R}^d) \;\Big|\; \int_{\mathbb{R}^d} |x|^2 \, d\rho(x) < \infty \right\}$$

**定义 1.2**（2-Wasserstein 距离）。对 $\rho_0, \rho_1 \in \mathcal{P}_2(\mathbb{R}^d)$：

$$W_2^2(\rho_0, \rho_1) = \inf_{\gamma \in \Pi(\rho_0, \rho_1)} \int_{\mathbb{R}^d \times \mathbb{R}^d} |x - y|^2 \, d\gamma(x, y)$$

其中 $\Pi(\rho_0, \rho_1)$ 是所有边缘为 $\rho_0, \rho_1$ 的耦合。由 Brenier 定理（1991），最优耦合由传输映射 $T$ 给出：$y = T(x)$，且 $T = \nabla \varphi$ 为某个凸函数 $\varphi$ 的梯度。

> **引用**：Brenier (1991), "Polar factorization and monotone rearrangement of vector-valued functions", *Comm. Pure Appl. Math.* 44(4):375–417.

### 1.2 Benamou-Brenier 动态公式

**定理 1.3**（Benamou-Brenier 2000）。Wasserstein 距离有等价的动态表示：

$$W_2^2(\rho_0, \rho_1) = \inf_{\substack{\rho: [0,1] \to \mathcal{P}_2 \\ v: [0,1] \times \mathbb{R}^d \to \mathbb{R}^d}} \int_0^1 \int_{\mathbb{R}^d} |v(t, x)|^2 \, \rho(t, x) \, dx \, dt$$

约束为连续性方程：

$$\partial_t \rho + \nabla \cdot (\rho \, v) = 0, \quad \rho(0) = \rho_0, \quad \rho(1) = \rho_1$$

**意义**：这个动态公式是 Otto 微积分的出发点——它把 $W_2$ 表达为"路径长度"的极小化，其中路径长度由动能 $\int |v|^2 \rho \, dx$ 定义。

> **引用**：Benamou & Brenier (2000), "A computational fluid mechanics solution to the Monge-Kantorovich mass transfer problem", *Numer. Math.* 84(3):375–393.

### 1.3 切空间与 Otto 内积

**Otto 的核心洞见**（Otto 2001）：$\mathcal{P}_2(\mathbb{R}^d)$ 在 $W_2$ 下形式上是一个黎曼流形。

**切向量的表示**。给定 $\rho \in \mathcal{P}_2$，一条路径 $\rho(t)$ 在 $t = 0$ 处的切向量为 $\sigma = \partial_t \rho|_{t=0}$。由质量守恒，$\int \sigma \, dx = 0$。

通过连续性方程 $\sigma = -\nabla \cdot (\rho \, v)$，切向量可以表示为速度场 $v$。但 $v$ 不唯一：$v$ 和 $v + w$ 给出相同的 $\sigma$ 当且仅当 $\nabla \cdot (\rho \, w) = 0$。

**Otto 的选择**：在所有给出相同 $\sigma$ 的 $v$ 中，选取最小 $L^2(\rho)$ 范数者。这等价于选取 $v$ 为梯度场：

$$v = -\nabla \phi, \quad \text{其中 } -\nabla \cdot (\rho \, \nabla \phi) = \sigma$$

这是加权 Poisson 方程，在合理正则性下有唯一解（up to constant）。

**定义 1.4**（Otto 内积）。对两个切向量 $\sigma_1, \sigma_2 \in T_\rho \mathcal{P}_2$，设 $\phi_1, \phi_2$ 满足 $-\nabla \cdot (\rho \, \nabla \phi_i) = \sigma_i$，则：

$$\boxed{\langle \sigma_1, \sigma_2 \rangle_\rho^{Otto} = \int_{\mathbb{R}^d} \nabla \phi_1 \cdot \nabla \phi_2 \, \rho \, dx}$$

等价地，用算子记号：$\langle \sigma_1, \sigma_2 \rangle_\rho^{Otto} = \langle \sigma_1, (-\nabla \cdot \rho \nabla)^{-1} \sigma_2 \rangle_{L^2}$。

> **引用**：Otto (2001), "The geometry of dissipative evolution equations", *Comm. Pure Appl. Math.* 54(7):839–870.

### 1.4 Otto 度量 vs Fisher-Rao 度量（关键纠正）

**这是一个容易混淆的关键点**。Otto 度量和 Fisher-Rao 信息度量是**不同的黎曼结构**：

| | Otto 度量 | Fisher-Rao 度量 |
|---|---|---|
| 公式 | $\int \nabla \phi_1 \cdot \nabla \phi_2 \, \rho \, dx$ | $\int \frac{\sigma_1 \, \sigma_2}{\rho} dx$ |
| 算子形式 | $H^{-1}_\rho$（负 Sobolev） | $L^2(\rho^{-1})$ |
| 几何意义 | 传输代价 | 信息含量 |
| 来源 | Otto (2001) | Fisher (1925), Rao (1945) |

**验证**（尺度参数族，$\rho_\sigma = \mathcal{N}(0, \sigma^2)$）：

- Otto 度量 = $1$（因为 $W_2^2(\mathcal{N}(0,\sigma^2), \mathcal{N}(0,\sigma'^2)) = (\sigma - \sigma')^2$）
- Fisher-Rao 度量 = $2/\sigma^2$（标准统计结果）

**它们不相等**。Otto 度量对应 $H^{-1}_\rho$，Fisher-Rao 对应 $L^2(\rho^{-1})$。仅在退化情形重合。

> **引用**：
> - Takatsu (2011), "Wasserstein geometry of Gaussian measures", *Osaka J. Math.* 48(4) — Gaussian 流形上 Otto vs Fisher 的显式比较。
> - Chizat-Peyré-Schmitzer-Vialard (2018), *Found. Comput. Math.* 18:1–44 — Otto($H^{-1}$) 与 Fisher($L^2$) 的插值（WFR 度量）。

**与 LambdaFlow 的关系**：LambdaFlow 用的 $g_{\mu\nu} = \delta_{\mu\nu}(1 + \lambda \sigma^2_\mu)$ 是**参数空间的 Fisher 型度量**，不是 Otto 度量。这是两个不同的几何框架。

---

## 第二部分：Fokker-Planck 方程作为熵梯度流

### 2.1 相对熵泛函

**定义 2.1**（相对熵）。设 $\pi$ 为参考测度（通常取 $\pi = \mathcal{N}(0, I)$），$\rho \in \mathcal{P}_2$：

$$H(\rho \mid \pi) = \int_{\mathbb{R}^d} \rho \log \frac{\rho}{\pi} \, dx = \text{KL}(\rho \| \pi)$$

### 2.2 Wasserstein 梯度的定义

**定义 2.2**（Wasserstein 梯度）。泛函 $F: \mathcal{P}_2 \to \mathbb{R}$ 的 Wasserstein 梯度 $\nabla_W F(\rho) \in T_\rho \mathcal{P}_2$ 定义为：对所有 $\sigma \in T_\rho \mathcal{P}_2$，

$$\langle \nabla_W F(\rho), \sigma \rangle_\rho^{Otto} = dF(\rho)[\sigma] = \left. \frac{d}{dt} \right|_{t=0} F(\rho + t\sigma)$$

### 2.3 相对熵的 Wasserstein 梯度推导

**命题 2.3**（已知结果，重新推导验证）。相对熵 $H(\rho | \pi)$ 的 Wasserstein 梯度为：

$$\nabla_W H(\rho | \pi) = -\nabla \cdot \left(\rho \, \nabla \log \frac{\rho}{\pi}\right)$$

**推导**：

**步骤 1**：计算一阶变分。

$$dH(\rho|\pi)[\sigma] = \int \left(\log \frac{\rho}{\pi} + 1\right) \sigma \, dx$$

由于 $\sigma$ 保持质量守恒（$\int \sigma \, dx = 0$），常数项消失：

$$dH(\rho|\pi)[\sigma] = \int \log \frac{\rho}{\pi} \, \sigma \, dx$$

**步骤 2**：用 Otto 度量表示。设 $\sigma = -\nabla \cdot (\rho \, \nabla \phi_\sigma)$，则：

$$\langle \nabla_W H, \sigma \rangle_\rho^{Otto} = \int \nabla \phi_{\nabla_W H} \cdot \nabla \phi_\sigma \, \rho \, dx$$

需要找到 $\phi_{\nabla_W H}$ 使得：

$$\int \nabla \phi_{\nabla_W H} \cdot \nabla \phi_\sigma \, \rho \, dx = \int \log \frac{\rho}{\pi} \, \sigma \, dx$$

**步骤 3**：对右边分部积分。将 $\sigma = -\nabla \cdot (\rho \, \nabla \phi_\sigma)$ 代入：

$$\int \log \frac{\rho}{\pi} \, (-\nabla \cdot (\rho \, \nabla \phi_\sigma)) \, dx = \int \nabla \log \frac{\rho}{\pi} \cdot \nabla \phi_\sigma \, \rho \, dx$$

（假设边界项消失，即 $\rho \to 0$ 当 $|x| \to \infty$。）

**步骤 4**：比较得 $\nabla \phi_{\nabla_W H} = \nabla \log \frac{\rho}{\pi}$，即 $\phi_{\nabla_W H} = \log \frac{\rho}{\pi}$（up to constant）。

因此 Wasserstein 梯度流方程 $\partial_t \rho = -\nabla_W H(\rho | \pi)$ 给出：

$$\partial_t \rho = \nabla \cdot \left(\rho \, \nabla \log \frac{\rho}{\pi}\right) \quad \blacksquare$$

> **引用**：Jordan-Kinderlehrer-Otto (1998), *SIAM J. Math. Anal.* 29(1):253–271.

### 2.4 Fokker-Planck 方程的涌现

**推论 2.4**。取 $\pi = \mathcal{N}(0, I) = Z^{-1} e^{-|x|^2/2}$，则 $\nabla \log \pi = -x$。

展开梯度流方程：

$$\partial_t \rho = \nabla \cdot \left(\rho \, \nabla \log \rho\right) - \nabla \cdot \left(\rho \, \nabla \log \pi\right)$$

$$= \nabla \cdot (\nabla \rho) + \nabla \cdot (\rho \, x)$$

$$= \Delta \rho + \nabla \cdot (\rho \, x)$$

$$= \Delta \rho + x \cdot \nabla \rho + d \, \rho$$

这正是 **Ornstein-Uhlenbeck 过程的 Fokker-Planck 方程**：

$$\partial_t \rho = \Delta \rho + \nabla \cdot (\rho \, x)$$

对应的 SDE 为 $dx_t = -x_t \, dt + \sqrt{2} \, dW_t$。

**核心结论**：

> **OU 过程（扩散模型前向过程的最简形式）= 相对熵在 Wasserstein 空间上的梯度流。**

这不是类比，是严格的数学等价。OU 过程的每一步都在最小化 $\rho_t$ 到 $\pi$ 的相对熵，沿 Wasserstein 几何的最速下降方向。

> **引用**：Jordan-Kinderlehrer-Otto (1998)。这是 JKO 三人的核心贡献。

### 2.5 一般扩散过程的梯度流表示

**问题**：一般的前向 SDE $dx_t = f(x_t, t) \, dt + g(t) \, dW_t$ 是否总是某个泛函的 Wasserstein 梯度流？

**分析**：对应的 Fokker-Planck 方程为：

$$\partial_t \rho = -\nabla \cdot (f \, \rho) + \frac{g^2}{2} \Delta \rho$$

要使其成为 $H(\rho | \pi_V) = \int \rho \log \frac{\rho}{\pi_V} dx$（其中 $\pi_V \propto e^{-V}$）的梯度流，需要：

$$-\nabla \cdot (f \, \rho) + \frac{g^2}{2} \Delta \rho = \nabla \cdot \left(\rho \, \nabla \log \frac{\rho}{\pi_V}\right) = \frac{g^2}{2} \Delta \rho + \nabla \cdot (\rho \, \nabla V)$$

比较得：$f = -\frac{g^2}{2} \nabla V$ 且 $g$ 为常数。

**结论**：只有当漂移项 $f$ 是某个势函数 $V$ 的梯度场，且扩散系数 $g$ 为常数时，Fokker-Planck 才是相对熵梯度流。一般的扩散模型前向过程**不满足**这个条件（如 $g(t)$ 随时间变化）。

**[新] 推论**：标准扩散模型的前向过程 $dx_t = -\frac{1}{2}\beta(t) x_t \, dt + \sqrt{\beta(t)} \, dW_t$（VPSDE）不是严格的 Wasserstein 梯度流，因为 $g(t) = \sqrt{\beta(t)}$ 随时间变化。但可以理解为**时间依赖的 Wasserstein 梯度流**——在每个瞬时 $t$，它沿 $H(\rho_t | \pi_t)$ 的梯度方向移动，其中 $\pi_t$ 也是时变的。

---

## 第三部分：扩散模型的几何重构

### 3.1 前向过程 = 熵增过程

**前向 SDE**（Song et al. 2021，一般形式）：

$$dx_t = f(x_t, t) \, dt + g(t) \, dW_t, \quad t \in [0, T]$$

**几何解读**：

| 扩散模型概念 | Wasserstein 几何对应 |
|---|---|
| 前向过程 $\rho_0 \to \rho_T$ | $\mathcal{P}_2$ 空间上的一条路径 |
| OU 前向过程 | $H(\rho \| \pi)$ 的梯度流（最速熵增） |
| 一般前向过程 | 时间依赖的梯度流（近似） |
| 终态 $\rho_T \approx \mathcal{N}(0, I)$ | 熵最大点（Wasserstein 空间的"原点"） |

### 3.2 反向过程 = 测地线回溯的近似

**反向 SDE**（Anderson 1982）：

$$dx_t = \left[f(x_t, t) - g^2(t) \, \nabla \log \rho_t(x_t)\right] dt + g(t) \, d\bar{W}_t$$

**关键观察**：反向过程的漂移项包含 $\nabla \log \rho_t$，即 **score function**。

**Wasserstein 几何解读**：

由命题 2.3，$\nabla \log \frac{\rho}{\pi}$ 是相对熵 Wasserstein 梯度的切向量表示。因此：

$$\nabla \log \rho_t = \nabla \log \frac{\rho_t}{\pi} + \nabla \log \pi$$

- $\nabla \log \frac{\rho_t}{\pi}$：Wasserstein 梯度方向（熵减方向）
- $\nabla \log \pi = -x$：OU 漂移方向（熵增方向）

反向 SDE 的漂移项 $f - g^2 \nabla \log \rho_t$ 可以理解为：**前向漂移 $f$ 减去 score 的贡献**，即"逆前向"。

**[新] 命题 3.1**。在 OU 过程的特殊情形（$f = -x, g = \sqrt{2}$）下，反向 SDE 的漂移项为：

$$-x - 2 \nabla \log \rho_t = -x - 2\nabla \log \frac{\rho_t}{\pi} + 2x = x - 2\nabla \log \frac{\rho_t}{\pi}$$

其中 $x$ 是 OU 漂移（指向 $\pi$），$-2\nabla \log \frac{\rho_t}{\pi}$ 是逆 Wasserstein 梯度（指向 $\rho_0$）。反向过程是这两个力的叠加。

### 3.3 Score function 的切空间地位

**定理 3.2**（已知，重新表述）。Score function $s^*(x, t) = \nabla_x \log \rho_t(x)$ 是 Wasserstein 切空间 $T_{\rho_t} \mathcal{P}_2$ 中的元素。

具体地，设 $\phi_t = \log \frac{\rho_t}{\pi}$，则 $s^* = \nabla \phi_t + \nabla \log \pi = \nabla \phi_t - x$。其中 $\nabla \phi_t$ 是 Wasserstein 切向量（梯度场），$-x$ 是 OU 漂移。

**关键性质**：真实 score $s^*$ 是**保守场**（无旋场），因为它是标量函数 $\log \rho_t$ 的梯度：

$$\nabla \times s^* = \nabla \times \nabla \log \rho_t = 0 \quad \text{（恒等式）}$$

**这是攻击点 A 的数学基础**。

---

## 第四部分：攻击点 A — Score 的协变本质与 Helmholtz 修正

### 4.1 保守场条件的破坏

**事实**（实验观察）。训练好的 score 网络 $s_\theta(x, t)$ 一般**不满足** $\nabla \times s_\theta = 0$。

**原因**：

1. Score matching 损失 $\mathcal{L}_{DSM}(\theta) = \mathbb{E}[\|s_\theta - \nabla \log \rho_t\|^2]$ 只在 $L^2$ 意义下拟合 score
2. 普通 U-Net/ResNet 架构的雅可比矩阵 $\partial s_{\theta, i} / \partial x_j$ **没有对称性约束**
3. 旋度方向（非梯度方向）的误差**不被损失函数惩罚**

> **引用**：Salimans & Ho (2022), "Should EBMs Model the Energy or the Score?", NeurIPS Score-Based Methods Workshop — 直接实验证据，测量了 score 网络的雅可比非对称性。

### 4.2 Helmholtz 分解

**定理 4.1**（Helmholtz-Hodge 分解，经典结果）。任何足够光滑且衰减的向量场 $s: \mathbb{R}^d \to \mathbb{R}^d$（$d \geq 2$）可唯一分解为：

$$s = \nabla \phi + \nabla \times A$$

其中：
- $\nabla \phi$：无旋部分（保守场，$\nabla \times \nabla \phi = 0$）
- $\nabla \times A$：无散部分（旋度场，$\nabla \cdot (\nabla \times A) = 0$）

**应用到 score**：真实 score $s^* = \nabla \log \rho_t$ 是纯无旋部分（$\nabla \times A = 0$）。训练好的 $s_\theta$ 可能有非零旋度部分。

### 4.3 旋度惩罚目标 [新推导]

**提议**：修改训练目标为：

$$\boxed{\mathcal{L}_{curl}(\theta) = \mathcal{L}_{DSM}(\theta) + \lambda \int_0^T \mathbb{E}_{x_t \sim \rho_t} \left[\|\nabla \times s_\theta(x_t, t)\|^2\right] dt}$$

**几何动机**：在 Wasserstein 几何中，切空间 $T_\rho \mathcal{P}_2$ 只包含梯度场（保守场）。旋度部分不属于切空间，因此在 Wasserstein 意义下是"无效方向"——它不对应任何分布变化。

**严格陈述**：

**命题 4.2** [新]。设 $s^* = \nabla \log \rho_t$ 为真实 score，$s_\theta$ 为训练网络。定义旋度误差 $\omega_\theta = \nabla \times s_\theta$。则：

1. $s^*$ 是 $\mathcal{L}_{curl}$ 的全局最小值（因为 $\mathcal{L}_{DSM}(s^*) = 0$ 且 $\|\nabla \times s^*\|^2 = 0$）
2. $\mathcal{L}_{curl}(s_\theta) \geq \mathcal{L}_{curl}(s^*) = 0$ 对所有 $\theta$ 成立

**证明**：

(1) $\mathcal{L}_{DSM}(s^*) = \mathbb{E}[\|s^* - \nabla \log \rho_t\|^2] = 0$，且 $\|\nabla \times s^*\|^2 = \|\nabla \times \nabla \log \rho_t\|^2 = 0$（梯度恒无旋）。因此 $\mathcal{L}_{curl}(s^*) = 0$。

(2) $\mathcal{L}_{DSM}(\theta) \geq 0$（平方范数非负）且 $\lambda \|\omega_\theta\|^2 \geq 0$（$\lambda \geq 0$），故 $\mathcal{L}_{curl}(\theta) \geq 0 = \mathcal{L}_{curl}(s^*)$。$\square$

**诚实声明**：这只是一个**全局最小值的存在性证明**，不涉及：
- 优化景观的凸性（$\mathcal{L}_{curl}$ 一般非凸）
- 梯度下降是否收敛到 $s^*$
- 旋度惩罚是否加速收敛
- 样本复杂度是否改善

这些问题需要进一步分析，目前是**开放问题**。

**命题 4.3** [新，已修正]。旋度惩罚与 Helmholtz 投影残差的精确关系。

设 $P_{grad}$ 为 Helmholtz 投影到梯度场空间的算子。则 $P_{grad}(s_\theta) = \nabla \phi_\theta$，其中 $\phi_\theta$ 满足 $\Delta \phi_\theta = \nabla \cdot s_\theta$。

定义投影残差 $r_\theta = s_\theta - P_{grad}(s_\theta) = \nabla \times A_\theta$（纯旋度部分）。

**关键结论**：$\|\nabla \times s_\theta\|^2$ 与 $\|r_\theta\|^2$ 之间**不存在常数比例关系**，而是频率依赖的加权关系。

**推导**（Fourier 分析）：

设 $\hat{s}(k)$ 为 $s$ 的 Fourier 变换。Helmholtz 投影在 Fourier 空间中为：

$$\widehat{P_{grad}(s)}(k) = \frac{k \cdot \hat{s}(k)}{|k|^2} \, k$$

即投影到 $k$ 方向（纵向分量）。投影残差为横向分量：

$$\hat{r}(k) = \hat{s}(k) - \frac{k \cdot \hat{s}(k)}{|k|^2} \, k = \hat{s}_\perp(k)$$

因此：

$$\|r\|^2 = \int |\hat{s}_\perp(k)|^2 \, \frac{dk}{(2\pi)^d}$$

另一方面，旋度在 Fourier 空间中（以 $d = 3$ 为例）：

$$\widehat{\nabla \times s}(k) = ik \times \hat{s}(k)$$

计算模长：

$$|\widehat{\nabla \times s}(k)|^2 = |k \times \hat{s}(k)|^2 = |k|^2 |\hat{s}(k)|^2 - |k \cdot \hat{s}(k)|^2 = |k|^2 |\hat{s}_\perp(k)|^2$$

（最后一步用了 $|\hat{s}|^2 = |\hat{s}_\parallel|^2 + |\hat{s}_\perp|^2$，$k \cdot \hat{s} = |k| \hat{s}_\parallel$。）

因此：

$$\boxed{\|\nabla \times s\|^2 = \int |k|^2 \, |\hat{s}_\perp(k)|^2 \, \frac{dk}{(2\pi)^d} = \int |k|^2 \, |\hat{r}(k)|^2 \, \frac{dk}{(2\pi)^d}}$$

而：

$$\|r\|^2 = \int |\hat{r}(k)|^2 \, \frac{dk}{(2\pi)^d}$$

**关系**：

$$\|\nabla \times s\|^2 = \int |k|^2 \, |\hat{r}(k)|^2 \, dk \quad \neq \quad C \cdot \|r\|^2$$

**$d = 2$ 验证**：在 2D 中旋度是标量 $\omega = \partial_1 s_2 - \partial_2 s_1$，Fourier 变换为 $\hat{\omega}(k) = i(k_1 \hat{s}_2 - k_2 \hat{s}_1)$。直接计算：

$$|\hat{\omega}(k)|^2 = (k_1 \hat{s}_2 - k_2 \hat{s}_1)^2 = k_1^2 \hat{s}_2^2 - 2k_1 k_2 \hat{s}_1 \hat{s}_2 + k_2^2 \hat{s}_1^2$$

$$= |k|^2(\hat{s}_1^2 + \hat{s}_2^2) - (k_1 \hat{s}_1 + k_2 \hat{s}_2)^2 = |k|^2 |\hat{s}_\perp(k)|^2$$

与 3D 一致。$\square$

**推论 4.3.1** [新]。旋度惩罚是 Helmholtz 投影残差的**高频加权**版本：

$$\|\nabla \times s\|^2 = \int |k|^2 \, |\hat{r}(k)|^2 \, dk, \quad \|r\|^2 = \int |\hat{r}(k)|^2 \, dk$$

旋度惩罚以 $|k|^2$ 为权重，**更严厉地惩罚高频非保守误差**。

**物理意义**：低频的非保守误差（大尺度旋涡）被旋度惩罚较轻地惩罚，而高频的非保守误差（小尺度噪声旋度）被严厉惩罚。这与 Sobolev 范数的结构一致：$\|\nabla \times s\| \sim \|r\|_{\dot{H}^1}$（齐次 Sobolev 范数），而 $\|r\| \sim \|r\|_{L^2}$。

**对实现的影响**：

| 目标 | 惩罚形式 | 频率偏好 |
|---|---|---|
| $\|r\|^2$（投影残差） | 需解 Poisson 方程 $\Delta \phi = \nabla \cdot s$ | 均匀惩罚所有频率 |
| $\|\nabla \times s\|^2$（旋度惩罚） | 直接 autodiff | 偏向高频 |
| $\|\nabla \times s\|^2 / |k|^2$（频率均衡） | 需频域计算 | 均匀（等价于 $\|r\|^2$） |

**结论**：旋度惩罚 $\|\nabla \times s\|^2$ 和投影残差 $\|r\|^2$ **不等价**。旋度惩罚额外引入了高频偏好。这是好是坏取决于非保守误差的频率分布——如果训练误差主要在高频（小尺度），旋度惩罚更有效；如果主要在低频，旋度惩罚可能不够。

**开放问题**：训练好的 score 网络的非保守误差主要分布在什么频段？这需要实验测量。

### 4.4 实现方案

**方案 A：显式旋度惩罚**

在 $d = 2$ 时，$\nabla \times s = \partial_1 s_2 - \partial_2 s_1$，可以用 autodiff 计算。

在 $d = 3$ 时，$\nabla \times s$ 是向量，有三个分量。

在一般 $d$ 时，旋度对应于雅可比矩阵的反对称部分：$\omega_{ij} = \partial_i s_j - \partial_j s_i$，惩罚 $\sum_{i<j} \omega_{ij}^2$。

**计算代价**：对 $d$ 维输入，计算完整雅可比需要 $d$ 次反向传播（或 1 次 Hutchinson 估计）。

**方案 B：能量参数化**

强制 $s_\theta = \nabla_x E_\theta(x)$，其中 $E_\theta$ 是标量网络。自动满足保守性。

**代价**：需要一次额外的 autodiff，且 $E_\theta$ 的架构选择影响表达力。

> **引用**：Salimans & Ho (2022) 讨论了这两种方案的雏形。

### 4.5 收敛性分析（开放问题）

**已知**：

- $\mathcal{L}_{DSM}$ 的全局最小值是 $s^*$
- $\mathcal{L}_{curl}$ 的全局最小值也是 $s^*$（因为 $s^*$ 无旋）

**未知（开放问题）**：

1. 旋度惩罚是否改变优化景观的凸性？（一般不是凸的）
2. 旋度惩罚是否改善样本复杂度？（即更少样本达到同样精度）
3. 旋度惩罚是否改善生成质量（FID）？（需要实验验证）
4. 旋度惩罚与 Langevin 采样收敛性的关系？

**[新] 猜想 4.4**。旋度惩罚加速 Langevin 采样的收敛，因为保守 score 对应的真实 Fokker-Planck 方程有唯一的稳态分布，而非保守 score 可能导致错误的稳态。

**验证路径**：在 2D Gaussian mixture 上比较 $\mathcal{L}_{DSM}$ vs $\mathcal{L}_{curl}$ 训练的 score 网络的采样质量。

### 4.6 与 Flow Matching 的关系

**重要区分**：Flow Matching (Lipman et al. 2023) 学习一般向量场 $v_t(x)$，不要求保守性。这是因为 Flow Matching 的目标场（概率路径的速度场）一般**不是**梯度场。

| | Score Matching | Flow Matching |
|---|---|---|
| 学习目标 | $\nabla \log \rho_t$（保守场） | $v_t$（一般向量场） |
| 保守性 | 理论上应保守 | 不要求 |
| 旋度惩罚 | 有理论动机 | 无动机 |

**因此**：旋度惩罚只对 score-based 扩散模型有理论动机，不适用于 Flow Matching。

> **引用**：Lipman et al. (2023), "Flow Matching for Generative Modeling", ICLR.

---

## 第五部分：攻击点 B — 测地线噪声调度

### 5.1 问题陈述

**现有做法**：扩散模型的噪声调度 $\beta_t$（VPSDE）或 $\sigma(t)$（VESDE）是**启发式选择**的（线性、余弦等）。

**几何问题**：前向过程应从 $p_{\text{data}}$ 到 $\mathcal{N}(0, I)$ 走 Wasserstein 空间上的什么路径？

- **梯度流路径**：最速熵增（OU 过程走的路径）——每步局部最优，但全局不一定最短
- **测地线路径**：全局最短——但前向过程不一定是测地线

### 5.2 Gaussian 测地线（Bures 度量）

**定理 5.1**（已知）。两个 Gaussians $\mathcal{N}(\mu_0, \Sigma_0)$ 和 $\mathcal{N}(\mu_1, \Sigma_1)$ 之间的的 Wasserstein 测地线为：

$$\rho_t = \mathcal{N}(\mu_t, \Sigma_t)$$

其中：
$$\mu_t = (1-t)\mu_0 + t\mu_1$$
$$\Sigma_t = \left[(1-t)I + tT\right] \Sigma_0 \left[(1-t)I + tT\right]^T$$
$$T = \Sigma_0^{-1/2} (\Sigma_0^{1/2} \Sigma_1 \Sigma_0^{1/2})^{1/2} \Sigma_0^{-1/2}$$

**特例**：$\mu_0 = 0, \Sigma_0 = \Sigma, \mu_1 = 0, \Sigma_1 = I$：

$$\Sigma_t = \left[(1-t)\Sigma^{1/2} + tI\right]^2$$

> **引用**：Gelbrich (1990), *Math. Nachr.* 147:37–44；Bhatia-Jain-Lim (2019), *Expositiones Math.* 37(3).

### 5.3 从测地线推导噪声调度 [新推导]

**设定**：假设数据分布的 Gaussian 近似为 $\mathcal{N}(0, \Sigma_{\text{data}})$。前向过程的目标是到 $\mathcal{N}(0, I)$ 的测地线。

**测地线方差**：

$$\Sigma_t = \left[(1-t)\Sigma_{\text{data}}^{1/2} + tI\right]^2$$

对角化 $\Sigma_{\text{data}} = U \Lambda U^T$（$\Lambda = \text{diag}(\lambda_1, \ldots, \lambda_d)$）：

$$\Sigma_t = U \, \text{diag}\left(\left[(1-t)\sqrt{\lambda_i} + t\right]^2\right) U^T$$

**单维噪声调度**：第 $i$ 个主成分方向的方差为：

$$\boxed{\sigma_i^2(t) = \left[(1-t)\sqrt{\lambda_i} + t\right]^2}$$

其中 $\lambda_i$ 是 $\Sigma_{\text{data}}$ 的第 $i$ 个特征值。

**对比 OU 过程**：OU 过程的方差为 $\sigma_{OU}^2(t) = e^{-2t}\lambda_i + (1 - e^{-2t})$。

| | 测地线调度 | OU 调度 |
|---|---|---|
| 方差公式 | $[(1-t)\sqrt{\lambda_i} + t]^2$ | $e^{-2t}\lambda_i + (1-e^{-2t})$ |
| $t = 0$ | $\lambda_i$ | $\lambda_i$ |
| $t = 1$ | $1$ | $1$ |
| 路径 | 线性插值标准差 | 指数衰减方差 |
| 几何意义 | Wasserstein 测地线 | 熵梯度流 |

**[新] 命题 5.2**。测地线调度在标准差空间中是线性的：$\sigma_i(t) = (1-t)\sqrt{\lambda_i} + t$。而 OU 调度在方差空间中是线性的（对固定 $\lambda_i$）：$\sigma_i^2(t) = (1-e^{-2t})\lambda_i + (1-e^{-2t})$... 

实际上 OU 调度在方差空间也不是线性的。正确的表述是：

**测地线在 $\sqrt{\Sigma}$ 空间线性，OU 在 $\Sigma$ 空间指数衰减。**

### 5.4 VPSDE 的重新推导

**标准 VPSDE**（Ho et al. 2020）：$dx_t = -\frac{1}{2}\beta(t) x_t \, dt + \sqrt{\beta(t)} \, dW_t$

方差演化：$\sigma^2(t) = e^{-\int_0^t \beta(s) ds} \lambda + 1 - e^{-\int_0^t \beta(s) ds}$

**[新] 命题 5.3**。要使 VPSDE 的方差沿测地线演化，需要：

$$e^{-\int_0^t \beta(s) ds} \lambda + 1 - e^{-\int_0^t \beta(s) ds} = \left[(1-t)\sqrt{\lambda} + t\right]^2$$

令 $\alpha(t) = e^{-\int_0^t \beta(s) ds}$，则：

$$\alpha(t) \lambda + 1 - \alpha(t) = (1-t)^2 \lambda + 2t(1-t)\sqrt{\lambda} + t^2$$

$$\alpha(t)(\lambda - 1) + 1 = (1-t)^2 \lambda + 2t(1-t)\sqrt{\lambda} + t^2$$

**情形 1**：$\lambda \neq 1$ 时：

$$\alpha(t) = \frac{(1-t)^2 \lambda + 2t(1-t)\sqrt{\lambda} + t^2 - 1}{\lambda - 1}$$

**情形 2**：$\lambda = 1$ 时（数据在该方向已是单位方差，与目标 $\mathcal{N}(0,1)$ 一致）：

直接代入测地线公式：$\sigma^2(t) = [(1-t) \cdot 1 + t]^2 = 1$，即方差恒为 1。此时 $\alpha(t) = 1$，即 $\beta(t) = 0$——该方向不需要加噪。这与直觉一致：如果数据在该方向已是标准分布，无需扩散。

**验证边界条件**：
- $t = 0$：$\alpha(0) = \frac{\lambda - 1}{\lambda - 1} = 1$ ✓（初始无噪声）
- $t = 1$：$\alpha(1) = \frac{1 - 1}{\lambda - 1} = 0$ ✓（终态完全噪声化）
- $\alpha(t)$ 单调递减（需要验证，但对 $\lambda > 0$ 应成立）

这给出一个**依赖数据方差 $\lambda$ 的噪声调度**——不同主成分方向有不同的 $\beta(t)$。

**意义**：标准 VPSDE 用统一的 $\beta(t)$（所有方向相同），而测地线推导出**各向异性**的 $\beta(t)$。这可能是标准扩散模型在多尺度数据上效率不高的原因之一。

### 5.5 非 Gaussian 推广的困难

**困难**：真实数据分布 $p_{\text{data}}$ 不是 Gaussian，Wasserstein 测地线无法显式计算。

**近似方案**：

1. **Gaussian 近似**：用 $\hat{\Sigma}_{\text{data}}$ 代替真实协方差（已在上文推导）
2. **局部 Gaussian 近似**：在每个时间步用局部 Gaussian 近似，逐步追踪测地线
3. **数值最优传输**：用 Sinkhorn 等算法近似计算测地线

**诚实声明**：方案 2 和 3 的理论保证是开放问题。

---

## 第六部分：攻击点 C — Wasserstein 泛化界（诚实评估）

### 6.1 标准 PAC-Bayes 的结构

**定理 6.1**（标准 PAC-Bayes，McAllester 1999）。对先验 $P$、后验 $Q$、样本量 $n$：

$$\mathbb{E}_{\theta \sim Q}[R(\theta)] \leq \mathbb{E}_{\theta \sim Q}[\hat{R}(\theta)] + \sqrt{\frac{\text{KL}(Q \| P) + \log(2\sqrt{n}/\delta)}{2n}}$$

**证明的关键工具**：Change of Measure 等式（Donsker-Varadhan 变分表示）：

$$\text{KL}(Q \| P) = \sup_{f} \left\{\mathbb{E}_Q[f] - \log \mathbb{E}_P[e^f]\right\}$$

### 6.2 能否用 $W_2$ 替代 KL？

**已知**（Talagrand 1996）。对 Gaussian 测度 $\pi$，存在 transport-entropy 不等式：

$$W_2(\rho, \pi) \leq \sqrt{2 \, \text{KL}(\rho \| \pi)} \quad (T_2 \text{ 不等式})$$

**含义**：$W_2$ 是比 KL 更弱的度量（$W_2 \leq \sqrt{2 \, \text{KL}}$）。

**[新] 命题 6.2**（负面结果）。PAC-Bayes 界**不能**直接用 $W_2$ 替代 KL。

**原因**：PAC-Bayes 的证明依赖 KL 的变分表示（Donsker-Varadhan），即 $\text{KL}(Q\|P) = \sup_f \{\mathbb{E}_Q[f] - \log \mathbb{E}_P[e^f]\}$。$W_2$ **没有**类似的变分表示——它是一个 infimum（最优传输），而非 supremum（变分）。因此标准的 PAC-Bayes 证明技术无法直接迁移。

### 6.3 可能的出路与困难分析

**方向 1：Transport-Entropy 不等式 + PAC-Bayes（行不通）**

$T_2$ 不等式给出 $W_2^2 \leq 2 \, \text{KL}$，即 $\text{KL} \geq W_2^2/2$。

在 PAC-Bayes 界 $R \leq \hat{R} + \sqrt{(\text{KL} + c)/2n}$ 中，KL 在分子位置。$\text{KL} \geq W_2^2/2$ 意味着：

$$\sqrt{\frac{\text{KL} + c}{2n}} \geq \sqrt{\frac{W_2^2/2 + c}{2n}}$$

**问题**：用 $W_2^2/2$ 替代 KL 会给出一个**更小**的值，但这**不是一个有效的上界**——因为 KL $\geq W_2^2/2$，真正的 PAC-Bayes 界由 KL 决定，$W_2^2/2$ 只是 KL 的下界，不能替代 KL 作为上界。

**结论**：$T_2$ 不等式的方向（$\text{KL} \geq W_2^2/2$）与 PAC-Bayes 的需求（需要一个上界）**方向相反**，无法直接利用。

**方向 2：Wasserstein PAC-Bayes（新框架，困难）**

**[新] 猜想 6.3**。存在形如以下的 Wasserstein PAC-Bayes 界：

$$\mathbb{E}_Q[R] \leq \mathbb{E}_Q[\hat{R}] + C \cdot \frac{W_2(Q, P)}{\sqrt{n}} + \text{correction}$$

**核心困难**：PAC-Bayes 的证明依赖 KL 的 Donsker-Varadhan 变分表示：

$$\text{KL}(Q \| P) = \sup_{f} \left\{\mathbb{E}_Q[f] - \log \mathbb{E}_P[e^f]\right\}$$

这是一个 **supremum**（变分），而 $W_2$ 是一个 **infimum**（最优传输）。两者的对偶结构根本不同：

- KL 的变分表示允许我们用"最坏的 $f$"来控制期望——这正是 PAC-Bayes 需要的
- $W_2$ 的对偶是 Kantorovich 对偶：$W_2 = \sup\{\int \phi \, d\rho - \int \psi \, d\pi : \phi(x) + \psi(y) \leq |x-y|^2\}$，但这对偶的形式不直接适用于 change-of-measure

**可能的突破口**（高度投机）：

1. 如果能找到一个泛函 $F$ 使得 $W_2(Q, P) \geq F(Q) - F(P)$（某种"Wasserstein 变分表示"），则可能构造新的 PAC-Bayes 型界
2. 利用 Bobkov-Götze (1999) 的 $T_1$ 不等式（$W_1 \leq \sqrt{2\sigma^2 \text{KL}}$），可能得到更弱的但可用的界
3. 但这些路线都没有现成的工具，需要从零构建

> **相关文献**：
> - Bolley-Villani (2005), *Ann. Fac. Sci. Toulouse* — $W_2$ 与 KL 的精细关系
> - Bobkov-Götze (1999), *J. Funct. Anal.* — Transport-entropy 不等式
> - **诚实声明**：截至 2025 年 8月，我不知道有任何成功的 Wasserstein PAC-Bayes 界

### 6.4 诚实评估

| 方面 | 评估 |
|---|---|
| 理论可行性 | **低**。缺少 $W_2$ 的变分表示 |
| 与 LambdaFlow T3 的关系 | 相同问题：信息论界在中等信号下平凡 |
| 投入产出比 | **低**。可能 6 个月无结果 |
| 建议 | **暂缓**。先做攻击点 A 和 B |

---

## 第七部分：综合评估与验证清单

### 7.1 三个攻击点对比

| 攻击点 | 数学严格性 | 新颖性 | 可验证性 | 算力需求 | 推荐优先级 |
|---|:---:|:---:|:---:|:---:|:---:|
| A: 旋度惩罚 | 高 | **极高**（研究空白） | 高 | 低 | **1** |
| B: 测地线调度 | 高 | 中 | 中 | 中 | **2** |
| C: W-PAC-Bayes | 低 | 高 | 低 | 无 | **3**（暂缓） |

### 7.2 攻击点 A 的验证清单

**理论验证**：
- [ ] 严格证明命题 4.2（$\mathcal{L}_{curl}$ 的全局最小值为 $s^*$）
- [ ] 推导旋度惩罚的变分最优性条件
- [ ] 分析旋度惩罚对优化景观的影响（Hessian 谱）
- [ ] 建立旋度误差与采样误差的关系

**实验验证**：
- [ ] 2D Gaussian mixture：比较 DSM vs curl-penalized DSM 的 FID
- [ ] 测量训练后的 $\|\nabla \times s_\theta\|^2$ 随训练变化
- [ ] 比较 score 采样 vs energy-based 采样的收敛速度
- [ ] 不同 $\lambda$ 值的消融实验

**文献确认**：
- [ ] 确认 Salimans & Ho (2022) 的具体实验结果
- [ ] 搜索 2023-2026 年是否有新的 "curl penalty score matching" 工作
- [ ] 确认 Bezenac (2018) 的 Helmholtz 约束方法可否移植

### 7.3 攻击点 B 的验证清单

**理论验证**：
- [ ] 验证命题 5.3 的各向异性 $\beta(t)$ 推导
- [ ] 分析测地线调度与标准调度的 $W_2$ 距离差
- [ ] 推广到非 Gaussian 情形（至少局部 Gaussian）

**实验验证**：
- [ ] 在 Gaussian 数据上比较测地线 vs OU vs 线性调度的采样质量
- [ ] 在 CIFAR-10 上用 PCA 估计 $\Sigma_{\text{data}}$，实现各向异性调度
- [ ] 测量不同调度下的训练收敛速度

### 7.4 关键文献清单

| 文献 | 用途 | 优先级 |
|---|---|:---:|
| Otto (2001) *CPAM* | Otto 度量原始论文 | ★★★★★ |
| Jordan-Kinderlehrer-Otto (1998) *SIAM* | Fokker-Planck = 熵梯度流 | ★★★★★ |
| Villani (2009) *Old and New* | 综合参考 | ★★★★ |
| Santambrogio (2015) *OT for AM* | 应用向，最易读 | ★★★★ |
| Takatsu (2011) *Osaka J. Math.* | Gaussian 流形 Otto vs Fisher | ★★★★ |
| Salimans & Ho (2022) NeurIPS WS | Score 非保守实验证据 | ★★★★★ |
| Song et al. (2021) ICLR | Score SDE 框架 | ★★★★ |
| Lipman et al. (2023) ICLR | Flow Matching（对比） | ★★★ |
| Benamou-Brenier (2000) *Numer. Math.* | 动态 OT 公式 | ★★★ |
| Gelbrich (1990) *Math. Nachr.* | Gaussian W2 公式 | ★★★ |
| Hyvärinen (2005) JMLR | Score matching 奠基 | ★★★★ |
| Bezenac et al. (2018) JSTAT | Helmholtz 约束网络 | ★★★ |

### 7.5 与 LambdaFlow 的关系（诚实声明）

| LambdaFlow | 扩散几何 |
|---|---|
| Fisher 型度量 $g_{\mu\nu} = \delta(1+\lambda\sigma^2)$ | Otto 度量 $H^{-1}_\rho$ |
| 参数空间（有限维） | 测度空间（无穷维） |
| 对角度量（Ricci = 0） | Wasserstein 空间有非负曲率（Lott-Sturm） |
| 测地线注意力（Phase 1） | 测地线噪声调度（攻击点 B） |
| $\sigma^2$ 作为 OOD 信号 | $\nabla \log \rho$ 作为 score |

**关键区别**：LambdaFlow 的几何是**参数空间**上的（有限维），扩散模型的 Wasserstein 几何是**测度空间**上的（无穷维）。两者数学工具同源（黎曼几何），但适用对象不同。LambdaFlow 的代码（如果恢复）**不能直接迁移**，但数学经验（Christoffel 符号、测地线方程）可以迁移。

---

## 第八部分：下一步行动

### 本周
1. 下载 Otto (2001), JKO (1998), Salimans & Ho (2022) 三篇核心文献
2. 验证命题 4.2 和 5.3 的推导（找数学合作者审核）
3. 搜索 2024-2026 年 "curl penalty score" 的最新文献

### 本月
4. 在 2D Gaussian mixture 上实现旋度惩罚实验
5. 实现测地线噪声调度并与标准调度对比
6. 写出攻击点 A 的严格定理陈述（投稿级别）

### 三个月
7. 完成攻击点 A 的完整理论 + 实验论文初稿
8. 决定是否继续攻击点 B 或 C

---

> **文档结束**
> 下一步：用户审核推导 → 修正错误 → 开始实验实现
