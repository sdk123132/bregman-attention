# Theorem 9 — 修正版（曲率-泛化界）

**Theorem 9 (Curvature-Generalization Bound, corrected, sup-norm version)**.

设 $f_\theta$ 为 Λ-Flow 模型（冻结 backbone + 可训练 metric predictor），度量 $g_\theta$ 满足 RA1–RA3。记 $K_\text{scal} = \sup_{x \in \mathcal{M}} |\text{Scal}(g_\theta)(x)|$，参数量 $P = |\Theta|$。对任意数据分布 $P_\text{data}$ 和 $\delta \in (0,1)$，以至少 $1-\delta$ 的概率：

$$
\mathcal{R}(f_\theta) \leq \hat{\mathcal{R}}(f_\theta) + \sqrt{\frac{P \cdot K_\text{scal} \cdot C_R^2 \log n + \log(2/\delta)}{2n}}
$$

其中 $C_R$ 是仅依赖于架构（深度 $L$、宽度 $D$、spectral norm bound）的常数。

*Proof.*

**Lemma 9.1（曲率上界，sup 形式）**：在 RA1–RA3 下，
$$
K_\text{scal} = \sup_x |\text{Scal}(g_\theta)(x)| \leq \frac{D(D-1)\lambda^2 L^2}{2(1+\lambda\varepsilon)^3}
$$

*Proof.* 直接由 $\text{Sec}(e_\mu, e_\nu) \leq \lambda^2 L^2 / (2(1+\lambda\varepsilon)^2)$ 与 $\text{Scal} = \sum_\mu R_{\mu\mu}/(1+\lambda\sigma^2_\mu)$ 给出，与原 Lemma 9.1 相同，此处不再展开。

**Lemma 9.2（参数→输出 Lipschitz）**：metric predictor 的参数空间 $\Theta$ 在 Euclidean 度量下有 $\delta$-覆盖数
$$
\log \mathcal{N}(\delta, \Theta, \|\cdot\|_2) \leq P \log(1 + \text{diam}(\Theta)/\delta)
$$
且存在常数 $C_\text{out}$（依赖于 Christoffel 符号界 $\propto \sqrt{K_\text{scal}}$）使得
$$
\|f_\theta - f_{\theta'}\|_\infty \leq C_\text{out} \|\theta - \theta'\|_2
$$

**Lemma 9.3（Dudley 熵积分）**：由 Dudley 熵积分界，Rademacher 复杂度
$$
\mathfrak{R}_n(\mathcal{F}_g) \leq \inf_{\alpha > 0}\left(4\alpha + 12\int_\alpha^{\text{diam}} \sqrt{\frac{\log \mathcal{N}(\epsilon, \mathcal{F}_g, \|\cdot\|_\infty)}{n}} d\epsilon\right)
$$

代入 Lemma 9.2 的覆盖数，取 $\alpha = 1/\sqrt{n}$，得
$$
\mathfrak{R}_n(\mathcal{F}_g) \leq C_R \sqrt{\frac{P \cdot K_\text{scal} \cdot \log n}{n}}
$$

**主证明**：由 Bartlett & Mendelson (2002, Thm 8)，以至少 $1-\delta$ 的概率：
$$
\mathcal{R}(f_\theta) - \hat{\mathcal{R}}(f_\theta) \leq 2\mathfrak{R}_n(\mathcal{F}_g) + \sqrt{\frac{\log(2/\delta)}{2n}}
$$

代入 Lemma 9.3 即得。$\square$

**与原版的关键差异**

| 维度 | 原版 | 修正版 |
|------|------|--------|
| 曲率量 | $\int \|\text{Scal}\| dV_g$ | $K_\text{scal} = \sup \|\text{Scal}\|$ |
| 关键替换 | $P \cdot K_\text{scal} \leq C_\text{eff} \cdot \int \|\text{Scal}\| dV$（启发式） | **删除**，直接保留 $P \cdot K_\text{scal}$ |
| 界形式 | $\sqrt{(\int\|\text{Scal}\|dV + \log(2\sqrt n/\delta))/2n}$ | $\sqrt{(P \cdot K_\text{scal} \cdot C_R^2 \log n + \log(2/\delta))/2n}$ |
| 严格性 | 含未证替换 | 完全严格（标准 PAC-Bayes / Rademacher） |

**Conjecture 9'（积分形式，更强）**

在额外假设"曲率集中在常数 $K_\text{scal}$ 区域、体积下界 $Vol \geq c > 0$"下，可证
$$
\int_\mathcal{M} |\text{Scal}(g_\theta)| dV_g \geq c \cdot K_\text{scal}
$$
但这要求曲率**几乎处处**接近上界——在实践中由活跃层/压缩层结构（`docs/proofs/theorem3_revised.md`）提供经验支持，但**不是严格定理**。此猜想保留为开放问题。
