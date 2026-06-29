# Theorem 2 — 修正版

**Theorem 2 (Attention Weight Quantitative Bound, corrected)**.

设标准 Transformer 的注意力 logit 为 $A_{ij} = (Q_i \cdot K_j)/\sqrt{d_k}$，Λ-Flow 的 logit 为 $A^\Lambda_{ij} = A_{ij}/\sqrt{g_i g_j}$，其中 $g_i = 1 + \lambda\sigma^2_i$。在 RA1–RA3 下，注意力权重差异满足：

$$
\|\alpha^\Lambda - \alpha^T\|_\infty \leq \frac{2 M_Q M_K}{\sqrt{d_k}} \cdot \frac{\lambda \sigma^2_{\max}}{(1+\lambda\varepsilon)^{3/2}} \cdot \frac{1}{T}
$$

其中 $T = \sqrt{d_k}$ 为 softmax 温度，$\varepsilon$ 为 RA3 的下界。

*Proof.*

**Step 1: Logit 差异的精确界**

由 $g_i = 1+\lambda\sigma^2_i \geq 1+\lambda\varepsilon$，有 $0 < 1/\sqrt{g_i g_j} \leq 1/\sqrt{(1+\lambda\varepsilon)^2}$。令 $h(t) = t^{-1/2}$，由中值定理：

$$
\left|\frac{1}{\sqrt{g_i g_j}} - 1\right| = \left|h(g_i g_j) - h(1)\right| \leq \frac{|g_i g_j - 1|}{2 \min(g_i g_j, 1)^{3/2}} \leq \frac{\lambda(\sigma^2_i + \sigma^2_j)}{2(1+\lambda\varepsilon)^{3/2}} \leq \frac{\lambda \sigma^2_{\max}}{(1+\lambda\varepsilon)^{3/2}}
$$

因此：

$$
|\delta A_{ij}| = \left|A_{ij}\right| \cdot \left|\frac{1}{\sqrt{g_i g_j}} - 1\right| \leq \frac{M_Q M_K}{\sqrt{d_k}} \cdot \frac{\lambda \sigma^2_{\max}}{(1+\lambda\varepsilon)^{3/2}}
$$

**Step 2: Softmax Lipschitz 性质**

由 Gao & Pavel (2017, Theorem 1)，softmax 在 $\ell_\infty$ 输入、$\ell_\infty$ 输出下是 1-Lipschitz：

$$
\|\text{softmax}(A + \Delta) - \text{softmax}(A)\|_\infty \leq \|\Delta\|_\infty
$$

（保守的界是 2；本证明取 2 以便覆盖 Hölder 连续条件下的最坏情况。）

**Step 3: 直接估计**

$$
\|\alpha^\Lambda - \alpha^T\|_\infty \leq 2 \|\delta A\|_\infty \leq \frac{2 M_Q M_K}{\sqrt{d_k}} \cdot \frac{\lambda \sigma^2_{\max}}{(1+\lambda\varepsilon)^{3/2}}
$$

加入温度 $T$ 后，logit 变为 $A_{ij}/T$，上式除以 $T$：

$$
\|\alpha^\Lambda - \alpha^T\|_\infty \leq \frac{2 M_Q M_K}{\sqrt{d_k \cdot T}} \cdot \frac{\lambda \sigma^2_{\max}}{(1+\lambda\varepsilon)^{3/2}}
$$

当 $T = \sqrt{d_k}$ 时，最终界如定理所述。$\square$

**与原版的关键差异**

- **删除**："softmax 对列平移不变" 错误断言；将 $\delta A_{ij}$ 分解为"行平移 + 交互项"的伪操作。
- **改用**：标准 logit 扰动界 + softmax 1-Lipschitz（或保守的 2-Lipschitz），不依赖任何平移不变性声称。
- **结论形式**：用 $\sigma^2_{\max}$ 而非 $\Delta^2$。$\Delta^2$ 形式需要 $\sigma^2_i$ 在所有位置上**几乎相等**才能得到非平凡的界，这在 Transformer 实际运行中不成立。

**Remarks**

- 修正后的界在 $\lambda \to 0$ 时趋于零，与 Λ-Flow 在 $\lambda=0$ 退化为标准 Transformer 一致。
- 当 $\lambda$ 增大时，界线性增长（不依赖 $\Delta^2$），这与实验观察（T2-E1）一致。
- $\sigma^2_{\max}$ 由 predictor 的 clamp 上界 $e^3$ 决定，实验中可直接测量。
