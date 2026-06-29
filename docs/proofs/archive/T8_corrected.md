# Theorem 8 — 修正版（对角→全度量误差界）

**Theorem 8 (Diagonal-to-Full Metric Error Bound, corrected)**.

设 $g^\text{full} = g^\text{diag} + \delta E$，其中 $E$ 是仅含非对角元的对称矩阵，$\|E\|_\infty \leq \|g^\text{diag}\|_\infty$，且满足 RA3 非退化性 $g^\text{diag} \geq (1+\lambda\varepsilon) I$。则对任意 $x, y \in \mathcal{M}$：

**(a) 距离误差（基于 Rauch 比较）**：
$$
|d_{g^\text{full}}(x,y) - d_{g^\text{diag}}(x,y)| \leq C_\text{geo} \cdot \delta \cdot D \cdot d_{g^\text{diag}}(x,y)
$$

其中 $C_\text{geo}$ 仅依赖于 $D$、曲率上界 $\overline{K}$ 和 $1+\lambda\varepsilon$。

**(b) 体积误差**（修正阶数）：
$$
\frac{|\text{Vol}_{g^\text{full}}(\mathcal{M}) - \text{Vol}_{g^\text{diag}}(\mathcal{M})|}{\text{Vol}_{g^\text{diag}}(\mathcal{M})} \leq C_\text{vol} \cdot \left(\frac{\lambda \|E\|_F}{(1+\lambda\varepsilon)}\right)^2
$$

即一阶项为零，相对误差为 $O(\delta^2)$。

**(c) Ricci 曲率误差**（基于曲率变分）：
$$
\|\text{Ric}(g^\text{diag}) - \text{Ric}(g^\text{full})\|_\infty \leq C_\text{Ric} \cdot \max(\|E\|_\infty, \|\nabla E\|_\infty, \|\nabla^2 E\|_\infty)
$$

**与原版的关键差异**

| 维度 | 原版 | 修正版 |
|------|------|--------|
| 距离不等式 | $\lvert d_{g_1}-d_{g_2}\rvert \leq \|g_1^{-1}-g_2^{-1}\|_{\rm op}\cdot\text{diam}$（**错误**） | 改为 Rauch 比较定理的相对误差界 |
| 体积误差阶 | $O(\delta)$（**错误**） | $O(\delta^2)$（一阶迹为零） |
| Ricci 误差 | 仅为断言 | 显式依赖 $\|E\|, \|\nabla E\|, \|\nabla^2 E\|$ |

*Proof Sketch.*

**(a) 距离误差**：测地线 $\gamma$ 的长度差可写为：
$$
|L_{g^\text{full}}(\gamma) - L_{g^\text{diag}}(\gamma)| \leq \frac{1}{2} \int_0^1 \frac{\|\delta E_{\mu\nu} \dot\gamma^\mu \dot\gamma^\nu\|}{\sqrt{\det g}} d\ell \leq \frac{\lambda \|E\|_\infty D}{2(1+\lambda\varepsilon)} \cdot L_{g^\text{diag}}(\gamma)
$$

在曲率上界 $\overline{K}$ 下，Rauch 比较定理给出 $L_{g^\text{full}} / L_{g^\text{diag}}$ 的相对偏差受 $\overline{K}, D$ 控制（参考 Chavel, *Riemannian Geometry*, Ch. 2）。具体常数 $C_\text{geo}$ 取决于紧致流形的几何细节。

**(b) 体积误差**：由 $\det(I + M) = 1 + \text{tr}(M) + \frac{1}{2}(\text{tr}(M)^2 - \text{tr}(M^2)) + O(\|M\|^3)$，
此处 $M = \delta (g^\text{diag})^{-1} E$。因为 $E$ 仅含非对角元，$\text{tr}(M) = 0$，故一阶项为零，相对误差为 $O(\|M\|_F^2) = O(\delta^2)$。

**(c) Ricci 误差**：由 Besse, *Einstein Manifolds*, Ch. 1，Ricci 张量作为度量及其一、二阶导数的函数是 $C^0$ 的，曲率变分的 Lipschitz 常数显式依赖于 $D$ 和曲率上界。具体推导依赖 Christoffel 符号的变分公式，留作附录。$\square$

**Reference**

- Chavel, *Riemannian Geometry: A Modern Introduction*, 2nd ed., Cambridge, 2006. Ch. 2 (Rauch comparison).
- Besse, *Einstein Manifolds*, Springer, 1987. Ch. 1 (curvature variational formulas).
- Weyl 不等式：Horn & Johnson, *Matrix Analysis*, 2nd ed., Cambridge, 2013. Thm 8.1.5.
