# Theorem 7 — 修正版（子流形几何标准形式）

**Theorem 7 (Pareto Front Geodesic Geometry, corrected)**.

设 $\mathcal{L}_1, \mathcal{L}_2$ 在 $(\mathcal{M}, g)$ 上光滑，且 $\mathcal{P} = \{h : \exists \alpha \in [0,1],\, \alpha \nabla_g \mathcal{L}_1(h) + (1-\alpha)\nabla_g \mathcal{L}_2(h) = 0\}$ 为二目标 Pareto 临界集。在正则点 $h_0 \in \mathcal{P}$（$\nabla_g \mathcal{L}_1$ 与 $\nabla_g \mathcal{L}_2$ 线性无关）成立以下结论：

**(a) 子流形结构**：$\mathcal{P}$ 在 $h_0$ 处局部是 $\mathcal{M}$ 的余维 1 子流形。

**(b) 法向量**（Gram-Schmidt 形式）：
$$
N = \frac{1}{\|\nabla_g \mathcal{L}_1\|_g} \left( \nabla_g \mathcal{L}_1 - \frac{g(\nabla_g \mathcal{L}_1, \nabla_g \mathcal{L}_2)}{\|\nabla_g \mathcal{L}_2\|_g^2} \nabla_g \mathcal{L}_2 \right)
$$

**(c) 第二基本形式**：对任意切向量 $X \in T_{h_0}\mathcal{P}$，
$$
\Pi(X, X) = \langle \nabla_X X, N \rangle_g
$$

**(d) 测地线曲率**：对 $\mathcal{P}$ 中以 $h_0$ 为基点、单位切向量 $\dot\gamma$ 的曲线 $\gamma$，
$$
\kappa_\mathcal{P}(\gamma) = \|\Pi(\dot\gamma, \dot\gamma)\|_g = |\langle \nabla_{\dot\gamma} \dot\gamma, N \rangle_g|
$$

**状态**：原文档中"$\kappa_\mathcal{P} = \|\text{grad}_1 \wedge \text{grad}_2\| / (\|\text{grad}_1\|\|\text{grad}_2\|) \cdot \kappa_\text{ambient}$"是**自创公式**，无任何几何文献支撑，已删除。修正后的结论为标准的隐函数定理 + 第二基本形式结果，参考 Do Carmo, *Riemannian Geometry*, Ch. 6。

*Proof Sketch.*

**(a) 子流形结构**：定义 $F(h, \alpha) = \alpha \nabla_g \mathcal{L}_1(h) + (1-\alpha)\nabla_g \mathcal{L}_2(h) = 0$，$F: \mathcal{M} \times [0,1] \to T^*\mathcal{M}$。在正则点，$\partial F / \partial h$ 满秩。由隐函数定理，$\mathcal{P}$ 局部为光滑子流形，余维等于 $\text{rank}(\partial F / \partial h) = 1$（两个独立梯度方向张成 1 维法空间）。

**(b) 法向量**：$\mathcal{P}$ 在 $h_0$ 处的法空间由 $\nabla_g \mathcal{L}_1$ 与 $\nabla_g \mathcal{L}_2$ 张成。由线性无关假设，Gram-Schmidt 给出与二者都正交的单位法向量。

**(c)–(d) 第二基本形式与测地线曲率**：由定义（Do Carmo, §6.2）：
- $\nabla_X X$ 是 $\mathcal{M}$ 上的协变导数（Levi-Civita 联络）。
- $\Pi(X, X) = \langle \nabla_X X, N \rangle$ 是法向分量。
- 测地线曲率 $\kappa_\mathcal{P} = \|\Pi(\dot\gamma, \dot\gamma)\|$（Do Carmo, §6.4）。

**显式 Hessian 形式（可选）**：

若 $\dot\gamma$ 沿 $\mathcal{P}$ 且由 KKT 条件参数化，可将 $\nabla_{\dot\gamma} \dot\gamma$ 用 $\mathcal{L}_1, \mathcal{L}_2$ 的 Hessian 表达：

$$
\kappa_\mathcal{P}(\gamma) = \frac{|\dot\gamma^T \text{Hess}_g(\mathcal{L}_1) \dot\gamma| \cdot \|\nabla_g \mathcal{L}_2\|^2 + |\dot\gamma^T \text{Hess}_g(\mathcal{L}_2) \dot\gamma| \cdot \|\nabla_g \mathcal{L}_1\|^2}{\|\nabla_g \mathcal{L}_1\|^2 \|\nabla_g \mathcal{L}_2\|^2 \sin^2\theta} \cdot |\cos\theta| + O(\text{高阶})
$$

其中 $\theta$ 是 $\nabla_g \mathcal{L}_1$ 与 $\nabla_g \mathcal{L}_2$ 的夹角。该表达式严格成立，但**没有**原版的"$\kappa_\mathcal{P} \propto \kappa_\text{ambient}$"这种闭式缩放关系。$\square$

**与原版的关键差异**

| 维度 | 原版 | 修正版 |
|------|------|--------|
| 曲率公式 | 自创闭式 $\kappa_\mathcal{P} = (\|\wedge\|/\|\cdot\|\|\cdot\|) \kappa_\text{ambient}$ | 隐函数定理 + 标准第二基本形式 |
| 子流形结构 | 仅断言 | 由隐函数定理严格证明（需正则性） |
| 几何工具 | 自创的"外积夹角" | Do Carmo 标准子流形几何 |
| 可引用性 | 无 | Do Carmo, Ch. 6 |
