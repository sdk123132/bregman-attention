# Conjecture 5A: RSO Acceleration — Honest Assessment (Cannot Prove, Cannot Fully Disprove)

> **Status**: ⚠️ **CANNOT PROVE IN GENERAL** — Honest retention
> **Date**: 2026-06-24

---

## What Conjecture 5A Claims

**Conjecture 5A (RSO Acceleration for General Functions)**:

Ricci-Streamed Optimization (RSO) — where the metric evolves via Ricci flow during optimization — **accelerates** Riemannian gradient descent for **general** smooth functions, compared to fixed-metric RGD.

The claimed convergence rate:
$$\mathbb{E}[T] \leq \frac{C}{\alpha_{\text{eff}}} \cdot \log\frac{D_0}{\epsilon}$$
where $\alpha_{\text{eff}} = \frac{1}{T}\int_0^T \gamma(t) dt$ is the time-averaged strong convexity parameter.

---

## What IS Proven (Theorem 5A')

**Theorem 5A'** (from `complete_theorem_proofs.md` lines 748-786):

For the **specific function** $f(h) = \frac{1}{2}d_g(h, h^*)^2$ (distance-squared to optimum), Ricci flow **strictly accelerates** convergence because:

1. By Rauch comparison theorem, the strong convexity parameter $\gamma = 1 - \frac{1}{3}K_{\max} R^2$ **increases** as $K_{\max}$ decreases under Ricci flow
2. By Hamilton (1982), Ricci flow decreases $K_{\max}$ monotonically (in 2D; requires positive curvature in higher dimensions)
3. Therefore, $\gamma(t)$ increases → convergence rate $(1 - \gamma/L_f)$ decreases → acceleration

This is a **rigorous proof** for $f = d_g^2$.

---

## Why General $f$ Cannot Be Proven

### 1. The fundamental obstacle

For general $f$, the relationship between curvature and convexity is **arbitrary**. Consider:

- $f_1(h) = \frac{1}{2}d_g(h, h^*)^2$ → curvature decrease → more convex → acceleration ✅
- $f_2(h) = \sin(d_g(h, h^*))$ → curvature decrease → convexity **unchanged** → no acceleration ❌
- $f_3(h) = \|W h\|^2$ (linear transform) → curvature decrease → convexity might **decrease** → deceleration ❌

The problem is that **convexity is a property of the function**, not of the manifold. Ricci flow changes the manifold geometry, but whether this helps or hurts a specific function depends on the function's interaction with the geometry.

### 2. Assumption 5A.1 is unprovable in general

**Assumption 5A.1**: $\gamma \geq \gamma_0 - c \cdot K_{\max}$ (curvature-convexity relation).

This is **false** for arbitrary $f$. Counterexample: $f(h) = \text{constant}$ has $\gamma = 0$ regardless of $K_{\max}$.

The assumption only holds for functions whose Hessian is "aligned" with the metric — essentially, functions that are "distance-like" in the sense of being determined by the Riemannian structure.

### 3. Assumption 5A.2 is an oversimplification

**Assumption 5A.2**: Ricci flow one step → $K_{\max}(g') \leq K_{\max}(g) - \eta_R \|\text{Ric}(g)\|_{\text{op}}$.

This claims a **linear decrease** in curvature per Ricci flow step. The actual behavior is:
- Ricci flow decreases curvature **on average** (Hamilton 1982)
- The decrease is **nonlinear** and **non-uniform** across the manifold
- In some regions, curvature can temporarily **increase** (neckpinch singularities)

The linear decrease assumption is a simplification that doesn't hold in general.

### 4. Experimental evidence is mixed

From `results/conjecture5a_rso_acceleration.json`:

| Function | RSO speedup | RSO final loss | RGD final loss |
|----------|:-----------:|:--------------:|:--------------:|
| Quadratic | 0.999 | 36.29 | 36.26 |
| Rosenbrock | NaN | NaN | NaN |
| Rastrigin | 1.007 | 854.2 | 859.6 |

**Interpretation**:
- **Quadratic**: RSO is slightly **slower** than RGD (speedup < 1)
- **Rosenbrock**: RSO **fails** (NaN — likely due to ill-conditioning from metric evolution)
- **Rastrigin**: RSO is marginally faster (speedup ≈ 1.01), but not statistically significant

This is **not** evidence for acceleration. The null hypothesis (RSO = RGD) cannot be rejected.

---

## Honest Conclusion

**Conjecture 5A cannot be proven in general.** The best we can say is:

1. **Theorem 5A'**: For $f = d_g^2$, Ricci flow **strictly accelerates** convergence (proven via Rauch comparison)
2. **For general $f$**: The relationship between curvature and optimization is complex and function-dependent. No general acceleration guarantee exists.
3. **Recommendation**: Retain Conjecture 5A as an **open problem**, but clearly state that it is only proven for the distance-squared function. The general case remains an active research direction in geometric optimization.

**What would be needed to prove the general case**: A new theory of "metric-aware convexity" that characterizes which functions benefit from curvature reduction. This is a genuinely hard open problem in Riemannian optimization.

---

## References

1. Hamilton, R. S. (1982). "Three-manifolds with positive Ricci curvature." *J. Diff. Geom.*, 17(2), 255-306.
2. Boumal, N. (2023). *An Introduction to Optimization on Smooth Manifolds*. Cambridge.
3. Zhang, H. & Sra, S. (2016). "First-order methods for geodesically convex optimization." *JMLR*, 49, 1-21.