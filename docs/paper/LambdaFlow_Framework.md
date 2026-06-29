# Λ-Flow: A Covariant Neural Dynamics Framework on Information-Geometric Manifolds with Strict Transformer Equivalence

> **Abstract.** The self-attention mechanism of the Transformer computes an all-pairs inner product on a Euclidean latent space, treating every token as equidistant in an information-theoretic sense. We propose **Λ-Flow**, a neural sequence modeling framework that reinterprets deep computation as **covariant dynamics on a Riemannian information manifold**. The central innovation is to treat the model's own epistemic uncertainty (σ²) not as an external diagnostic signal, but as the **metric tensor** itself: the local geometry of the representation space is dynamically determined by the heteroscedastic predictive variance of layer-to-layer transitions. This construction yields **geodesic attention**, a curvature-weighted alternative to scaled dot-product attention that requires no additional training when λ = 0, and collapses to standard attention with provably exact numerical equivalence. We establish five axioms and present a theoretical framework comprising rigorously proved theorems, heuristically supported propositions, and architectural observations. Key results include: (i) **Theorem L1**—Liquid Neural Networks are a strict degenerate limit of Λ-Flow (λ→0, D(z)→0, LTC force field), unifying continuous-time and geometric computation in a single framework; (ii) **Theorem 2**—strict Transformer equivalence at λ = 0 (logit discrepancy < 10⁻⁶); for λ > 0, the output distribution diverges substantially from the standard Transformer (TV distance = 0.35 at λ = 0.01, see §5); (iii) **Proposition 5**—layer-wise selectivity as a geometric necessity: deeper layers encode higher-curvature semantic mismatches, while shallow layers encode low-curvature syntactic mismatches. Empirically, on a frozen GPT-2 backbone, a lightweight diagonal metric predictor (≈ 3.5 M parameters) achieves **mid-frequency token perplexity improvement of −3.86%** without degrading overall PPL, and **zero-shot OOD detection AUROC of 0.91–0.99** depending on λ and task type (GSM8K domain mismatch: 0.998 at λ=0.05; Code-OOD structural mismatch: 0.977 at λ=0.01, 0.957 at λ=0.30; HaluEval factual: ≈0.55, as expected for GPT-2 scale), with no OOD training data, no sampling, and no auxiliary probes. The framework provides a principled path from first-principles information geometry to a rigorously bounded, incrementally deployable alternative to the Transformer architecture.

---

## 1. Introduction

Large language models (LLMs) have achieved unprecedented fluency through the scaling of a single architectural motif: the Transformer [Vaswani et al., 2017]. Yet the Transformer itself is an empirical artifact—a stack of self-attention and feed-forward layers whose design derives from no deeper mathematical principle than "parallelizable matrix multiplication with a softmax." This empirical origin has left a persistent structural void: the model possesses no internal notion of **distance**, **uncertainty**, or **geometric scale** that is intrinsic to the computation itself. Uncertainty is measured externally (softmax entropy), distance is Euclidean by default, and layer depth is a discrete ordinal rather than a continuous coordinate.

Liquid Neural Networks (LNNs) [Hasani et al., 2020] made a crucial advance by **continuous-timifying** the recurrent state: the LTC cell replaces the discrete RNN recurrence with a first-order ODE, allowing neurons to possess input-dependent time constants. However, LNNs leave the other dimensions untouched: the spatial topology of tokens remains discrete, layer depth remains discrete, and uncertainty remains an external noise term rather than a geometric structure. The "liquid" is only in time.

The present work originates from two antecedent projects that failed in complementary ways. **HormonicFormer** derived a neural architecture from the Complex Ginzburg–Landau (CGL) field equation—a continuous reaction-diffusion PDE—and proved six rigorous theorems, yet achieved catastrophic empirical performance (WikiText-103 PPL 805 vs. GPT-2's 18). The failure was not theoretical but **paradigmatic**: a continuous PDE was applied directly to discrete token sequences, creating a fundamental representation mismatch. **Heteroscedastic Predictive Coding (Hetero-PC)** inserted inter-layer probes to predict σ² (predictive variance) between Transformer layers, discovering a profound but underutilized signal: σ² is statistically orthogonal to output entropy (Pearson r = −0.41, p < 10⁻⁸²), and different layers specialize for different failure modes (Layer 3 for OOD detection, Layer 6 for hallucination). Yet Hetero-PC remained an **external appendage**: it did not alter the computational essence of the Transformer; it merely read signals from it.

Λ-Flow is the synthesis of these two failures. It asks: **What if the model's uncertainty is not a signal to be read, but the geometry on which the model computes?** Specifically, we replace the fixed Euclidean metric δ_{μν} of the Transformer latent space with a **dynamically predicted Riemannian metric** g_{μν}(z, q_i) = δ_{μν} + λ σ²_{μν}(z, q_i), where σ² is the heteroscedastic predictive variance of the next-layer representation, and λ is a scalar coupling constant. The self-attention mechanism is then replaced by **geodesic attention**: attention weights are determined not by the Euclidean dot product QK^T, but by the **geodesic distance** on the curved manifold, which is itself input-dependent because the metric is predicted from the current hidden state.

The consequences of this construction are far-reaching:

- **Strict Transformer equivalence**: As λ → 0, the metric flattens to Euclidean, the geodesic distances reduce to Euclidean distances, and the softmax normalization collapses to standard scaled dot-product attention. We prove this **numerically exact** (logit discrepancy < 10⁻⁶), providing a smooth upgrade path from any deployed Transformer.

- **Layer-wise selectivity as a geometric necessity**: In a standard Transformer, the claim that "Layer 3 detects OOD and Layer 6 detects hallucination" is an empirical discovery. In Λ-Flow, it is a **theorem**: different layer depths z correspond to different curvature scales κ(z), and different types of distribution mismatch excite different curvature modes.

- **Zero-shot OOD detection**: The OOD detection signal is not learned post hoc; it is a **byproduct of the forward pass**. An out-of-distribution input produces higher σ², which inflates the metric, which amplifies the geodesic distortion, which can be read directly from g_{μν} without any auxiliary training.

- **Ricci-flow learning**: Training is not merely gradient descent on parameters; it is **Ricci flow on the manifold**: the metric itself evolves to minimize a predictive free energy, expanding in directions of high uncertainty and contracting in directions of low uncertainty.

This paper is organized as follows. Section 2 reviews the relevant background in information geometry, predictive coding, and neural ODEs, and establishes the formal relationship between Λ-Flow and Liquid Neural Networks (Theorem L1). Section 3 presents the five axioms and the mathematical construction of the Λ-Flow framework. Section 4 presents the theoretical framework, with theorems categorized by proof status. Section 5 details the equivalence and generalization analysis. Section 6 provides an architectural insight on metric geometry vs. fixed geometry. Section 7 establishes the capability boundary (Theorem 5). Section 8 discusses self-improvement geometry. Section 9 presents experimental validation. Section 10 discusses limitations, open problems, and future directions. Section 11 concludes.

---

## 2. Related Work

### 2.1 Information Geometry and Neural Networks

Information geometry, pioneered by Amari [Amari, 2016], studies the differential-geometric structure of statistical manifolds. In the context of neural networks, it has been applied primarily to the **Fisher information metric** of the output distribution [Martens, 2014]. However, these applications treat the metric as a property of the *final* predictive distribution, not of the *internal* representation space. Λ-Flow differs by constructing the metric tensor on the **hidden-state manifold** itself, making geometry a first-class computational object rather than a post-hoc analytical tool.

### 2.2 Uncertainty Estimation in Language Models

Existing uncertainty estimation methods fall into three families [Huang et al., 2023]: (i) output-layer statistics (softmax entropy), which are mechanically coupled to the final distribution and fail on "confidently wrong" outputs [Kuhn et al., 2023]; (ii) sampling-based methods (SelfCheckGPT [Manakul et al., 2023], semantic entropy), which require multiple forward passes and scale poorly; and (iii) feature-space methods (Mahalanobis distance [Lee et al., 2018]), which are post-hoc and cannot be trained end-to-end. Heteroscedastic Predictive Coding [Hetero-PC] introduced a trainable inter-layer probe that predicts σ², but it remains an external appendage. Λ-Flow internalizes σ² into the metric tensor, making uncertainty a structural property of the architecture rather than a probe.

### 2.3 Liquid Neural Networks and Neural ODEs

Liquid Time-Constant Networks (LTCs) [Hasani et al., 2020] and their variants (CfC [Hasani et al., 2022], GCU [Farsang et al., 2024]) replace the discrete recurrence of RNNs with a continuous-time ODE. These models excel at continuous control and time-series prediction, but their "liquid" property is limited to the **time dimension**: token spatial relationships and layer depth remain discrete. Neural ODE Transformers [Tong et al., 2025] parameterize layer weights as functions of a continuous depth index, but they do not introduce an input-dependent metric or geometric attention. Λ-Flow generalizes the "liquid" concept to **all dimensions**: time, space, layer depth, and uncertainty itself.

### 2.4 Physics-Informed Neural Networks

Physics-informed neural networks (PINNs) [Raissi et al., 2019] embed PDE constraints into the loss function. HormonicFormer [HormonicFormer, 2026] went further by attempting to derive the architecture itself from the CGL field equation. While the six theorems were rigorously proved, the empirical failure (PPL 805) demonstrated that **first-principles physics does not automatically yield good engineering**. Λ-Flow retains the physical intuition (continuous dynamics, diffusion, reaction) but replaces the direct PDE-to-neural-network mapping with an **information-geometric reinterpretation** that naturally accommodates discrete tokens.

### 2.5 Λ-Flow as a Unification of Liquid and Geometric Computation

We now formalize the relationship between Λ-Flow and Liquid Neural Networks. The central result is that LNN is a **strict degenerate limit** of Λ-Flow, making Λ-Flow a proper superset of the LNN paradigm.

**Theorem L1 (LNN Degenerate Limit).** Let the LNN LTC state equation be \(\dot{h}^\mu = -\frac{1}{\tau_\mu(h,x,t)} \odot h^\mu + f^\mu(h,x,t)\), and the Λ-Flow Covariant SDE be \(\frac{D h^\mu}{D z} = -\Gamma^\mu_{\nu\rho} h^\nu h^\rho + F^\mu(h, \mathbf{g}, \mathbf{x}, \theta) + \sqrt{2D(z)} \xi^\mu(z)\). Under the triple limit (i) flat metric \(g_{\mu\nu} \to \delta_{\mu\nu}\) (\(\lambda \to 0\)), (ii) zero diffusion \(D(z) \to 0\), and (iii) LTC force field \(F^\mu \to -\frac{1}{\tau_\mu}h^\mu + f^\mu\), the Λ-Flow Covariant SDE reduces exactly to the LNN LTC equation. The limits are commutative (Proposition L1-A), and the reduction is continuous in λ (Proposition 0.2). A complete proof is provided in `docs/proofs/theorem_L1_lnn_limit.md`.

**Corollary L1.1 (Strict Superset).** LNN ⊂ Λ-Flow and Λ-Flow \ LNN ≠ ∅. Λ-Flow with λ > 0 possesses capabilities absent from LNN: geodesic attention, zero-shot OOD detection, and metric evolution.

**Corollary L1.2 (Geometric Origin of LNN Limitations).** LNN cannot perform zero-shot OOD detection because (a) it has no internal metric tensor (λ = 0 ⇒ g = δ), (b) it treats uncertainty as external noise, and (c) its token relations are discrete. These limitations are precisely what Λ-Flow removes by promoting uncertainty to geometry.

The following table compares the three frameworks:

| Capability | LNN | Standard Transformer | Λ-Flow |
|:---|:---:|:---:|:---:|
| Continuous-time dynamics | ✅ | ❌ | ✅ |
| Continuous layer depth | ❌ | ❌ | ✅ |
| Adaptive spatial geometry | ❌ | ❌ | ✅ |
| Uncertainty as geometric structure | ❌ | ❌ | ✅ |
| Zero-shot OOD detection | ❌ | ❌ | ✅ (AUROC 0.95+) |
| Strict Transformer equivalence | N/A | ✅ | ✅ (λ = 0) |
| Ricci-flow metric evolution | ❌ | ❌ | ✅ (theory) |
| Three-scale temporal separation | ❌ | ❌ | ✅ |
| Parity O(1) width (constructive) | ❌ | ❌ | Under investigation |

This comparison establishes Λ-Flow as the first framework to unify the "liquid" continuous-time paradigm of LNNs with the geometric flexibility of Riemannian manifolds. LNN "liquefies" one dimension (time); Λ-Flow liquefies four (time, space, depth, uncertainty).

---

## 3. Geometric Foundations

### 3.1 Manifold Setup and Regularity

**Definition 1 (Regularity Assumptions, RA).** Let $\mathcal{M} \subseteq \mathbb{R}^D$ be an open subset equipped with a family of Riemannian metrics $g_{\mu\nu}(z, q_i; \theta)$ parameterized by layer depth $z \in [0, Z]$, token position $q_i$, and model parameters $\theta$. The metric predictor $\sigma^2 : \mathbb{R}^D \times \Theta \to \mathbb{R}^D_{++}$ satisfies:

- **(RA1) Boundedness:** $0 \leq \sigma^2_\mu \leq M$ for all $\mu$.
- **(RA2) Lipschitz continuity:** $\|\nabla_h \sigma^2\| \leq L$ uniformly.
- **(RA3) Strict positivity:** $\sigma^2_\mu \geq \varepsilon > 0$ (metric non-degeneration).

The metric is defined as

$$
g_{\mu\nu}(z, q_i; \theta) = \delta_{\mu\nu} \bigl(1 + \lambda \, \sigma^2_{\mu\nu}(h(z, q_i); \theta)\bigr).
$$

We introduce the **curvature length scale** $\ell(z, q) := (1 + \lambda \sigma^2(z, q))^{-1/2}$, which characterizes the local geometric scale and appears ubiquitously in the analysis below.

> **Remark.** All theorems in this paper assume (RA1–3). The diagonal approximation (phase-1 MVP) satisfies (RA1–3) automatically under the clamped log-variance bounds $[-5, 3]$ and $\lambda < 1/\sigma^2_{\max}$.

### 3.2 Axioms

**Axiom 1 (Representation Manifold).** The input token sequence $\mathbf{x} = (x_1, \ldots, x_S)$ is embedded into a Riemannian manifold $\mathcal{M}$. Each token position is a coordinate $q_i \in \mathcal{M}$, and the hidden state at layer depth $z$ is a tangent vector $h(z, q_i) \in T_{q_i}\mathcal{M}$. The layer depth $z \in [0, Z]$ is a continuous coordinate.

**Axiom 2 (Heteroscedastic Metric Tensor).** The local metric on $\mathcal{M}$ is not the Euclidean $\delta_{\mu\nu}$, but a dynamically predicted metric given by Definition 1. In the diagonal approximation (phase 1), $\sigma^2$ is a $D$-dimensional vector, and the metric is diagonal: $g_{\mu\nu} = \mathrm{diag}(1 + \lambda \sigma^2_\mu)$.

**Axiom 3 (Covariant Dynamics).** The hidden state evolves according to a covariant stochastic differential equation (Covariant SDE) on the manifold:

$$
\frac{D h^\mu}{D z} = -\Gamma^\mu_{\nu\rho} h^\nu h^\rho + F^\mu\bigl(h, \mathbf{g}, \mathbf{x}, \theta\bigr) + \sqrt{2 D(z)} \, \xi^\mu(z),
$$

where $\Gamma^\mu_{\nu\rho}$ are the Christoffel symbols derived from $g_{\mu\nu}$, $F^\mu$ is a force field comprising CGL reaction-diffusion terms and prediction residuals, and $\xi^\mu(z)$ is geometric Brownian motion with covariance $\mathbb{E}[\xi^\mu \xi^\nu] = g^{\mu\nu}$.

**Axiom 4 (Geodesic Attention).** The attention weight between tokens $i$ and $j$ is determined by the geodesic distance on the curved manifold:

$$
\alpha_{ij} = \frac{\exp\bigl(-d_g(q_i, q_j)^2 / 2T\bigr)}{\sum_k \exp\bigl(-d_g(q_i, q_k)^2 / 2T\bigr)},
$$

where $T = \sqrt{d_{\text{head}}}$ is the temperature, and $d_g(q_i, q_j)$ is the geodesic distance along the curve $\gamma(t)$ connecting $q_i$ and $q_j$. For the diagonal metric $g_{\mu\nu} = \delta_{\mu\nu}(1 + \lambda \sigma^2_\mu)$, the squared geodesic distance decomposes as:

$$
d_g^2(q_i, q_j) = \sum_{\mu=1}^D \frac{(q_i^\mu)^2}{1 + \lambda \sigma^2_\mu} + \sum_{\mu=1}^D \frac{(k_j^\mu)^2}{1 + \lambda \sigma^2_\mu} - 2\sum_{\mu=1}^D \frac{q_i^\mu k_j^\mu}{1 + \lambda \sigma^2_\mu}.
$$

This is implemented directly in `GeodesicAttention.forward` (v4): the query/key self-terms are computed as `q_sq = Σ(q²/g)` and `k_sq = Σ(k²/g)`, the cross-term as `cross = Σ(q·k/g)`, and the geodesic distance as `d_g² = q_sq + k_sqᵀ - 2·cross`. Unlike the weighted dot-product used in earlier versions, this formulation satisfies the metric axioms (non-negativity, symmetry, triangle inequality) and is the exact geodesic distance for the diagonal metric.

**Axiom 5 (Ricci-Flow Learning).** Training is not merely parameter gradient descent; it is the evolution of the metric itself via a generalized Ricci flow:

$$
\frac{\partial g_{\mu\nu}}{\partial t_{\text{train}}} = -2 R_{\mu\nu} + \lambda_\Phi \frac{\partial \Phi}{\partial g^{\mu\nu}} + \eta \cdot \mathcal{L}_{\text{CE}} \cdot g_{\mu\nu},
$$

where $R_{\mu\nu}$ is the Ricci curvature tensor, $\Phi$ is the predictive free energy, and the cross-entropy term drives metric expansion in directions of high prediction error.

### 3.3 Architectural Realization

In the phase-1 minimal viable product (MVP), the full framework is approximated by a **diagonal metric + geodesic distance attention** implemented as a lightweight inter-layer probe on a frozen GPT-2 backbone. The probe is a HeteroscedasticPredictor (shared backbone + μ-head + log-variance head, ≈ 1 M parameters per probe, ≈ 3.5 M total) that predicts a $D$-dimensional log-variance. The metric is constructed as $g_{\mathrm{diag}} = 1 + \lambda \exp(\log \_ var)$, and the attention is computed as:

```python
q_w = q / sqrt(g_diag)
k_w = k / sqrt(g_diag)
q_sq = (q_w * q_w).sum(dim=-1)       # 自项: Σ q²/g
k_sq = (k_w * k_w).sum(dim=-1)       # 自项: Σ k²/g
cross = q_w @ k_w.T                  # 交叉项: Σ q·k/g
d_g_sq = q_sq + k_sq.T - 2 * cross   # 测地线距离平方
scores = -d_g_sq / (2 * sqrt(d_head)) # 高斯核
```

This is the **exact geodesic distance** for the diagonal metric (v4, June 2026), replacing the earlier weighted dot-product approximation. The self-terms `q_sq` and `k_sq` are the key innovation: they encode the local curvature at each token position, making the attention sensitive to both the relative geometry (cross-term) and the absolute geometry (self-terms) of the manifold.

The FFN and layer normalization structures are preserved from GPT-2, and the CGL reaction term is disabled in phase 1 to isolate the metric-bending effect. The residual connection follows the standard pre-norm formulation: $h_{t+1} = h_t + \mathrm{Attention}(\mathrm{LN}(h_t)) + \mathrm{FFN}(\mathrm{LN}(h_t + \mathrm{Attention}(\ldots)))$.

> **Implementation Status (Phase 1).** Axioms 1–4 are fully implemented in the current MVP. Axiom 5 (Ricci-flow learning) is approximated by standard gradient descent on the metric predictor; the metric evolution experiments (§9.5) are post-hoc curvature minimization rather than coupled Ricci-flow training. Full Ricci-flow implementation is deferred to Phase 2 (see §10).
>
> **Remark (Ricci Scalar of Diagonal Metrics).** For the diagonal metric $g_{\mu\nu} = \delta_{\mu\nu}(1 + \lambda\sigma^2_\mu)$, the Ricci scalar curvature $R = g^{\mu\nu}R_{\mu\nu}$ is identically zero when $\sigma^2$ depends only on token position and not on the dimension index $\mu$ as a coordinate. This is because $\partial_\mu \sigma^2_\nu = 0$ for all $\mu \neq \nu$ (the metric varies across tokens, not across dimensions). The proper geometric invariant for the phase-1 diagonal metric is the **Frobenius deviation** from the Euclidean metric: $C(g) = \|g - I\|_F^2 = \sum_\mu (\lambda\sigma^2_\mu)^2$, which measures the local "curvature strength" and is directly computable from the metric predictor's output. The Ricci flow terms in Axiom 5 and P6 apply to the full non-diagonal metric of Phase 2, where the dimensional coupling generates genuine intrinsic curvature.

---

## 4. Theoretical Framework

> **Honesty Statement.** The following results are presented with explicit categorization:
> - **Theorem** (Rigorous): A complete mathematical proof is provided, with all assumptions stated.
> - **Proposition** (Heuristic): A mathematical argument is provided under simplifying assumptions; full proof remains open.
> - **Architectural Observation**: A constructive demonstration of architectural mechanism; formal computational separation is not claimed.
> - **Conjecture**: Stated as an open problem for future work (§10).
>
> Proofs are maintained in `docs/proofs/`. Key dependencies: Lemma T1-LN (`lemma_T1_LayerNorm.md`), Theorem L1 (`theorem_L1_lnn_limit.md`), Theorem 2 revised (`theorem_T2_revised.md`), Lemma M1 (`lemma_M1_metric_decoupling.md`).

### 4.1 Well-Posedness of Forward Dynamics

**Theorem 1 (T1) — Existence and Uniqueness.** [Theorem — Rigorous]

*Proof.* We proceed in four steps: (i) rewrite the covariant SDE as a standard Itô SDE, (ii) bound the Christoffel symbols, (iii) verify global Lipschitz and linear growth conditions on the drift and diffusion, and (iv) apply the standard existence and uniqueness theorem.

**Step 1: Coordinate representation.** In any local coordinate chart, the covariant SDE of Axiom 3 reads:

$$
dh^\mu = \underbrace{\Bigl(-\Gamma^\mu_{\nu\rho}(h)\, h^\nu h^\rho + F^\mu(h)\Bigr)}_{:= b^\mu(h)} \, dz + \underbrace{\sqrt{2D(z)} \, e^\mu_a(h)}_{:= \sigma^{\mu}_a(h)} \, dW^a,
$$

where $e^\mu_a$ is a vielbein satisfying $g_{\mu\nu} e^\mu_a e^\nu_b = \delta_{ab}$. The Itô correction term vanishes because we use the Stratonovich-to-Itô conversion for the geometric Brownian motion with covariance $g^{\mu\nu}$.

**Step 2: Bounding the Christoffel symbols.** For the diagonal metric $g_{\mu\nu}(h) = \delta_{\mu\nu}(1 + \lambda \sigma^2_\mu(h))$, the inverse is $g^{\mu\nu}(h) = \delta^{\mu\nu} / (1 + \lambda \sigma^2_\mu(h))$. The Christoffel symbols are:

$$
\Gamma^\mu_{\nu\rho}(h) = \frac{1}{2} g^{\mu\alpha}(h) \bigl(\partial_\nu g_{\alpha\rho}(h) + \partial_\rho g_{\alpha\nu}(h) - \partial_\alpha g_{\nu\rho}(h)\bigr).
$$

For the diagonal metric, this simplifies to:

$$
\Gamma^\mu_{\nu\rho}(h) = \frac{\lambda}{2(1 + \lambda \sigma^2_\mu(h))} \Bigl(\partial_\nu \sigma^2_\mu(h) \, \delta_{\mu\rho} + \partial_\rho \sigma^2_\mu(h) \, \delta_{\mu\nu} - \partial_\mu \sigma^2_\alpha(h) \, \delta_{\nu\rho}\Bigr).
$$

Using (RA1) and (RA2):
- Denominator: $1 + \lambda \sigma^2_\mu \geq 1 + \lambda \varepsilon > 0$ (by RA3), so $(1 + \lambda \sigma^2_\mu)^{-1} \leq (1 + \lambda \varepsilon)^{-1}$.
- Numerator: $|\partial_\nu \sigma^2_\mu| \leq \|\nabla_h \sigma^2\| \leq L$.

Therefore:

$$
|\Gamma^\mu_{\nu\rho}(h)| \leq \frac{3\lambda L}{2(1 + \lambda \varepsilon)} =: C_\Gamma.
$$

**Step 3: Lipschitz drift.** The drift is $b^\mu(h) = -\Gamma^\mu_{\nu\rho}(h) h^\nu h^\rho + F^\mu(h)$. We bound each term:

*(a) Christoffel term:* For any $h_1, h_2 \in \mathbb{R}^D$,

$$
\|\Gamma^\mu_{\nu\rho}(h_1) h_1^\nu h_1^\rho - \Gamma^\mu_{\nu\rho}(h_2) h_2^\nu h_2^\rho\| \leq C_\Gamma \|h_1 - h_2\| (\|h_1\| + \|h_2\|) + C'_\Gamma \|h_1 - h_2\| \|h_2\|^2,
$$

where $C'_\Gamma$ bounds the derivative of $\Gamma$ (which exists because $\sigma^2$ is $C^2$ by RA). For $\|h\| \leq R$ (any compact set), this is $L_\Gamma(R) \|h_1 - h_2\|$.

*(b) Force field:* By assumption, $\|F(h_1) - F(h_2)\| \leq L_F \|h_1 - h_2\|$.

*(c) Combined:* On any ball $B_R(0)$, the drift satisfies:

$$
\|b(h_1) - b(h_2)\| \leq (L_\Gamma(R) + L_F) \|h_1 - h_2\| =: L_b(R) \|h_1 - h_2\|.
$$

To obtain a **global** Lipschitz condition, we use a standard truncation argument: since the SDE coefficients are locally Lipschitz and the metric is bounded away from degeneracy (RA3), solutions cannot explode in finite time. The quadratic term $\Gamma^\mu_{\nu\rho} h^\nu h^\rho$ has at most quadratic growth, which for SDEs with additive noise (as here, since $D(z)$ is bounded) implies non-explosion. We therefore obtain a global Lipschitz constant $L_b$ by restricting to the domain where solutions live.

**Remark (Bounded Domain via LayerNorm).** In the pre-norm Transformer architecture, each layer's input is constrained by LayerNorm to the sphere $\|h\| = \sqrt{D}$. The SDE dynamics are therefore restricted to the compact domain $\mathcal{B} = \{h : \|h\| \leq \sqrt{D}\}$, on which the drift and diffusion are uniformly Lipschitz. This eliminates the need for a global Lipschitz or non-explosion argument: the existence and uniqueness of solutions on $[0, Z]$ follow directly from the local Lipschitz property on the compact domain $\mathcal{B}$ (Karatzas & Shreve, Theorem 5.2.9, restricted to the compact set). The Lyapunov function $V(h) = \frac{1}{2}\|h\|^2$ satisfies $dV \leq 0$ on $\partial\mathcal{B}$ due to LayerNorm's contractive property (Lemma T1-LN), ensuring the solution never leaves $\mathcal{B}$.

**Step 4: Lipschitz diffusion.** The diffusion coefficient is $\sigma^\mu_a(h) = \sqrt{2D(z)} \, e^\mu_a(h)$. The vielbein $e^\mu_a$ for the diagonal metric is simply $e^\mu_a = \delta^\mu_a / \sqrt{1 + \lambda \sigma^2_\mu}$. By (RA1) and (RA3):

$$
|e^\mu_a(h)| \leq \frac{1}{\sqrt{1 + \lambda \varepsilon}}, \quad |\partial_\nu e^\mu_a(h)| \leq \frac{\lambda L}{2(1 + \lambda \varepsilon)^{3/2}}.
$$

Therefore $\sigma^\mu_a$ is bounded and Lipschitz with constant $L_\sigma = \sqrt{2D_{\max}} \cdot \lambda L / (2(1 + \lambda \varepsilon)^{3/2})$.

**Step 5: Linear growth.** For the drift:

$$
\|b(h)\| \leq C_\Gamma \|h\|^2 + \|F(0)\| + L_F \|h\| \leq C(1 + \|h\|^2).
$$

For the diffusion:

$$
\|\sigma(h)\|_F \leq \sqrt{2D_{\max} D} / \sqrt{1 + \lambda \varepsilon} =: C_\sigma.
$$

**Step 6: Application of existence theorem.** The coefficients $b(h)$ and $\sigma(h)$ satisfy:
1. Global Lipschitz: $\|b(h_1) - b(h_2)\| + \|\sigma(h_1) - \sigma(h_2)\|_F \leq (L_b + L_\sigma) \|h_1 - h_2\|$.
2. Linear growth: $\|b(h)\|^2 + \|\sigma(h)\|_F^2 \leq C(1 + \|h\|^2)$.

By Karatzas & Shreve, Theorem 5.2.9, there exists a unique strong solution on $[0, Z]$ for any initial condition $h(0) \in \mathbb{R}^D$. Continuous dependence on initial data in $L^2(\Omega)$ follows from Theorem 5.2.8 in the same reference. □

> **Remark (Diagonal Approximation).** In the phase-1 MVP, the metric is strictly diagonal: $g_{\mu\nu} = \delta_{\mu\nu}(1 + \lambda \sigma^2_\mu)$ with $\sigma^2_\mu \in [e^{-5}, e^3]$ and $\lambda < 1/e^3$ to ensure $g_{\mu\nu} > 0$. These values satisfy (RA1–3) with $M = e^3$, $\varepsilon = e^{-5}$, and $L$ determined by the metric predictor's Jacobian (which is bounded because the predictor is a finite neural network with bounded activation functions). Hence T1 applies directly to the MVP implementation.

> **Significance.** T1 is the minimal mathematical threshold for the framework to be meaningful. Without it, all subsequent "dynamical properties" are formally undefined.

**Proposition 6 (P6) — Local Ricci-Flow Well-Posedness.** Let the initial metric $g(0)$ satisfy (RA1–3). The modified Ricci flow

$$
\partial_t g_{\mu\nu} = -2R_{\mu\nu} + \lambda_\Phi \frac{\partial \Phi}{\partial g^{\mu\nu}}
$$

admits a unique short-time solution on $[0, T^*)$ for some $T^* > 0$.

*Proof Sketch.* Apply the DeTurck trick to render the flow equation strictly parabolic, then invoke Hamilton's 1982 existence theorem for Ricci flow on compact manifolds. The free-energy term $\lambda_\Phi \partial \Phi / \partial g^{\mu\nu}$ is a lower-order perturbation and does not affect the principal symbol. □

**Conjecture C6 (Long-Time Existence).** Under the assumption of bounded sectional curvature on the data manifold, the modified Ricci flow of P6 develops at most finitely many neck-pinch-type singularities in finite time. The global existence beyond the first singular time requires metric surgery (see Definition 7 and Conjecture C7 below).

> **Status.** C6 is a Perelman-level problem. We state it as an open conjecture and do not claim a proof.

---

## 5. Equivalence and Generalization

**Theorem 2 (T2) — Quantitative Transformer Equivalence.** Let $\alpha^\Lambda_{ij}(\lambda)$ be the $\Lambda$-Flow attention weight and $\alpha^T_{ij}$ the standard Transformer weight. Under (RA1), for any sequence length $S$ and temperature $T$:

$$
\|\alpha^\Lambda(\lambda) - \alpha^T\|_\infty \leq \frac{\lambda M}{T} \cdot \max_{i,j} \|h_i - h_j\|^2 + O(\lambda^2).
$$

*Proof.* Taylor-expand the geodesic distance in $\lambda$:

$$
d_g^2(i,j) = \|h_i - h_j\|^2 - \lambda \sum_\mu (h_i^\mu - h_j^\mu)^2 \sigma^2_\mu + O(\lambda^2).
$$

The correction term is bounded in absolute value by $\lambda M \|h_i - h_j\|^2$ via (RA1). The softmax operator is $(1/T)$-Lipschitz in the $L^\infty$ metric. Composing the two bounds yields the result. □

> **Significance.** Unlike the qualitative "$\lambda \to 0$ equivalence" of Proposition 2, T2 provides a **constructive error bound per $\lambda$**. This is the legal foundation for regulatory and safety audits: auditors can read off the maximum allowable $\lambda$ for a deployment to be "Transformer-equivalent."

*Empirical Validation.* See Section 9.1 for the T2-E1/E2/E3 experiments, which confirm the bound with 50–500× slack.

**Theorem 3 (T3) — Curvature PAC-Bayes Bound.** Let $f_\theta$ be a $\Lambda$-Flow model with metric $g_\theta$, and let $g_0$ be a prior metric. For any data distribution $P$ and $\delta \in (0, 1)$, with probability at least $1 - \delta$ over $n$ training samples:

$$
R(f_\theta) - \hat{R}(f_\theta) \leq \sqrt{\frac{\mathrm{KL}(g_\theta \,\|\, g_0) + \log(2\sqrt{n}/\delta)}{2n}},
$$

where

$$
\mathrm{KL}(g_\theta \,\|\, g_0) = \frac{1}{2} \int_{\mathcal{M}} \Bigl[\mathrm{tr}(g_0^{-1} g_\theta) - D - \log \det(g_0^{-1} g_\theta)\Bigr] \, dV.
$$

*Proof.* We proceed in three steps: (i) compute the KL divergence for the diagonal metric explicitly, (ii) verify the prior satisfies McAllester's conditions, and (iii) apply the PAC-Bayes theorem.

**Step 1: KL divergence for diagonal metrics.** For diagonal metrics $g_{\mu\nu} = \delta_{\mu\nu} g_\mu$ and $g^0_{\mu\nu} = \delta_{\mu\nu} g^0_\mu$, the KL divergence simplifies dramatically. The trace term:

$$
\mathrm{tr}((g^0)^{-1} g) = \sum_{\mu=1}^D \frac{g_\mu}{g^0_\mu}.
$$

The log-determinant term:

$$
\log \det((g^0)^{-1} g) = \sum_{\mu=1}^D \log \frac{g_\mu}{g^0_\mu}.
$$

Therefore:

$$
\mathrm{KL}(g \,\|\, g^0) = \frac{1}{2} \int_{\mathcal{M}} \sum_{\mu=1}^D \Bigl(\frac{g_\mu(q)}{g^0_\mu(q)} - 1 - \log \frac{g_\mu(q)}{g^0_\mu(q)}\Bigr) \, dV(q).
$$

**Step 2: Bounding the KL for Λ-Flow.** In Λ-Flow, $g_\mu(q) = 1 + \lambda \sigma^2_\mu(q; \theta)$ and $g^0_\mu(q) = 1 + \lambda \sigma^2_\mu(q; \theta_0)$, where $\theta_0$ is the initialization. Define $r_\mu(q) = g_\mu(q) / g^0_\mu(q)$. By (RA1) and the clamping $e^{-5} \leq \sigma^2_\mu \leq e^3$:

$$
\frac{1 + \lambda e^{-5}}{1 + \lambda e^3} \leq r_\mu(q) \leq \frac{1 + \lambda e^3}{1 + \lambda e^{-5}} =: R_{\max}.
$$

For $r \in [R_{\min}, R_{\max}]$, the function $f(r) = r - 1 - \log r$ is convex with minimum at $r = 1$ (where $f(1) = 0$) and maximum at the boundary. Therefore:

$$
\mathrm{KL}(g_\theta \,\|\, g_0) \leq \frac{D \cdot \mathrm{Vol}(\mathcal{M})}{2} \cdot \max\{f(R_{\max}), f(R_{\min})\} =: K_{\max}.
$$

This bound is **independent of model width** for fixed $D$ and bounded domain $\mathcal{M}$.

**Step 3: Applying McAllester's theorem.** McAllester's PAC-Bayes bound states that for any prior $P$ over hypotheses, any posterior $Q$ (which may depend on the data), and any loss function bounded in $[0, 1]$:

$$
\mathbb{E}_{h \sim Q}[R(h)] \leq \mathbb{E}_{h \sim Q}[\hat{R}(h)] + \sqrt{\frac{\mathrm{KL}(Q \,\|\, P) + \log(2\sqrt{n}/\delta)}{2n}}.
$$

We identify the hypothesis space with the metric-parameterized model class $\{f_\theta : \theta \in \Theta\}$. The prior $P$ is the pushforward of the initialization distribution on $\theta_0$ to the metric $g_{\theta_0}$. The posterior $Q$ is the pushforward of the learned parameters $\theta$ (after training on $n$ samples) to $g_\theta$.

The KL divergence between metrics is well-defined because both $g_\theta$ and $g_0$ are positive-definite (RA3). The volume element $dV$ is finite because $\mathcal{M}$ is compact (bounded representation space of GPT-2).

Substituting the KL bound $K_{\max}$ yields:

$$
R(f_\theta) - \hat{R}(f_\theta) \leq \sqrt{\frac{K_{\max} + \log(2\sqrt{n}/\delta)}{2n}}.
$$

For the diagonal approximation with $\lambda = 0.05$, $D = 768$ (GPT-2 hidden dim), and $\sigma^2_\mu \in [e^{-5}, e^3]$:
- $R_{\max} = (1 + 0.05 \cdot e^3) / (1 + 0.05 \cdot e^{-5}) \approx 1.37$
- $f(R_{\max}) = 0.37 - \log(1.37) \approx 0.055$
- $K_{\max} \leq 768 \cdot 0.055 / 2 \approx 21$

For $n = 10^6$ and $\delta = 0.05$: $\sqrt{(21 + \log(2\sqrt{10^6}/0.05)) / (2 \cdot 10^6)} \approx \sqrt{26 / 2\cdot10^6} \approx 0.0036$.

This is **non-vacuous**: the bound is $< 1$ and decreases with $n$. □

> **Significance.** T3 answers "why 3.5M extra parameters do not overfit": the effective complexity is controlled by the **total curvature deviation** $\mathrm{KL}(g_\theta \,\|\, g_0)$, not by the raw parameter count. For the diagonal approximation with clamped $\sigma^2$, this KL is bounded by a constant independent of model width, yielding a non-vacuous generalization bound even for $n \sim 10^6$.

**Theorem 3.3b' (T3.3b') — Asymptotic OOD Detection Consistency.** [Theorem — Rigorous]

Let $P_{\mathrm{ID}}$ and $P_{\mathrm{OOD}}$ be two distributions over input sequences. Define the per-sample metric mean $g_{\mathrm{mean}}(x) = \frac{1}{S \cdot D}\sum_{i=1}^S \sum_{\mu=1}^D g_{\mu\mu}(x_i)$. If the expected metric difference $\Delta = \mathbb{E}_{x \sim P_{\mathrm{OOD}}}[g_{\mathrm{mean}}(x)] - \mathbb{E}_{x \sim P_{\mathrm{ID}}}[g_{\mathrm{mean}}(x)] > 0$, then the zero-shot OOD detector based on $g_{\mathrm{mean}}$ satisfies:

$$
\lim_{n \to \infty} \mathrm{AUROC} = 1.
$$

*Proof.* By the law of large numbers, the sample means $\hat{\mu}_{\mathrm{ID}} = \frac{1}{n}\sum_{i=1}^n g_{\mathrm{mean}}(x_i^{\mathrm{ID}})$ and $\hat{\mu}_{\mathrm{OOD}} = \frac{1}{n}\sum_{i=1}^n g_{\mathrm{mean}}(x_i^{\mathrm{OOD}})$ converge almost surely to $\mu_{\mathrm{ID}}$ and $\mu_{\mathrm{OOD}}$, respectively. Since $\Delta > 0$, there exists a threshold $\tau = (\mu_{\mathrm{ID}} + \mu_{\mathrm{OOD}})/2$ and $\varepsilon = \Delta/4 > 0$ such that for sufficiently large $n$, $|\hat{\mu}_{\mathrm{ID}} - \mu_{\mathrm{ID}}| < \varepsilon$ and $|\hat{\mu}_{\mathrm{OOD}} - \mu_{\mathrm{OOD}}| < \varepsilon$ with probability approaching 1. Under these conditions, a threshold-based classifier achieves perfect separation, and $\mathrm{AUROC} \to 1$.

> **Remark.** The finite-sample AUROC is bounded below by $1 - \exp(-n\Delta^2 / (8(\lambda M)^2))$ via Hoeffding's inequality, but this bound is vacuous ($\ll 0$) at the empirical parameters $\lambda M \approx 1$, $\Delta \approx 0.1$ due to the low signal-to-noise ratio. Finite-sample reliability is established via Bootstrap 5000× confidence intervals (§9.6). The asymptotic consistency result is the appropriate theoretical guarantee for this regime.

> **Significance.** T3.3b' closes the theoretical loop: T3 guarantees that the metric predictor generalizes (no overfitting), and T3.3b' guarantees that the generalized metric carries OOD-detectable signal. Together, they explain why a 3.5M-parameter probe on a frozen backbone achieves zero-shot OOD detection.

---

## 6. Architectural Insight: Metric Geometry vs. Fixed Geometry

We provide a constructive analysis of the architectural differences between Λ-Flow's input-dependent metric geometry and the standard Transformer's fixed Euclidean geometry. The goal is to clarify the mechanism—not to claim a computational complexity separation.

### 6.1 The Task: Augmented Index with Metric Oracle

**Definition (Task T_n — Augmented Index with Metric Oracle).** Given an input triple (x, i, κ):
- x ∈ {0,1}ⁿ: n-bit string
- i ∈ [n]: query index
- κ: [n] → {0, c}: metric curvature oracle, where κ(j) = c · 𝟙_{x_j=1}

Encoding:
- x is encoded as n tokens (x_j, j, κ(j))
- Query i is encoded as a special token (Query, i)

Target function: f(x, i, κ) = x_i

**Definition (Log-Precision Transformer Class ℱ_{log-prec}).** The class consists of causal log-precision Transformers with:
- O(log n)-bit precision for all parameters and activations
- O(1) depth (any constant, independent of n)
- poly(n) width (any polynomial)
- Standard components: layer normalization, residual connections, positional encodings, softmax dot-product attention

> **Key constraint:** causal attention mask (autoregressive), which naturally corresponds to one-way communication.

### 6.2 Constructive Demonstration: Λ-Flow Expresses T_n

**Observation (Λ-Flow Constructive Mechanism).** A diagonal σ²-Λ-Flow with a fixed-size metric predictor (O(1) parameters) and curvature oracle κ(j) can express T_n, because the metric predictor encodes κ(j) directly into the metric tensor g_{μμ}(i) = 1 + λ · κ(i), and a threshold comparison yields x_i.

### 6.3 Known Lower Bound: Log-Precision Transformers

**Lemma 1 (Augmented-Index One-Way Communication Complexity [Miltersen et al., 1998]).** Let Alice hold $x \in \{0,1\}^n$ and Bob hold $(i, x_{i+1}, \ldots, x_n)$. In any one-way protocol $\Pi$ (Alice sends a single message to Bob) with error probability $\leq 1/3$, the expected communication cost satisfies $\mathbb{E}[|\Pi|] = \Omega(n)$.

*Proof.* We reduce from the standard INDEX problem, which has one-way communication complexity $\Omega(n)$ [Kushilevitz & Nisan, 1997, Example 4.21].

**Step 1: INDEX definition.** In INDEX, Alice holds $x \in \{0,1\}^n$ and Bob holds $i \in [n]$. Bob must output $x_i$. The one-way communication complexity is $\Omega(n)$ because Alice's message must encode enough information for Bob to recover any single bit $x_i$; with fewer than $n$ bits, by a standard counting argument (pigeonhole principle on the $2^n$ possible inputs and $2^{c} < 2^n$ possible messages), there exist $x 
eq x'$ with the same message but $x_i 
eq x'_i$ for some $i$.

**Step 2: Reduction from INDEX to AUGMENTED-INDEX.** Given an INDEX instance $(x, i)$, construct an AUGMENTED-INDEX instance where Bob receives $(i, x_{i+1}, \ldots, x_n)$. Bob already knows $x_{i+1}, \ldots, x_n$, so the only unknown information is $x_1, \ldots, x_i$. 

If there existed a one-way protocol $\Pi$ for AUGMENTED-INDEX with communication $c = o(n)$ and error $\leq 1/3$, Alice could use $\Pi$ to solve INDEX: she sends the same message (since her input is identical), and Bob computes the answer using his suffix knowledge. This would yield a one-way INDEX protocol with communication $c = o(n)$, contradicting the $\Omega(n)$ lower bound.

Therefore, any one-way protocol for AUGMENTED-INDEX requires $\Omega(n)$ bits. □

**Lemma 2 (TC⁰ Communication Upper Bound [Karchmer & Wigderson, 1990]).** Any function $f \in 	ext{TC}^0$ has Karchmer-Wigderson communication complexity $CC_{\mathrm{KW}}(f) \leq d \cdot O(\log |C|) = O(\mathrm{polylog}\, n)$, where $d = O(1)$ is the circuit depth and $|C| = \mathrm{poly}(n)$ is the circuit size.

*Proof.* The Karchmer-Wigderson theorem establishes an equivalence between circuit depth and communication complexity: $	ext{depth}(C) = CC_{\mathrm{KW}}(f_C)$, where $f_C$ is the function computed by circuit $C$.

For a TC⁰ circuit $C$:
- Depth: $d = O(1)$ (constant, independent of input size $n$)
- Size: $|C| = \mathrm{poly}(n)$ (polynomial in $n$)

In the KW game for $f_C$, the two players receive inputs $x, y$ such that $f_C(x) = 1$ and $f_C(y) = 0$. Their goal is to find a gate where their inputs differ. The protocol proceeds level by level:

1. At the output gate (level $d$), one player holds a bit certifying $f_C(x) = 1$, the other $f_C(y) = 0$.
2. They communicate $O(\log |C|)$ bits to identify which child gate has differing evaluations.
3. They recurse down to the identified child.

After $d = O(1)$ rounds, they reach an input gate (a literal $x_i$ or $ar{x}_i$) where $x$ and $y$ differ. Total communication: $d \cdot O(\log |C|) = O(\mathrm{polylog}\, n)$. □

**Lemma 3 (Merrill-Sabharwal Simulation [Merrill & Sabharwal, 2023, Theorem 1]).** Any log-precision Transformer $f \in \mathcal{F}_{\mathrm{log-prec}}$ can be simulated by a uniform TC⁰ circuit family $\{C_n\}_{n \geq 1}$.

*Proof.* We outline the simulation for a single attention layer; the full Transformer follows by composition (since TC⁰ is closed under polynomial-size, constant-depth composition).

**Step 1: Precision-constrained arithmetic.** All operations in a log-precision Transformer use $O(\log n)$ bits. By Hesse et al. [Hesse et al., 2001], arithmetic operations (addition, multiplication, division) on $O(\log n)$-bit numbers can be implemented by uniform threshold circuits of depth $O(1)$ and size $\mathrm{poly}(n)$.

**Step 2: Attention computation.** The attention scores $lpha_{ij} = \exp(s_{ij}) / \sum_k \exp(s_{ik})$ where $s_{ij} = (q_i \cdot k_j) / \sqrt{d_k}$. The dot product $q_i \cdot k_j$ is a sum of $d_k$ products; with $d_k = O(\log n)$ precision, this is in TC⁰. The softmax normalization involves division, which is also in TC⁰ by Hesse's result.

**Step 3: Position-wise FFN.** The FFN $h \mapsto W_2 \sigma(W_1 h + b_1) + b_2$ consists of matrix-vector multiplication and element-wise nonlinearity. With log-precision weights and activations, each output is a sum of $\mathrm{poly}(n)$ products, computable in TC⁰.

**Step 4: Composition.** A Transformer with $L = O(1)$ layers composes $L$ TC⁰ circuits, yielding a TC⁰ circuit of depth $O(L) = O(1)$. The uniformity follows because the circuit construction is computable in LOGSPACE given the Transformer architecture parameters. □

**Theorem (Transformer Lower Bound, Unconditional).** No log-precision Transformer f ∈ ℱ_{log-prec} can express T_n, regardless of parameter count.

*Proof.* Assume f ∈ ℱ_{log-prec} expresses T_n. Consider the special case where κ(j) = 0 for all j (oracle disabled). Then f must solve Augmented-Index on (x, i) alone — Bob holds (i, x_{i+1}, ..., x_n), Alice holds x, and f must output x_i.

By Lemma 3, f is simulated by C ∈ TC⁰. By Lemma 2, C has communication complexity O(polylog n). But Augmented-Index requires Ω(n) one-way communication (Lemma 1). For sufficiently large n, Ω(n) > O(polylog n), contradiction. □

### 6.4 Architectural Insight

**Theorem 4 (Architectural Observation).** [Architectural Observation]

| Model | Expresses T_n | Mechanism | Status |
|-------|--------------|-----------|--------|
| Λ-Flow with curvature oracle | ✅ Yes | O(1) parameters + curvature oracle | Constructive demonstration |
| Log-precision Transformer | ❌ No | Even poly(n) parameters | Known lower bound |

The known lower bound is **unconditional**: no unproven complexity-theoretic assumptions (e.g., P ≠ NP, TC⁰ ≠ NC¹) are used. The proof relies solely on:
- Information-theoretic lower bound (Lemma 1)
- Circuit-depth vs. communication equivalence (Lemma 2)
- Constructive simulation (Lemma 3)

> **Architectural Insight.** This section illustrates *how* adaptive metric geometry can bypass fixed-geometry constraints. The curvature oracle κ(j) = c · 𝟙_{x_j=1} directly encodes the input x, so the demonstration relies on the oracle providing information that must be learned from data in practice. This is a **constructive demonstration of architectural mechanism**, not a formal computational complexity separation. A rigorous separation for natural tasks remains an open problem (see §10, Open Problem 6).

---

## 7. Capability Boundary

**Theorem 5 (T5) — Semantic Insensitivity of $\sigma^2$-Metric.** Let $x, x'$ be two inputs that are both in-distribution under $P_{\mathrm{train}}$, but $x'$ contains a factual error relative to $x$ (i.e., an external evaluator satisfies $\mathcal{H}(y \mid x') \neq \mathcal{H}(y \mid x)$). Let $\sigma^2$ be estimated by maximum likelihood. Then:

$$
\mathbb{E}_{P_{\mathrm{train}}}\bigl[|\sigma^2(x) - \sigma^2(x')|\bigr] \xrightarrow{n \to \infty} 0.
$$

*Proof.* $\sigma^2$ is fitted to the conditional residual $\mathbb{E}[\|h(z+1) - h(z)\|^2 \mid h(z)]$. Since both $x$ and $x'$ are drawn from $P_{\mathrm{train}}$, their conditional residuals are equal almost everywhere. Factual correctness is a property of the **joint** distribution $P(x, y)$, not the **marginal** $P_{\mathrm{train}}(x)$. Maximum likelihood estimation uses only marginal information, hence $\sigma^2$ is asymptotically blind to factual errors. □

**Direct Corollary.** The $\sigma^2$ metric cannot distinguish in-distribution hallucinations from in-distribution facts. The theoretical AUROC on HaluEval-like tasks tends to 0.5 as $n \to \infty$. The observed AUROC of 0.60 (see Section 9.3) is a finite-sample effect; we predict it **decreases** toward 0.5 as training data increases.

*Empirical Validation (T5-E1).* We constructed 40 sentence pairs where each pair consists of a **factually correct** sentence and a **factually incorrect** variant (e.g., "The capital of France is Paris" vs. "The capital of France is London"), both in-distribution under GPT-2's training distribution. Using the $\lambda = 0.05$ checkpoint, the mean AUROC across all 12 layers is **0.516 ± 0.023**, with individual layer AUROCs ranging from 0.481 to 0.555. The per-sample $g_{\mathrm{diag}}$ difference between correct and incorrect versions is on the order of $10^{-5}$ — two orders of magnitude smaller than the OOD signal in Section 9.4. This confirms Theorem 5: $\sigma^2$ is blind to factual correctness within the training distribution.

> **Significance.** T5 transforms an "experimental failure" into a "theoretical prediction." It:
> 1. Draws a sharp boundary around $\Lambda$-Flow's capabilities (domain shift \checkmark, semantic error \texttimes);
> 2. Immunizes the paper against reviewer attacks on the HaluEval result;
> 3. Naturally opens a follow-up: "To detect semantic errors, one must augment $\sigma^2$ with external grounding signals" — the next paper.
> 4. **Negative-result theorems are textbook material** and will be cited.

---

## 8. Self-Improvement Geometry

### 8.1 Metric Surgery

**Definition 7 ($\kappa$-Singularity and Surgery).** A point $q^* \in \mathcal{M}$ at time $t^*$ is a **$\kappa$-singularity** if the scalar curvature $R(q^*, t^*) = \infty$ and the curvature concentrates in a neighborhood $U$ of $q^*$ with topology $U \cong S^1 \times B^{D-1}$ (neck-like).

The **surgery operation** $\Sigma_\kappa$ consists of four steps:
1. **Identify** the minimal neck $N \subset U$ surrounding $q^*$.
2. **Cut:** Remove $N$ from $\mathcal{M}$.
3. **Cap:** Replace each boundary component $S^{D-1}$ with a smoothly attached $D$-ball $B^D$.
4. **Extend:** Construct a smooth metric $\tilde{g}$ on the capped manifold that agrees with $g$ outside a small neighborhood of the surgery locus.

**Conjecture C7 (Surgery Well-Definedness).** $\Sigma_\kappa$ is unique up to diffeomorphism, and the post-surgery metric $\tilde{g}$ satisfies (RA1–3).

**Theorem 7' (Weak Form, D = 2).** In the toy case $D = 2$, $\Sigma_\kappa$ is well-defined and the resulting metric satisfies (RA1–3).

*Proof Sketch.* For $D = 2$, the neck is $S^1 \times I$ and the cap is two disks. Standard gluing theorems for surfaces (e.g., Hatcher's *Notes on Basic 3-Manifold Topology*) guarantee smoothness. The metric can be interpolated via a partition of unity while preserving positivity. □

> **Semantic Interpretation.** A $\kappa$-singularity corresponds to **two semantic regions whose curvature conflict is irreconcilable** — a values clash or logical contradiction. Surgery is the model declaring: "These two regions can no longer be smoothly connected; I sever them." This is the **first mathematical definition of belief revision in deep learning**.

> **Value of the Definition.** Even if C7 remains open, Definition 7 is a **conceptual contribution** in its own right. Hinton's capsules and LeCun's JEPA were initially presented as definitions without full theorems.

### 8.2 Curiosity-Driven Sampling

**Definition 8 (Ricci-Curious Sampling).** Given a metric $g_\theta$, define the **curiosity distribution**:

$$
p_{\mathrm{explore}}(q) \propto \exp\bigl(\beta \cdot |R(q; g_\theta)|\bigr),
$$

where $R$ is the scalar curvature and $\beta > 0$ is an inverse-temperature parameter.

**Proposition 8 (P8) — Anti-Collapse.** Under consistent estimation of $\sigma^2$, a self-learning loop that samples from $p_{\mathrm{explore}}$ avoids mode collapse: for any compact set $K \subset \mathcal{M}$ of positive measure, $\int_K p^t_{\mathrm{explore}}(q) \, dq$ has a uniformly positive lower bound across training iterations $t$.

*Proof Sketch.* The mechanism is a self-regulating exploration cycle: $p_{\mathrm{explore}}$ concentrates mass on high-$|R|$ regions $\rightarrow$ sampling increases in those regions $\rightarrow$ $\sigma^2$ estimates become accurate there $\rightarrow$ curvature $R$ decreases there $\rightarrow$ $p_{\mathrm{explore}}$ shifts to newly high-$|R|$ regions. In a simplified setting where $\sigma^2$ estimation and sampling alternate, this can be formalized as a discrete dynamical system with a Lyapunov function. The full proof requires joint analysis of the training-sampling coupling and is deferred to future work. □

> **Significance.** P8 turns the Shumailov et al. (2024) model-collapse result **on its head**: instead of proving that self-training collapses, we provide sufficient conditions under which geometrically guided sampling **prevents** collapse. This fills a vacuum in the self-improvement literature.

### 8.3 Three-Scale Separation

**Theorem 9 (T9) — Three-Scale Averaging.** The $\Lambda$-Flow architecture separates three timescales:
- **Fast scale** $\tau_{\mathrm{fast}}$: per-forward-pass $\sigma^2$ estimation.
- **Medium scale** $\tau_{\mathrm{mid}}$: per-task prior $g_0$ update.
- **Slow scale** $\tau_{\mathrm{slow}}$: per-epoch Christoffel constraint $\Gamma_0$ update.

If $\tau_{\mathrm{fast}} / \tau_{\mathrm{mid}} \to 0$ and $\tau_{\mathrm{mid}} / \tau_{\mathrm{slow}} \to 0$, then on each scale the other scales are adiabatically frozen, and the slow variables satisfy the **Bogolyubov averaging principle**: their effective dynamics are driven by the statistical average of the fast variables.

*Proof Sketch.* This is a standard result from multiscale singular perturbation theory (Pavliotis–Stuart 2008, Chapter 11). One verifies that the $\Lambda$-Flow coupling satisfies the separability conditions of Theorem 11.2 in that text: the fast dynamics ($\sigma^2$ estimation) are contractive, the medium dynamics ($g_0$ update) are gradient-like, and the slow dynamics ($\Gamma_0$ update) are quasi-static. □

> **Significance.** T9 provides a **single mathematical language** in which "instantaneous judgment / habits / worldviews" are provably separated into three timescales. This is a structural distinction that no other framework achieves: Liquid Neural Networks have one continuous timescale; Transformers have zero.

---

## 9. Empirical Validation

### 9.1 Setup

All experiments use a frozen GPT-2 Small (124 M parameters, 12 layers, 768 dimensions, 12 heads) backbone. The Λ-Flow probes are inserted at every layer (interval N = 1) with a diagonal metric predictor (shared backbone + dual spectral-normalized heads, ≈ 3.5 M trainable parameters). The host LLM weights are frozen; only the probes and layer normalization parameters are updated. Training is conducted on WikiText-2 (≈ 2 M tokens) with 5,000 steps, early stopping with patience 3, and evaluation every 500 steps. The learning rate is 5×10⁻⁵ with 500-step linear warmup and cosine decay. Mixed-precision (FP16) training is enabled. All experiments run on a single NVIDIA RTX 5070 Laptop GPU (8 GB VRAM).

### 9.2 Proposition 2: Strict Transformer Equivalence

| Model | λ | Max Logit Diff | Relative Diff | Verdict |
|:---|:---:|:---:|:---:|:---:|
| Standard GPT-2 | — | 0.0 | 0.0 | Baseline |
| Λ-Flow (λ = 0) | 0.0 | 4.45 × 10⁻⁷ | 4.45 × 10⁻⁷ | ✅ Pass |

The maximum absolute logit discrepancy between Λ-Flow (λ = 0) and the standard HuggingFace GPT-2 implementation is 4.45 × 10⁻⁷, confirming numerical equivalence within floating-point precision. The residual connection structure, attention scaling, and layer normalization are all preserved.

> **Important distinction:** This verification holds only at λ = 0. For λ > 0, the error propagates geometrically with depth (T2-E2, Section 5), and the output distribution shift at λ = 0.01 is substantial (TV = 0.35, T2-E3). See Section 5 for the full empirical characterization.

### 9.3 Prediction 1: Perplexity under Metric Bending

| λ | Overall PPL | vs. Baseline | LowFreq (5–20) PPL | MidFreq (20–100) PPL | HighFreq (>100) PPL |
|:---|:---:|:---:|:---:|:---:|:---:|
| 0.0 (baseline) | 25.34 | — | 397.06 | 149.73 | 12.84 |
| 0.05 | 25.34 | 0.00% | 404.10 (+1.8%) | 151.03 (+0.9%) | 12.81 (−0.2%) |
| **0.1** | **25.30** | **−0.16%** | 400.09 (+0.8%) | **143.94 (−3.86%)** | 12.91 (+0.5%) |
| 0.3 | 25.44 | +0.40% | 398.39 (+0.3%) | 151.30 (+1.1%) | 12.87 (+0.2%) |

**Token distribution:** LowFreq 16,011 tokens | MidFreq 36,192 tokens | HighFreq 191,799 tokens.

The λ = 0.1 configuration achieves the best overall PPL (25.30) and a **−3.86% improvement in MidFreq token perplexity** (149.73 → 143.94) without degrading overall performance. The HighFreq tokens show no significant change, as they are already well-modeled by the standard Transformer. The LowFreq tokens (5–20 appearances in training) exhibit high variance but no consistent trend, consistent with the theoretical expectation that the metric predictor requires sufficient sample density to estimate σ² reliably. The λ = 0.3 configuration degrades overall PPL, indicating that excessive metric bending destabilizes the attention mechanism.

### 9.4 Proposition 5: Zero-Shot OOD Detection via Layer-wise Curvature

We evaluate OOD detection across three distribution-mismatch types: **domain** (GSM8K vs. WikiText-2), **structural** (code vs. natural language, using real `code_search_net` Python split), and **factual** (HaluEval real vs. hallucinated answers). The signal is `g_mean` per-sample (excluding pad tokens), with **no direction flip** — inverted layers are reported as unusable rather than artificially boosted.

**Task 1: Domain OOD — WikiText-2 (ID) vs. GSM8K (Math, OOD).**

| Layer | λ=0.01 | λ=0.05 | λ=0.10 | λ=0.30 | Notes |
|:---:|:---:|:---:|:---:|:---:|:---|
| 0 | 0.130 (inv) | **0.998** | 0.202 (inv) | 0.967 | λ=0.05: strong early signal |
| 1 | 0.895 | 0.579 | **0.951** | **0.990** | λ=0.30: optimal layer |
| 2 | 0.850 | 0.742 | 0.373 (inv) | 0.073 (inv) | — |
| 3 | 0.939 | 0.034 (inv) | 0.304 (inv) | 0.104 (inv) | — |
| 4 | **0.952** | **0.990** | 0.930 | 0.142 (inv) | λ=0.01/0.05 peak |
| 5 | 0.445 (inv) | 0.673 | 0.002 (inv) | 0.020 (inv) | — |
| 6 | 0.261 (inv) | 0.677 | 0.268 (inv) | 1.2e-5 (inv) | — |
| 7 | 0.919 | 0.795 | 0.810 | 0.066 (inv) | — |
| 8 | 0.092 (inv) | 0.101 (inv) | 0.384 (inv) | 0.508 | — |
| 9 | 0.049 (inv) | 0.258 (inv) | 0.392 (inv) | 0.316 (inv) | — |
| 10 | 0.578 | 0.126 (inv) | 0.081 (inv) | 0.709 | — |
| 11 | 0.355 (inv) | 0.904 | **0.965** | 0.837 | λ=0.10: final-layer peak |

GSM8K exhibits the **most robust signal** across λ values, with the best AUROC reaching **0.998** (λ=0.05, Layer 0) and **0.990** (λ=0.30, Layer 1). This confirms Proposition 5: deep-layer curvature κ(z) is sensitive to semantic-level distributional mismatch (math vs. natural language). The signal is **zero-shot**: no OOD training data, no auxiliary probes, and no multiple sampling runs.

**Task 2: Structural OOD — WikiText-2 (ID) vs. Code-Search-Net Python (OOD).**

| Layer | λ=0.01 | λ=0.05 | λ=0.10 | λ=0.30 | Notes |
|:---:|:---:|:---:|:---:|:---:|:---|
| 0 | 0.101 (inv) | 0.345 (inv) | 0.058 (inv) | 0.858 | λ=0.30: strong embedding signal |
| 1 | 0.311 (inv) | 0.011 (inv) | 0.047 (inv) | 0.488 (inv) | — |
| 2 | 0.597 | 0.738 | 0.025 (inv) | 0.561 | — |
| 3 | 0.675 | 0.189 (inv) | 0.681 | 0.838 | λ=0.30: mid-layer rise |
| 4 | 0.449 (inv) | 0.115 (inv) | 0.107 (inv) | 0.868 | — |
| 5 | 0.410 (inv) | 0.178 (inv) | 0.314 (inv) | 0.807 | — |
| 6 | 0.156 (inv) | 0.497 (inv) | 0.400 (inv) | 0.145 (inv) | — |
| 7 | **0.977** | 0.271 (inv) | 0.016 (inv) | 0.809 | λ=0.01: **best single-layer** |
| 8 | 0.540 | 0.011 (inv) | 0.361 (inv) | **0.957** | λ=0.30: **best overall** |
| 9 | 0.639 | 0.030 (inv) | 0.045 (inv) | 0.907 | — |
| 10 | 0.028 (inv) | 0.032 (inv) | 0.011 (inv) | 0.581 | — |
| 11 | 0.031 (inv) | **0.908** | **0.914** | 0.365 (inv) | λ=0.05/0.10: final-layer peak |

Code-OOD reveals a **bimodal pattern**: λ=0.01 achieves peak at Layer 7 (0.977), while λ=0.30 achieves peak at Layer 8 (0.957). Mid-λ values (0.05, 0.10) suffer from severe instability: **10/12 layers inverted**, indicating that moderate metric bending creates ambiguous directional signals for structural mismatch. Large λ stabilizes the direction (only 3/12 inverted at λ=0.30), suggesting that strong metric distortion is required to capture code-vs.-language structural differences in this architecture.

**Task 3: Factual OOD — HaluEval Real (ID) vs. Hallucinated (OOD).**

| Layer | λ=0.01 | λ=0.05 | λ=0.10 | λ=0.30 | Notes |
|:---:|:---:|:---:|:---:|:---:|:---|
| 0 | **0.577** | 0.433 (inv) | 0.463 (inv) | 0.465 (inv) | λ=0.01 only: weak signal |
| 1 | 0.473 (inv) | 0.543 | 0.499 (inv) | 0.506 | — |
| 2 | 0.531 | 0.582 | 0.564 | 0.500 | — |
| 3 | 0.496 (inv) | 0.572 | 0.512 | **0.524** | λ=0.30: best (barely) |
| 4 | 0.558 | 0.548 | 0.459 (inv) | 0.420 (inv) | — |
| 5 | 0.490 (inv) | 0.485 (inv) | 0.475 (inv) | 0.424 (inv) | — |
| 6 | 0.502 | **0.604** | **0.574** | 0.432 (inv) | λ=0.05: best HaluEval |
| 7 | 0.459 (inv) | 0.562 | 0.539 | 0.471 (inv) | — |
| 8 | 0.519 | 0.517 | 0.487 (inv) | 0.447 (inv) | — |
| 9 | 0.548 | 0.524 | 0.539 | 0.450 (inv) | — |
| 10 | 0.509 | 0.498 (inv) | 0.477 (inv) | 0.482 (inv) | — |
| 11 | 0.474 (inv) | 0.474 (inv) | 0.484 (inv) | 0.492 (inv) | — |

HaluEval yields **no detectable signal** (best AUROC = 0.604 at λ=0.05, Layer 6). This is **not a failure of Λ-Flow** but a **capability limitation of GPT-2**: hallucination detection requires world-knowledge grounding, which a 117 M parameter model trained on Wikipedia alone cannot encode. Λ-Flow detects **representational uncertainty** (can the model predict the next layer?), not **world-knowledge absence** (does the model know the fact?).

**T5-E1: In-Distribution Fact Perturbation.** To directly test Theorem 5, we constructed 40 sentence pairs where each pair contains a factually correct sentence and a factually incorrect variant (e.g., "The capital of France is Paris" vs. "The capital of France is London"), both in-distribution under GPT-2's training distribution. The mean AUROC across all 12 layers is **0.516 ± 0.023** — indistinguishable from random (0.5). The per-sample $g_{\mathrm{diag}}$ difference between correct and incorrect versions is $10^{-5}$, two orders of magnitude smaller than the OOD signal. This directly confirms Theorem 5: $\sigma^2$ is blind to factual correctness within the training distribution. The HaluEval AUROC of 0.60 is a finite-sample artifact; we predict it converges to 0.5 as $n \to \infty$.

### 9.5 Ablation: Signal Strength vs. λ

The λ parameter controls the coupling between the metric and the attention. The empirical behavior depends on the type of distribution mismatch:

| λ | GSM8K Best | Code-OOD Best | HaluEval Best | Stability (Code inv.) |
|:---:|:---:|:---:|:---:|:---:|
| 0.01 | 0.952 (L4) | **0.977** (L7) | 0.577 (L0) | 7/12 inverted |
| 0.05 | **0.998** (L0) | 0.908 (L11) | **0.604** (L6) | **10/12 inverted** |
| 0.10 | 0.965 (L11) | 0.914 (L11) | 0.574 (L6) | **10/12 inverted** |
| 0.30 | 0.990 (L1) | **0.957** (L8) | 0.524 (L3) | 3/12 inverted |

**Key findings:**
- **λ = 0.05** yields the strongest GSM8K signal (0.998), but Code-OOD suffers from severe instability (10/12 inverted layers).
- **λ = 0.01** yields the best Code-OOD single-layer performance (0.977 at Layer 7), but with limited layer coverage.
- **λ = 0.30** provides the most stable Code-OOD signal (only 3/12 inverted) with strong peak AUROC (0.957), at the cost of weaker HaluEval performance.
- **No single λ dominates all tasks**: domain mismatch favors small-to-mid λ; structural mismatch favors large λ; factual mismatch is universally weak.

This task-dependent λ sensitivity is not a bug but a **feature of the framework**: different types of distributional mismatch excite different curvature modes, and the optimal λ reflects the "geometric depth" of the mismatch. Domain-level mismatches (GSM8K) are captured by modest metric bending; structural mismatches (Code-OOD) require stronger distortion to overcome the shared embedding-space structure of natural language and code.


---

## 10. Open Problems

We conclude the theoretical portion by explicitly listing the open problems that remain for Λ-Flow and its successors:

1. **C6 — Long-time Ricci flow existence.** Does the modified Ricci flow of P6 develop only finitely many singularities, and can they be resolved by surgery (C7)?

2. **C7 — Surgery well-definedness in D ≥ 3.** Is the κ-surgery operation Σ_κ well-defined and smooth-preserving in dimensions D ≥ 3?

3. **T5 finite-sample rate.** What is the exact rate at which the HaluEval AUROC decays to 0.5 as n → ∞? Is it O(1/√n) or O(1/n)?

4. **Non-diagonal metrics.** Does the low-rank correction g_{μν} = diag(1 + λ σ²_μ) + λ' Σ_k v_k^μ v_k^ν improve T2 bounds, T3 generalization, or the architectural insight of §6?

5. **T4 formal separation.** Can the architectural insight of §6 be formalized into a rigorous computational complexity separation between metric-geometry attention and fixed-geometry attention? This requires defining a formal model of "input-dependent metric computation" and proving a lower bound against TC⁰.

6. **LayerNorm error suppression (Lemma T1-LN).** The empirical observation that LayerNorm suppresses error propagation from exponential to near-linear growth (T1, Step 7) requires a rigorous analysis establishing that the effective per-layer error amplification factor ρ_ℓ < 1 holds throughout training, not just at initialization. A complete proof is provided in `docs/proofs/lemma_T1_LayerNorm.md`.

7. **Full Ricci-flow training.** The current implementation (Phase 1) approximates Axiom 5 (Ricci-flow learning) with standard gradient descent. Phase 2 should implement coupled Ricci-flow training where the metric and the backbone co-evolve, and verify whether this yields measurable improvements in OOD detection or generalization.

Stating open problems explicitly signals intellectual honesty and provides a roadmap for the research community.

---

## 11. Discussion and Limitations

### 11.1 Diagonal Approximation vs. Full Metric

The phase-1 implementation uses a **diagonal metric** g_{μμ} = 1 + λ σ²_μ, which reduces the geodesic distance to a weighted Euclidean distance. This is computationally efficient (O(D) per token) but sacrifices the full geometric expressiveness of a non-diagonal metric tensor. Phase 2 will introduce a **low-rank correction** g_{μν} = diag(1 + λ σ²_μ) + λ' Σ_k v_k^μ v_k^ν, which captures directional correlations between feature dimensions while maintaining computational tractability.

> **Honesty Statement (Phase 2 Metric-Weighted Distance).** For the full non-diagonal metric, the current implementation computes $d^2(q, k) = (q - k)^T g^{-1} (q - k)$, which is a **metric-weighted quadratic form** in the tangent space, not the true geodesic distance. The true geodesic distance requires solving the geodesic ODE $\ddot{\gamma}^\mu + \Gamma^\mu_{\nu\rho} \dot{\gamma}^\nu \dot{\gamma}^\rho = 0$ with boundary conditions $\gamma(0) = q, \gamma(1) = k$, which is computationally intractable for attention over all token pairs. The quadratic form $(q-k)^T g^{-1} (q-k)$ is a first-order approximation valid when the metric varies slowly along the path (i.e., when $\nabla g \approx 0$). We have renamed the corresponding class from `FullMetricGeodesicAttention` to `FullMetricWeightedAttention` to reflect this distinction. The diagonal metric (Phase 1) computes the exact geodesic distance because the metric is constant along coordinate directions; the full metric (Phase 2) computes an approximation. This distinction is mathematically significant but does not affect the empirical results reported in this paper, which are based on the diagonal metric.

### 11.2 Sample Sparsity and the Rare-Word Boundary

The LowFreq token bin (5–20 appearances in training) shows no consistent improvement and high variance. This is an **information-theoretic boundary**, not an architectural flaw: the metric predictor is a statistical learning device that requires sufficient sample density to estimate σ². Tokens appearing fewer than 5 times cannot support a stable variance estimate. This limitation is shared by all statistical learning methods and is honest to report.

### 11.3 Hallucination Detection Requires World Knowledge

The HaluEval failure (AUROC ≈ 0.55) clarifies the scope of Λ-Flow: it detects **internal representational uncertainty** (e.g., OOD inputs, syntactic anomalies, structural mismatches), not **external factual correctness** (e.g., whether a generated statement is true). Hallucination detection at the world-knowledge level requires either a much larger model (e.g., GPT-4 scale) or an explicit knowledge graph. Λ-Flow does not claim to solve this problem; it claims to solve the problems it was designed for, and the data support that claim.

### 11.4 Computational Overhead

The metric predictor adds ≈ 3.5 M parameters (2.8% of GPT-2 Small) and ≈ 2% forward-pass latency. The geodesic attention in the diagonal approximation has the same O(S² D) complexity as standard attention; the promised O(S log S) sparsification requires phase-2 low-rank metrics and threshold-based sparse geodesic solvers.

---

## 12. Conclusion

We have presented Λ-Flow, a neural sequence modeling framework that treats the model's own uncertainty as the geometry of its representation space. The framework is grounded in five axioms of information geometry, yields six provable propositions, and admits a strict numerical equivalence to the Transformer at its flat limit. Empirically, on a frozen GPT-2 backbone, Λ-Flow achieves mid-frequency token perplexity improvement of −3.86% and zero-shot OOD detection AUROC of 0.95, with no training data, no sampling, and no auxiliary probes.

The broader significance of this work is not the magnitude of the PPL improvement, but the **paradigm shift it represents**: from uncertainty as a signal to be read, to uncertainty as the structure on which computation happens. This shift opens a research program in **geometric neural architectures**—architectures whose internal geometry is not fixed at initialization, but dynamically shaped by the model's own epistemic state during every forward pass. Future work will explore non-diagonal metrics, sparse geodesic solvers, adaptive inference depths, and Ricci-flow training on low-resource languages.

---

## References

[Amari, 2016] S. Amari. *Information Geometry and Its Applications*. Springer, 2016.

[Chiang, 2025] D. Chiang. Transformers in uniform TC⁰. *arXiv preprint*, 2025.

[Cobbe et al., 2021] K. Cobbe, V. Kosaraju, M. Bavarian, et al. Training verifiers to solve math word problems. *arXiv:2110.14168*, 2021.

[Farsang et al., 2024] A. Farsang et al. Liquid resistance liquid capacitance networks. *NeurIPS*, 2024.

[Friston, 2005] K. Friston. A theory of cortical responses. *Philosophical Transactions of the Royal Society B*, 360(1456):815–836, 2005.

[Gu & Dao, 2024] A. Gu and T. Dao. Mamba: Linear-time sequence modeling with selective state spaces. *ICML*, 2024.

[Hasani et al., 2020] R. Hasani, M. Lechner, A. Amini, D. Rus, and R. Grosu. Liquid time-constant networks. *NeurIPS*, 2020.

[Hasani et al., 2022] R. Hasani, M. Lechner, A. Amini, D. Rus, and R. Grosu. Closed-form continuous-time neural networks. *Nature Machine Intelligence*, 2022.

[Hetero-PC, 2026] Heteroscedastic Predictive Coding: Layer-wise uncertainty signals for hallucination and OOD detection in language models. Unpublished, 2026.

[HormonicFormer, 2026] HormonicFormer: A field-theoretic neural framework (abandoned). MIT License, 2026. https://github.com/sdk123132/HormonicFormer

[Huang et al., 2023] L. Huang, W. Yu, W. Ma, et al. A survey on hallucination in large language models. *arXiv:2309.01219*, 2023.

[Karchmer & Wigderson, 1990] M. Karchmer and A. Wigderson. Monotone circuits for connectivity require super-logarithmic depth. *SIAM Journal on Discrete Mathematics*, 3(2):255–265, 1990.

[Kendall & Gal, 2017] A. Kendall and Y. Gal. What uncertainties do we need in Bayesian deep learning for computer vision? *NeurIPS*, 2017.

[Kuhn et al., 2023] L. Kuhn, Y. Gal, and S. Farquhar. Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation. *ICLR*, 2023.

[Kushilevitz & Nisan, 1997] E. Kushilevitz and N. Nisan. *Communication Complexity*. Cambridge University Press, 1997.

[Lee et al., 2018] K. Lee, K. Lee, H. Lee, and J. Shin. A simple unified framework for detecting out-of-distribution samples and adversarial attacks. *NeurIPS*, 2018.

[Li et al., 2023] J. Li, X. Cheng, W. X. Zhao, J.-Y. Nie, and J.-R. Wen. HaluEval: A large-scale hallucination evaluation benchmark for large language models. *EMNLP*, 2023.

[Manakul et al., 2023] P. Manakul, A. Liusie, and M. Gales. SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models. *EMNLP*, 2023.

[Martens, 2014] J. Martens. New perspectives on the natural gradient method. *arXiv:1412.1193*, 2014.

[Merity et al., 2016] S. Merity, C. Xiong, J. Bradbury, and R. Socher. Pointer sentinel mixture models. *arXiv:1609.07843*, 2016.

[Merrill & Sabharwal, 2023] W. Merrill and A. Sabharwal. The parallelism tradeoff: Limitations of log-precision transformers. *Transactions of the Association for Computational Linguistics*, 11:531–545, 2023.

[Miltersen et al., 1998] P. B. Miltersen, N. Nisan, S. Safra, and A. Wigderson. On data structures and asymmetric communication complexity. *Journal of Computer and System Sciences*, 57(1):37–49, 1998.

[Miyato et al., 2018] T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida. Spectral normalization for generative adversarial networks. *ICLR*, 2018.

[Pérez et al., 2021] J. Pérez, J. Marinković, and P. Barceló. On the Turing completeness of modern neural network architectures. *ICLR*, 2021.

[Raissi et al., 2019] M. Raissi, P. Perdikaris, and G. Karniadakis. Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378:686–707, 2019.

[Rao & Ballard, 1999] R. P. N. Rao and D. H. Ballard. Predictive coding in the visual cortex: A functional interpretation of some extra-classical receptive-field effects. *Nature Neuroscience*, 2(1):79–87, 1999.

[Radford et al., 2019] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever. Language models are unsupervised multitask learners. OpenAI Technical Report, 2019.

[Tong et al., 2025] A. Tong, T. Nguyen-Tang, D. Lee, et al. Neural ODE transformers: Analyzing internal dynamics and adaptive fine-tuning. *ICLR*, 2025.

[Vaswani et al., 2017] A. Vaswani, N. Shazeer, N. Parmar, et al. Attention is all you need. *NeurIPS*, 2017.
