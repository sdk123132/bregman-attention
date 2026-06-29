# Theorem Completeness Audit

## Current Status

| Theorem | Type | Current Status | Priority |
|---------|------|---------------|----------|
| T1 (适定性) | 定理 | Proof Sketch | 🔴 P0 |
| P6 (Ricci流) | 命题 | Proof Sketch | 🟡 P2 |
| T2 (定量等价) | 定理 | ✅ Complete | 🟢 Done |
| T3 (PAC-Bayes) | 定理 | Proof Sketch | 🔴 P0 |
| T4 (分离) | 定理 | 3 Lemmas, all sketches | 🔴 P0 |
| T5 (语义不敏感) | 定理 | ✅ Complete | 🟢 Done |
| T7' (2D手术) | 定理 | Proof Sketch | 🟡 P2 |
| P8 (Anti-collapse) | 命题 | Proof Sketch | 🟡 P1 |
| T9 (三尺度) | 定理 | Proof Sketch | 🟡 P2 |

## What "Complete Proof" Means for Theory Venues

For NeurIPS/ICML theory track, a "complete proof" must:
1. State all assumptions explicitly (no hidden conditions)
2. Every step justified by a theorem/lemma or elementary derivation
3. No "standard result" without citation to specific theorem number
4. Boundary cases checked (degenerate inputs, edge cases)
5. Constants tracked explicitly (asymptotic notation only where appropriate)

## Priority P0 Items (Must Fix)

### 1. T1 — Well-Posedness of Forward Dynamics

**Current**: Proof Sketch references Karatzas-Shreve Thm 5.2.9
**Gap**: 
- Does not verify that Λ-Flow's specific drift term satisfies the Lipschitz condition
- Does not verify that the metric g_{μν} remains positive-definite along trajectories
- Does not handle the diagonal approximation (phase-1 MVP) as a special case

**What to add**:
```
Lemma T1-A. Under (RA1-3), the drift F^μ(h, g, x, θ) = -Γ^μ_{νρ}h^νh^ρ + ... 
is locally Lipschitz in h with constant L_F = C(M, L, D).

Proof. [Show explicit bound on ||F(h1) - F(h2)|| using RA1-3]
```

### 2. T3 — Curvature PAC-Bayes

**Current**: Proof Sketch references Amari 2016 §3.4 and McAllester 1999
**Gap**:
- Does not verify that KL(g_θ || g_0) is finite for the diagonal approximation
- Does not verify that the PAC-Bayes prior g_0 satisfies the required conditions
- Does not compute the exact KL for the clamped σ² case

**What to add**:
```
Lemma T3-A. For the diagonal metric g_{μμ} = 1 + λ exp(log_var_μ) with 
log_var_μ ∈ [-5, 3], the KL divergence satisfies:
KL(g_θ || g_0) ≤ D · max_μ |log(1 + λ e^{log_var_μ})| ≤ C(λ, D)

Proof. [Explicit computation using log-determinant formula for diagonal matrices]
```

### 3. T4 — Separation Lower Bound

**Current**: 3 Proof Sketches for Lemmas 1, 2, 3
**Gap**:
- Lemma 1 (Miltersen): Sketch too informal, needs formal one-way protocol definition
- Lemma 2 (KW): Sketch skips the connection between TC⁰ and communication complexity
- Lemma 3 (Merrill-Sabharwal): Sketch says "construction shows" but gives no details

**What to add**:
```
Lemma T4-1 (Formal). Let Π be a one-way communication protocol for 
AUGMENTED-INDEX_n. If Π has error probability ≤ 1/3, then the expected 
communication cost E[|Π|] ≥ n/100.

Proof. [Reduction from INDEX via standard information-theoretic argument]
```

## Priority P1 Items (Should Fix)

### 4. P8 — Anti-Collapse

**Gap**: "Proof deferred to future work" — for theory venues, this is a red flag.
**Options**: 
- Weaken to a heuristic argument
- Prove in a simplified setting (e.g., discrete state space)
- Move to Open Problems

### 5. RA Verification

**Gap**: (RA1-3) stated but never verified for the actual MVP implementation.
**What to check**:
- RA1 (Boundedness): σ² clamped to [e^{-5}, e^3] → 0 ≤ σ² ≤ e³ ≈ 20. ✅
- RA2 (Lipschitz): Is the metric predictor Lipschitz? Need bound on Jacobian.
- RA3 (Strict positivity): σ² ≥ e^{-5} > 0. ✅

## Work Estimates

| Task | Estimated Time | Difficulty |
|------|---------------|------------|
| T1 strict proof | 2-3 days | Medium |
| T3 KL computation | 1-2 days | Easy |
| T4 formal lemmas | 3-5 days | Hard |
| RA verification | 1 day | Easy |
| P8 resolution | 1-2 days | Medium |
| **Total** | **~2 weeks** | — |

## Recommendation

For theory track submission, complete **P0 items first** (T1, T3, T4). These are the minimum barrier for a theory reviewer to take the paper seriously. P1 items can be deferred if time is limited.
