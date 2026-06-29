# LambdaFlow — Complete Reference List

## Core Theoretical References (T4 Separation Proof)

**[Miltersen et al., 1998]** P. B. Miltersen, N. Nisan, S. Safra, and A. Wigderson. On data structures and asymmetric communication complexity. *Journal of Computer and System Sciences*, 57(1):37–49, 1998.
- *Usage:* Lemma 1 — AUGMENTED INDEX one-way communication complexity lower bound Ω(n)
- *Criticality:* ★★★★★ (T4 下界核心)

**[Karchmer & Wigderson, 1990]** M. Karchmer and A. Wigderson. Monotone circuits for connectivity require super-logarithmic depth. *SIAM Journal on Discrete Mathematics*, 3(2):255–265, 1990.
- *Usage:* Lemma 2 — TC⁰ circuit communication complexity upper bound O(polylog n)
- *Criticality:* ★★★★★ (T4 下界核心)

**[Merrill & Sabharwal, 2023]** W. Merrill and A. Sabharwal. The parallelism tradeoff: Limitations of log-precision transformers. *Transactions of the Association for Computational Linguistics*, 11:531–545, 2023.
- *Usage:* Lemma 3 — log-precision Transformer ⊂ uniform TC⁰
- *Criticality:* ★★★★★ (T4 下界核心)

**[Kushilevitz & Nisan, 1997]** E. Kushilevitz and N. Nisan. *Communication Complexity*. Cambridge University Press, 1997.
- *Usage:* Background reference for communication complexity theory
- *Criticality:* ★★★☆☆ (理论基础)

**[Chiang, 2025]** D. Chiang. Transformers in uniform TC⁰. *arXiv preprint*, 2025.
- *Usage:* Open Problem 6 — extends log-precision result to polynomial precision
- *Criticality:* ★★★☆☆ (未来方向)

**[Pérez et al., 2021]** J. Pérez, J. Marinković, and P. Barceló. On the Turing completeness of modern neural network architectures. *ICLR*, 2021.
- *Usage:* Background — infinite-precision Transformer = Turing complete ( motivates log-precision constraint )
- *Criticality:* ★★☆☆☆ (对比/动机)

---

## Information Geometry & Foundations

**[Amari, 2016]** S. Amari. *Information Geometry and Its Applications*. Springer, 2016.
- *Usage:* Axioms 1–5 的数学基础；metric tensor、Fisher-Rao metric、statistical manifold
- *Criticality:* ★★★★☆ (框架基础)

**[Martens, 2014]** J. Martens. New perspectives on the natural gradient method. *arXiv:1412.1193*, 2014.
- *Usage:* Natural gradient 与信息几何的联系
- *Criticality:* ★★☆☆☆ (背景)

---

## Predictive Coding & Uncertainty

**[Friston, 2005]** K. Friston. A theory of cortical responses. *Philosophical Transactions of the Royal Society B*, 360(1456):815–836, 2005.
- *Usage:* Axiom 5 (predictive coding) 的生物学动机
- *Criticality:* ★★★☆☆ (动机)

**[Rao & Ballard, 1999]** R. P. N. Rao and D. H. Ballard. Predictive coding in the visual cortex. *Nature Neuroscience*, 2(1):79–87, 1999.
- *Usage:* Predictive coding 的早期工作
- *Criticality:* ★★☆☆☆ (历史)

**[Kendall & Gal, 2017]** A. Kendall and Y. Gal. What uncertainties do we need in Bayesian deep learning for computer vision? *NeurIPS*, 2017.
- *Usage:* Aleatoric/epistemic uncertainty 的分类；heteroscedastic regression
- *Criticality:* ★★★☆☆ (方法论)

---

## Hallucination & OOD Detection

**[Huang et al., 2023]** L. Huang, W. Yu, W. Ma, et al. A survey on hallucination in large language models. *arXiv:2309.01219*, 2023.
- *Usage:* HaluEval 的动机和背景
- *Criticality:* ★★☆☆☆ (背景)

**[Kuhn et al., 2023]** L. Kuhn, Y. Gal, and S. Farquhar. Semantic uncertainty: Linguistic invariances for uncertainty estimation in natural language generation. *ICLR*, 2023.
- *Usage:* Semantic uncertainty 作为 hallucination 检测的 baseline
- *Criticality:* ★★★☆☆ (对比方法)

**[Lee et al., 2018]** K. Lee, K. Lee, H. Lee, and J. Shin. A simple unified framework for detecting out-of-distribution samples and adversarial attacks. *NeurIPS*, 2018.
- *Usage:* Mahalanobis distance OOD 检测 baseline
- *Criticality:* ★★★☆☆ (对比方法)

**[Manakul et al., 2023]** P. Manakul, A. Liusie, and M. Gales. SelfCheckGPT: Zero-resource black-box hallucination detection. *EMNLP*, 2023.
- *Usage:* SelfCheckGPT 作为 hallucination 检测 baseline
- *Criticality:* ★★★☆☆ (对比方法)

**[Li et al., 2023]** J. Li, X. Cheng, W. X. Zhao, J.-Y. Nie, and J.-R. Wen. HaluEval: A large-scale hallucination evaluation benchmark. *EMNLP*, 2023.
- *Usage:* HaluEval 数据集来源
- *Criticality:* ★★★★☆ (数据集)

---

## Continuous-Time & Liquid Networks

**[Hasani et al., 2020]** R. Hasani, M. Lechner, A. Amini, D. Rus, and R. Grosu. Liquid time-constant networks. *NeurIPS*, 2020.
- *Usage:* Liquid Neural Networks 作为相关工作
- *Criticality:* ★★★☆☆ (相关工作)

**[Hasani et al., 2022]** R. Hasani, M. Lechner, A. Amini, D. Rus, and R. Grosu. Closed-form continuous-time neural networks. *Nature Machine Intelligence*, 2022.
- *Usage:* Liquid NNs 的后续工作
- *Criticality:* ★★★☆☆ (相关工作)

**[Tong et al., 2025]** A. Tong, T. Nguyen-Tang, D. Lee, et al. Neural ODE transformers. *ICLR*, 2025.
- *Usage:* Neural ODE + Transformer 的相关工作
- *Criticality:* ★★★☆☆ (相关工作)

---

## Architecture & Efficiency

**[Vaswani et al., 2017]** A. Vaswani, N. Shazeer, N. Parmar, et al. Attention is all you need. *NeurIPS*, 2017.
- *Usage:* Transformer 原始架构；Λ-Flow 的对比基线
- *Criticality:* ★★★★★ (基础)

**[Radford et al., 2019]** A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever. Language models are unsupervised multitask learners. OpenAI Technical Report, 2019.
- *Usage:* GPT-2 架构；frozen backbone 实验
- *Criticality:* ★★★★☆ (实验基础)

**[Gu & Dao, 2024]** A. Gu and T. Dao. Mamba: Linear-time sequence modeling with selective state spaces. *ICML*, 2024.
- *Usage:* State-space models 作为相关工作
- *Criticality:* ★★★☆☆ (相关工作)

**[Farsang et al., 2024]** A. Farsang et al. Liquid resistance liquid capacitance networks. *NeurIPS*, 2024.
- *Usage:* Liquid NNs 的扩展
- *Criticality:* ★★☆☆☆ (相关工作)

**[Miyato et al., 2018]** T. Miyato, T. Kataoka, M. Koyama, and Y. Yoshida. Spectral normalization for generative adversarial networks. *ICLR*, 2018.
- *Usage:* 正则化技术；metric predictor 的稳定性
- *Criticality:* ★★☆☆☆ (技术)

---

## Physics-Informed & Geometric Methods

**[Raissi et al., 2019]** M. Raissi, P. Perdikaris, and G. Karniadakis. Physics-informed neural networks. *Journal of Computational Physics*, 378:686–707, 2019.
- *Usage:* PDE + neural networks 的范式；Axiom 3 (covariant SDE) 的动机
- *Criticality:* ★★★☆☆ (动机)

---

## Datasets

**[Cobbe et al., 2021]** K. Cobbe, V. Kosaraju, M. Bavarian, et al. Training verifiers to solve math word problems. *arXiv:2110.14168*, 2021.
- *Usage:* GSM8K 数据集来源
- *Criticality:* ★★★★☆ (数据集)

**[Merity et al., 2016]** S. Merity, C. Xiong, J. Bradbury, and R. Socher. Pointer sentinel mixture models. *arXiv:1609.07843*, 2016.
- *Usage:* WikiText-2 数据集来源
- *Criticality:* ★★★☆☆ (数据集)

---

## Internal / Unpublished

**[HormonicFormer, 2026]** HormonicFormer: A field-theoretic neural framework (abandoned). MIT License, 2026. https://github.com/sdk123132/HormonicFormer
- *Usage:* Proposition 6 (CGL) 的来源；已弃用项目
- *Criticality:* ★★☆☆☆ (历史)

**[Hetero-PC, 2026]** Heteroscedastic Predictive Coding: Layer-wise uncertainty signals for hallucination and OOD detection in language models. Unpublished, 2026.
- *Usage:* 项目前身工作
- *Criticality:* ★★☆☆☆ (历史)

---

## Reference by Section

| 章节 | 主要引用 |
|------|---------|
| §1 Introduction | Amari 2016, Friston 2005, Rao & Ballard 1999 |
| §3 Geometric Foundations | Amari 2016, Martens 2014 |
| §4 Well-Posedness | (标准 SDE 理论) |
| §5 Equivalence & Generalization | (标准 PAC-Bayes) |
| **§6 Separation (T4)** | **Miltersen 1998, Karchmer-Wigderson 1990, Merrill-Sabharwal 2023, Kushilevitz-Nisan 1997, Chiang 2025** |
| §7 Capability Boundary (T5) | Li 2023, Kuhn 2023, Lee 2018 |
| §8 Self-Improvement | Hasani 2020/2022, Farsang 2024 |
| §9 Empirical | Radford 2019, Cobbe 2021, Merity 2016, Li 2023 |
| §10 Open Problems | Chiang 2025 |

---

## BibTeX 完整条目

见 `docs/paper/LambdaFlow_Framework.md` 的 References 部分。

如需导出为 `.bib` 文件，可使用以下命令（需安装 pandoc）：
```bash
pandoc docs/paper/LambdaFlow_Framework.md -t biblatex -o references.bib
```
