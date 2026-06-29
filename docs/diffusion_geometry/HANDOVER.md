# 项目交接文件

> **创建日期**：2026-06-28
> **项目转型**：LambdaFlow（Transformer 几何框架）→ 扩散模型 Wasserstein 几何

---

## 一、转型决策

### 旧方向：LambdaFlow（2025.12 — 2026.06）
- **核心思想**：将 GPT-2 隐藏空间的不确定性 σ² 内化为黎曼度量张量 g = δ + λσ²
- **最终评级**：5.5/10 (C+)，16 个"定理"中仅 1-2 个严格
- **关键教训**：
  1. 对角度量下 Ricci = 0，几何是装饰性的
  2. 理论声称超出实验支撑
  3. PAC-Bayes 有限样本界在实际参数下平凡
- **学术成果**：保留在 `docs/paper/` 和 `docs/proofs/`

### 新方向：扩散模型 Wasserstein 几何（2026.06 — ）
- **核心问题**：扩散模型作为 Wasserstein 空间 P₂(ℝᵈ) 上的梯度流，其几何结构如何决定训练效率、采样质量和泛化能力？
- **理论基础**：`docs/diffusion_geometry/first_principles.md`
- **关键区别**：
  - LambdaFlow 用 Fisher 型度量（参数空间，有限维）
  - 新方向用 Otto 度量（测度空间，无穷维，H⁻¹_ρ）

---

## 二、新方向的三个攻击点

### 攻击点 A：Score 旋度惩罚（优先级 1）
- **问题**：训练好的 score 网络 s_θ 不满足保守场条件（∇ × s_θ ≠ 0）
- **方案**：在 score matching 损失中加入旋度惩罚 λ‖∇ × s_θ‖²
- **文献空白**：Salimans & Ho (2022) 确认问题存在，但无人提出旋度惩罚
- **关键发现**（命题 4.3）：旋度惩罚 ≠ Helmholtz 投影残差，而是高频加权版本
- **验证状态**：理论推导完成，待实验验证

### 攻击点 B：测地线噪声调度（优先级 2）
- **问题**：扩散模型噪声调度 β_t 是启发式的
- **方案**：从 Wasserstein 测地线推导各向异性 β(t)
- **关键公式**：σᵢ²(t) = [(1-t)√λᵢ + t]²（命题 5.3）
- **验证状态**：Gaussian 情形推导完成，非 Gaussian 推广是开放问题

### 攻击点 C：Wasserstein PAC-Bayes（暂缓）
- **问题**：能否用 W₂ 替代 KL 推导泛化界？
- **结论**：不能直接替代。KL 有变分表示（supremum），W₂ 是 infimum，对偶结构不同
- **建议**：暂缓，先做 A 和 B

---

## 三、保留文件说明

### 新方向核心
| 文件 | 说明 |
|---|---|
| `docs/diffusion_geometry/first_principles.md` | 第一性原理推导（8 个部分，完整理论框架） |
| `docs/diffusion_geometry/HANDOVER.md` | 本文件 |

### 旧方向学术成果（历史参考）
| 文件 | 说明 |
|---|---|
| `docs/paper/LambdaFlow_Framework.md` | LambdaFlow 主论文 v4 |
| `docs/paper/ZeroShot_OOD.md` | 零样本 OOD 检测论文 |
| `docs/proofs/` (6 个 v4 证明) | T1, T2, T3.3b', T4, L1, M1 |
| `docs/proofs/archive/` | v1-v3 历史版本 |

### 旧方向源码（数学方法参考）
| 目录 | 说明 | 新方向参考价值 |
|---|---|---|
| `src/lambda_flow/geometry/` | Christoffel 符号、曲率、测地线、Ricci flow | 数学方法可迁移，代码需重写 |
| `src/lambda_flow/metric/` | 异方差度量预测器 | 无直接参考价值 |
| `src/lambda_flow/attention/` | 测地线注意力 | 无直接参考价值 |
| `src/lambda_flow/models/` | Lambda Transformer | 无直接参考价值 |
| `src/lambda_flow/` 其他 | OOD、训练、推理等 | 无直接参考价值 |

### 其他保留
| 文件 | 说明 |
|---|---|
| `docs/reference/REFERENCES.md` | 参考文献（含 Amari 2016, Otto-Villani 2000 等） |
| `pyproject.toml` | Python 项目配置 |
| `.gitignore` | Git 忽略规则 |

---

## 四、已删除文件说明

### 过程性文件（无保留价值）
| 目录/文件 | 内容 | 删除原因 |
|---|---|---|
| `checkpoints/` | 45 个模型权重 (.pt) | 旧方向模型，新方向用不同架构 |
| `logs/` | 训练/评估日志 | 过期日志 |
| `results/` | 实验结果 JSON/PNG | 旧方向实验数据 |
| `scripts/` | 50+ 评估/验证脚本 | 旧方向脚本，新方向会重写 |
| `tests/` | 旧测试 | 旧框架测试 |
| `docs/audit/` | 12 份审计报告 | 旧项目审核，已完成 |
| `docs/guides/` | API/部署/教程 | 旧框架使用指南 |
| `docs/archive/` | 归档论文/图表/表格 | 旧版本快照 |
| `docs/reference/项目交接文档.txt` | LambdaFlow 代码结构说明 | 旧框架交接 |
| `docs/reference/direction_inversion_diagnosis.md` | 方向反转诊断 | 旧方向特定问题 |
| `docs/reference/empirical_finding_uncertainty_compression.md` | 不确定性压缩发现 | 旧方向特定 |
| `docs/reference/python路径和版本.png` | 环境截图 | 无意义 |
| `VERSION.md` | LambdaFlow 版本说明 | 旧方向 |
| `.venv/` | 虚拟环境 | 可重建 |
| `uv.lock` | 依赖锁文件 | 可重建 |
| `**/__pycache__/` | Python 缓存 | 自动生成 |

---

## 五、新方向下一步行动

### 本周
1. 下载三篇核心文献：Otto (2001), JKO (1998), Salimans & Ho (2022)
2. 验证命题 4.2 和 5.3 的推导
3. 搜索 2024-2026 年 "curl penalty score matching" 最新文献

### 本月
4. 在 2D Gaussian mixture 上实现旋度惩罚实验
5. 实现测地线噪声调度并与标准调度对比
6. 写出攻击点 A 的严格定理陈述

### 三个月
7. 完成攻击点 A 的完整理论 + 实验论文初稿

---

## 六、关键诚实约束

1. **Otto 度量 ≠ Fisher-Rao**：Otto = H⁻¹_ρ，Fisher-Rao = L²(ρ⁻¹)
2. **旋度惩罚 ≠ 投影残差**：旋度惩罚是高频加权版本（命题 4.3）
3. **Wasserstein PAC-Bayes 不能直接替代 KL**：对偶结构不同（命题 6.2）
4. **LambdaFlow 源码不能直接迁移到扩散模型**：参数空间 vs 测度空间
5. **所有新推导标注 [新]，已知结果标注引用**

---

> **文档结束**
> 项目已从 LambdaFlow 转型为扩散模型 Wasserstein 几何方向
> 理论基础见 `first_principles.md`
