# S3 Gate Decision (G1 + G2)

> 本文件在 S3 5000-step 训练完成后填写，由 external reviewer 对照。
> 任意 gate FAIL → 按路线图 §6 决定是否触发 seed retry（仅限一次）。
> 两个 gate 都 PASS + 外部 review 已发出，才进 S4。

---

## G1: ψ 非平凡

### 观测数据
| Layer | ‖∇²ψ−I‖_F / ‖I‖_F |
|---|---|
| L0 | ? |
| L1 | ? |
| L2 | ? |
| L3 | ? |
| L4 | ? |
| L5 | ? |
| L6 | ? |
| L7 | ? |
| L8 | ? |
| L9 | ? |
| L10 | ? |
| L11 | ? |

- **mean across layers**: ?
- **判据**: mean > 0.10
- **结果**: PASS / FAIL

### 辅助验证
- [ ] ψ.W 不是全 0（目视 inspect）
- [ ] ψ.b 不是全 0（目视 inspect）
- [ ] 任意 layer 的 `hess/mean` 在 wandb log 中呈上升趋势（非 flat）

### 若 FAIL
- 是否触发 seed retry (Y/N): ?
- 理由: ?

---

## G2: PPL 不退化

### 观测数据
- GPT-2 baseline val PPL (step 0, frozen): **?** ← 同一 `eval_ppl.py` 跑出的数字
- Bregman trained val PPL (best checkpoint): **?**
- Bregman test PPL (同一 checkpoint): **?**
- **比值** = Bregman test / baseline: **?**
- **判据**: ≤ 1.01
- **结果**: PASS / FAIL

### 诚实检查
- [ ] baseline PPL 不是从 HuggingFace tutorial 文档抄的，是自己跑的
- [ ] 两个 PPL 使用完全相同的 `eval_ppl.py` 协议（滑动窗口 1024/stride 512，只算新 token）
- [ ] 没有 cherry-pick 最优 epoch：用 best val checkpoint 直接跑 test

### 若 FAIL
- 是否触发 seed retry (Y/N): ?
- 理由: ?

---

## 外部 Review

- [ ] S3 report 已发送给至少一位不参本项目的 ML 同行
- 收件人: ?
- 发送时间: ?
- 反馈摘要: ?
- 是否同意 G1/G2 数字 (Y/N): ?

---

## 进入 S4 的决策

| 条件 | 状态 |
|---|---|
| G1 PASS | [ ] / [x] |
| G2 PASS | [ ] / [x] |
| 外部 review 已发出 | [ ] / [x] |

**结论**: □ 进入 S4  □ 触发 seed retry  □ 暂停，等待进一步诊断

- 决策人: ?
- 日期: ?
