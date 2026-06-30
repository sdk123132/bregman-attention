# BLOCKED_G2

> 按 K6 判定表生成：G1=PASS, G2=FAIL → 停止，等待人类签字后启动 seed retry。

## 原始数字（K2-K4）

| 指标 | 值 |
|---|---|
| ppl_test_bregman_trained | 221.9285 |
| ppl_test_gpt2_frozen | 24.3569 |
| ppl_test_psi_zero | 648.6601 |

## 比值

ppl_test_bregman_trained / ppl_test_gpt2_frozen = 221.9285 / 24.3569 = **9.112**

G2 阈值：1.01

## 判定

G2 fail，按 roadmap §6 需换 seed=21260628 重跑一次，等待人类签字后启动。

## 附加观察

- psi_zero PPL (648.66) > trained PPL (221.93) > frozen PPL (24.36)
- 说明 ψ 训练确实改变了 attention 分布（psi_zero 更高），但方向错误——没有保持 PPL
- 可能原因：bf16/fp16 未启用（用户分析 80% 概率）、ψ 初始 scale 或 LR 导致梯度爆炸/崩溃

## 签字栏

- [ ] 人类签字确认启动 seed=21260628 重跑
- [ ] 签字日期：____
- [ ] 签字人：____

---
**本文件生成后，项目停止。不要擅自启动任何后续步骤。**
