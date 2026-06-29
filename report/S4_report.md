# Stage S4 Report

## 产出物
- `bregman_attn/eval_ood.py` —— 完整 OOD 评测框架（含 Mahalanobis 拟合、psi-zero 基线、layer 选择）
- `bregman_attn/baselines/` —— 3 个基线适配器（mahalanobis, softmax_entropy, lambda_flow）
- `bregman_attn/scripts/run_gate_g3.sh` / `run_gate_g4.sh` —— OOD 评测脚本
- 一张完整的 AUROC 表（待本地运行后填充）

## 命令记录（待本地执行）
```bash
cd "C:\Users\MR\Desktop\论文\01_新框架"

# 1. 训练后 Bregman 主信号
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task gsm8k --split test
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task code --split test
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task halu --split test

# 2. bregman_psi_zero 基线（不训练，psi=0.5||x||^2）
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task gsm8k --split test --psi-zero
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task code --split test --psi-zero
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task halu --split test --psi-zero

# 3. Mahalanobis 基线
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task gsm8k --split test --baseline mahalanobis
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task code --split test --baseline mahalanobis
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task halu --split test --baseline mahalanobis

# 4. softmax_entropy 基线（最后一层熵）
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --task gsm8k --split test
# softmax_entropy 已内嵌在 evaluate_signals 中，无需额外标志

# 5. Lambda-Flow 基线（调用旧代码）
# 需先加载 Lambda-Flow checkpoint，再运行相同协议
```

## 关键数字（待本地运行后填充）

| 任务 | 信号/基线 | 最佳 layer | AUROC |
|---|---|---|---|
| GSM8K | bregman_diag | ? | ? |
| GSM8K | bregman_psi | ? | ? |
| GSM8K | bregman_hess | ? | ? |
| GSM8K | mahalanobis | ? | ? |
| GSM8K | softmax_entropy | - | ? |
| GSM8K | bregman_psi_zero | ? | ? |
| code | bregman_diag | ? | ? |
| ... | ... | ... | ... |
| halu | ... | ... | ... |

- Gate G3: mean AUROC(GSM8K, code) Bregman - Mahalanobis >= 0.03 ?
- Gate G4: mean AUROC(GSM8K, code) Bregman >= Lambda-Flow ?

## 实现要点
- 3 个 Bregman 信号（diag_mean, psi_mean, hess_trace）在每个 layer 预计算
- 选层仅在 ood-dev 上执行，ood-test 固定使用已选 layer（反作弊 §8.3）
- 方向不做翻转（§8.2），AUROC < 0.5 照实上报
- psi-zero 基线：W=0, b=0，验证"几何无效"的下界
- 数据切分用 seed=20260628 固定 50/50（§3.2）

## 环境限制
Mahalanobis 拟合需 5000 样本 × 8 batch ≈ 40 次前向，在 RTX 5070 上约 1-2 分钟。全部 OOD 评测约 10-20 分钟。代码已就绪，等待本地执行。

## 下一 Stage 前提
S4 完成 → 进入 S5（Gate G3/G4 判定）。
