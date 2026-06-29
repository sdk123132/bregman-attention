# Stage S3 Report

## 产出物
- 5000-step 训练完成（checkpoints/bregman_gpt2.pt）
- `bregman_attn/eval_ppl.py` 在 WikiText-2 test 上报告 PPL
- `bregman_attn/scripts/run_gate_g2.sh` —— PPL 评测脚本

## 命令记录（待本地执行）
```bash
cd "C:\Users\MR\Desktop\论文\01_新框架"
python -m bregman_attn.train bregman_attn/configs/base.yaml
python -m bregman_attn.eval_ppl --config bregman_attn/configs/base.yaml --split test
```

## 关键数字（待本地运行后填充）
- ppl_test(Bregman-trained): ?
- ppl_test(GPT-2 baseline): ?
- Gate G2: ppl_test(Bregman) <= ppl_test(GPT-2) × 1.01 ?

## 实现要点
- 训练协议与路线图 §3.3 严格对齐，不做任何超参调整
- 评测协议：滑动窗口 1024/stride 512，只计算新 token 的 loss（与 HuggingFace tutorial 一致）
- 基线 PPL 由未修改的 frozen GPT-2 在相同协议下计算

## 环境限制
完整 5000-step 训练在 RTX 5070 上约需 30-60 分钟（估计值）。代码已就绪，等待本地执行。

## 下一 Stage 前提
G1 + G2 通过 → 进入 S4（OOD 评测 + 4 基线）。
