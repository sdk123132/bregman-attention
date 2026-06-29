# Stage S1 Report

## 产出物
- `bregman_attn/attention.py` —— `BregmanAttention` 替换 GPT2Attention
- `tests/test_attention_baseline.py` —— Gate G0 baseline equivalence test
- `bregman_attn/scripts/run_all.sh` —— 合并后的 G0-G4 执行脚本（G0 作为 pytest 前置步骤）

## 命令记录
```bash
cd "C:\Users\MR\Desktop\论文\01_新框架"
python -m pytest tests/test_attention_baseline.py -v
```

## 关键数字（实测）
- G0: **通过** (test_baseline_equivalence PASSED in 11.19s, max diff < 1e-5)

## 环境记录
- Python: 3.13.9 (Anaconda base)
- PyTorch: 2.7.1+cu128
- CUDA: Available (RTX 5070)

## Roadmap Erratum（S1 相关）
- **E1**: `attention.py` 中 Bregman 距离矩阵变量名 `D` 与 `forward` 首行 `B, S, D = x.shape` 中的维度 `D` 发生遮蔽。已重命名为 `dist`。
- **E2**: `BregmanAttention.forward` 返回单个 `Tensor`，但 `GPT2Block` 解包要求 `(attn_output, attn_weights)` 2-tuple。已改为 `return out, None`。
- **E4**: 原 `scripts/run_gate_g0.sh` 不在 roadmap §2.1 目录清单中，已删除并合并入 `run_all.sh` 作为 pytest 前置步骤。
- 以上偏差均登记于 `report/roadmap_errata.md`。

## 实现要点
- `BregmanAttention` 严格按路线图 §2.3 展开式实现高效 pairwise Bregman 计算
- `dist[i,j] = a[j] - b[i] - G_i @ K_j^T`，避免 O(N^2) 个 D_psi 直接广播
- `dist.clamp(min=0.0)` 数值安全，同时保存诊断信号 `_last_D`, `_last_psi_q`, `_last_hess_trace` 供 OOD 评测使用
- 温度 `T = sqrt(d_head)`，默认 `psi_units = 256`
- 因果掩码预注册为 buffer，不手动 fuse 到 cross matmul
- 冻结 backbone（c_attn, c_proj），只训练 psi

## 下一 Stage 前提
G0 通过 → 进入 S2（训练 100 steps 验证 loss 下降）。
