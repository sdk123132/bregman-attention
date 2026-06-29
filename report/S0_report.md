# Stage S0 Report

## 产出物
- `bregman_attn/psi.py` —— `ConvexPotential` 严格凸势函数实现
- `tests/test_psi.py` —— 4 项单元测试

## 命令记录
```bash
cd "C:\Users\MR\Desktop\论文\01_新框架"
python -m pytest tests/test_psi.py -v
```

## 关键数字（实测）
- test_bregman_self_zero: **通过** (4/4 tests passed in 17.27s)
- test_bregman_nonnegative: **通过**
- test_zero_units_recover_euclidean: **通过**
- test_hessian_numerical: **通过** (Hessian max error < 1e-4)

## 环境记录
- Python: 3.13.9 (Anaconda base)
- PyTorch: 2.7.1+cu128
- CUDA: Available (RTX 5070)
- 运行命令: `python -m pytest tests/test_psi.py -v`

## 与 Roadmap 的偏差
- 无偏差。`psi.py` 与 `tests/test_psi.py` 严格按路线图 §2.2 实现，无需 erratum。
- 新增 `hess_trace` 方法为 OOD 信号预留接口，属于 roadmap §5.2 的候选信号实现，不违反任何约束。

## 实现要点
- `psi(x) = 0.5||x||^2 + sum_i softplus(w_i^T x + b_i)`，Hessian eigenvalue >= 1
- `init_scale = 0.01`（<= 0.05 限制）
- 手写梯度 `grad_psi` 避免高阶 autograd 数值不稳
- 新增 `hess_trace` 方法供 OOD 信号使用
- `bregman` 实现严格按公式 `D_psi(x||y) = psi(x) - psi(y) - <grad psi(y), x-y>`

## 下一 Stage 前提
4 个单元测试全部通过 → 进入 S1。
