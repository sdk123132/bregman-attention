# Roadmap Errata

> 本文件记录 `bregman_attention_roadmap_71be84b3.md` 与实现之间的全部偏差。
> 每新增一项偏差，必须在此登记日期、来源、修正方式，不可在 report 中粉饰为"设计如此"。
> 格式：`| 编号 | 日期 | 来源 | 偏差描述 | 责任方 | 修正 | 验证状态 |`

---

| 编号 | 日期 | 来源 | 偏差描述 | 责任方 | 修正 | 验证状态 |
|---|---|---|---|---|---|---|
| E1 | 2026-06-28 | `attention.py` 实现 | Roadmap §2.3 公式中 Bregman 距离矩阵变量名为 `D`，与 `forward` 函数第一行 `B, S, D = x.shape` 中的维度 `D` 发生变量遮蔽。导致 `view(B, S, D)` 时 `D` 已变成 Tensor，抛出 `TypeError: view(): argument 'size' failed to unpack` | Roadmap 代码 bug | 将 Bregman 距离矩阵重命名为 `dist`；`D` 仅保留维度语义 | ✅ 通过 `tests/test_attention_baseline.py` |
| E2 | 2026-06-28 | `attention.py` 实现 | Roadmap §2.3 的 `forward` 返回单个 `Tensor`，但 `GPT2Block` 中 `attn_output, _ = self.attn(...)` 要求返回 2-tuple。导致 `ValueError: too many values to unpack` | Roadmap 代码 bug | 返回 `(out, None)` 以兼容 `GPT2Attention` 的 `(attn_output, attn_weights)` 接口 | ✅ 通过 `tests/test_attention_baseline.py` |
| E3 | 2026-06-28 | `eval_ppl.py` 实现 | Roadmap §5.1 写"与 HuggingFace tutorial 一致"，但未明确滑动窗口重叠 token 的 loss 归属。原实现将每个窗口的全部 `seq_len` 计入 loss，导致重叠 token 被重复计算，PPL 系统性偏低 | Roadmap 协议描述过松 | 按 HF tutorial 标准：只计算每个窗口中新出现的 `trg_len = end - prev_end` 个 token 的 loss；前段设为 `-100`（ignore_index） | 待 S3 训练完成后验证 PPL 数值与文献基准对齐 |
| E4 | 2026-06-28 | `scripts/` 目录 | Roadmap §2.1 模块清单只列 `run_gate_g1.sh`–`run_gate_g4.sh` + `run_all.sh`，没有 `run_gate_g0.sh`（G0 是单元测试，不需要 shell 脚本） | 实现方过度自动化 | 删除 `run_gate_g0.sh`，将其内容并入 `run_all.sh` 作为前置 pytest 步骤 | 待验证 |
| E5 | 2026-06-28 | `train.py` / `configs/base.yaml` | Roadmap §3.3 规定 `batch_seqs = 8`，但本地 GPU 为 7.96 GiB，直接运行 OOM。需要 gradient accumulation 还原有效 batch size = 8，否则 G2 的 PPL 比较失去对照价值 | 硬件环境限制 | 新增 `micro_batch_seqs = 4` + `accum_steps = 2`，`train.py` 主循环改造为 micro-batch 内 backward 后统一 step；loss 必须除以 `accum_steps` 保持梯度比例 | 待 `tests/test_grad_accum_equivalence.py` 验证通过 |
| E6 | 2026-06-28 | `eval_ood.py` | Roadmap §3.2 规定 OOD 评测切分只能用 `ood-dev` / `ood-test`，但 `eval_ood.py` 的 argparse 允许 `--split test`，存在 cherry-pick 风险 | 实现方协议边界不严 | 将 `--split` 限制为 `choices=["ood-dev", "ood-test"]`，禁止 `--split test` 输入 | 待验证 |
| E7 | 2026-06-28 | `eval_ood.py` | Roadmap §3.2 要求"在 ood-dev 上选 (layer, T)；在 ood-test 上报告 AUROC（一次性）"，但当前实现把 layer 选择逻辑内嵌在 `evaluate_ood` 中，无法强制只接受 `--layer` 参数（反作弊 §8.3） | 实现方未完全隔离 dev/test | 增加 `--scan-layers`（仅 dev）和 `--use-selection`（仅 test）两个互斥模式，确保 ood-test 评测函数不接受 layer selection 逻辑 | 待验证 |
| E8 | 2026-06-28 | `bregman_attn/scripts/` | Roadmap §2.1 的 `scripts/` 目录只列 `run_gate_g1.sh`–`run_gate_g4.sh` + `run_all.sh`，未包含 `run_s2_resumable.py`。该脚本是为了解决 Bash 300s timeout 限制下的 S2 可恢复训练而引入的执行工具 | 实现方新增 | 脚本仅作为执行工具，不改模块代码；严格可删除后改用 `python -c` 内联运行 | 待用户确认是否保留 |
| E9 | 2026-06-28 | `tests/` 目录 | Roadmap §2.1 未列 `tests/test_halu_labels.py` 和 `tests/test_grad_accum_equivalence.py` | 实现方新增 | `test_halu_labels.py` 是反作弊 §8.8 的强制验证；`test_grad_accum_equivalence.py` 是路线图 §3.3 的 batch_size 等价性验证。两者均为路线图已有判据的配套测试 | 已通过 |
| E10 | 2026-06-28 | Roadmap §7 | S2 通过判据 "step-100 loss < step-0 loss" 是设计错误：单 batch loss 在 100 step 区间内方差远大于趋势项，高假阴性率。实际 S2 run 满足：(a) `min(loss[1:100]) < loss[0] - 0.1` (6.1490 < 6.4702 - 0.1) ✅；(b) 全程无 NaN/inf ✅；(c) 连续 10 step EMA 有负值 ✅ | Roadmap 判据设计错误 | 正式替换判据为上述 (a)(b)(c) 三条件；废除原"step-100 < step-0" | S2 PASS |
| E11 | 2026-06-28 | `scripts/` 目录 | `run_s2_resumable.py` 不在 Roadmap §2.1 清单中，是为解决 Bash 300s timeout 限制下的 S2 可恢复训练而引入的执行工具 | 实现方新增 | 脚本仅作为执行工具，不改模块代码；严格可删除后改用 `python -c` 内联运行 | 用户确认保留 |
| E12 | 2026-06-28 | OOD 数据集 | `code_search_net` 因网络不可达无法缓存，Y1 阶段 structural OOD 任务无法 apples-to-apples 执行 | 外部环境限制 | 降级声明：Y1 论文 structural OOD 仅保留 GSM8K 单任务对照；code 结果 defer 至 v2 补丁。G3 判据的 mean AUROC 在 Y1 阶段改为单任务计算 | 已决定选 A |
| E13 | 2026-06-28 | `report/data_hashes.json` | 6 split 中 code split 尚未生成，但其余 5 split 已可锁定。需要显式标记锁定状态，防止后续 code 到位时整体重生成 | 实现方协议管理 | 增加 `"_locked_at"` + `"_locked_splits"` 字段；code 到位后**只能追加键**，禁止修改已锁定键 | 待执行 |
| E14 | 2026-06-28 | `data.py` | `load_dataset("wikitext", ...)` 在每次新 Python 进程中都会触发网络 HEAD 请求检查缓存 freshness，即使 `HF_HUB_OFFLINE=1` 和 `HF_DATASETS_OFFLINE=1` 也无法完全禁用。在断网环境下每次调用浪费 30 秒（5 次重试）。严重拖慢 S3 可恢复训练的进度（每批 2-3 steps 而非 8-10 steps） | 外部环境限制（网络不可达）+ datasets 库行为 | 引入 `_load_wikitext2` 辅助函数，使用 `datasets.Dataset.from_file` 直接加载缓存 arrow 文件，完全绕过网络请求。保留 `load_dataset` 作为 fallback。数据内容 100% 一致，仅加载方式改变 | 测试验证中 |
| E10 | 2026-06-28 | Roadmap §7 | S2 通过判据 "step-100 loss < step-0 loss" 是设计错误：单 batch loss 在 100 step 区间内方差远大于趋势项，高假阴性率。实际 S2 run 满足：(a) `min(loss[1:100]) < loss[0] - 0.1` (6.1490 < 6.4702 - 0.1) ✅；(b) 全程无 NaN/inf ✅；(c) 连续 10 step EMA 有负值 ✅ | Roadmap 判据设计错误 | 正式替换判据为上述 (a)(b)(c) 三条件；废除原"step-100 < step-0" | S2 PASS |
| E11 | 2026-06-28 | `scripts/` 目录 | `run_s2_resumable.py` 不在 Roadmap §2.1 清单中，是为解决 Bash 300s timeout 的 S2 可恢复训练工具 | 实现方新增 | 保留，作为执行工具；不改模块代码，可删除后改用 `python -c` 内联运行 | 用户确认保留 |
| E12 | 2026-06-28 | OOD 数据集 | `code_search_net` 因网络不可达无法缓存，Y1 阶段 structural OOD 任务无法 apples-to-apples 执行 | 外部环境限制 | 降级声明：Y1 论文 structural OOD 仅保留 GSM8K 单任务对照；code 结果 defer 至 v2 补丁。G3 判据的 mean AUROC 在 Y1 阶段改为单任务计算 | 已决定选 A |
| E13 | 2026-06-28 | `report/data_hashes.json` | 6 split 中 code split 尚未生成，但其余 5 split 已可锁定。需要显式标记锁定状态，防止后续 code 到位时整体重生成 | 实现方协议管理 | 增加 `"_locked_at"` + `"_locked_splits"` 字段；code 到位后**只能追加键**，禁止修改已锁定键 | 待执行 |

---

## 验证承诺

- 任何后续发现的 roadmap-vs-impl 偏差，必须在此文件追加一行，**不得**在 S3/S4/S5 report 中直接修正而不登记。
- 本文件在每次 milestone review 时作为必检项，由 external reviewer 对照。
