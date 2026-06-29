# Bregman Attention 技术路线 v0.1

> 给执行体（人或 LLM agent）的硬性约定：
> - 凡是写"必须 / 不可 / 不要"的地方，**不要质疑、不要替换、不要补充**。
> - 凡是写"可选 / 默认"的地方，**保持默认即可，除非你已通过 §6 的 gate**。
> - 文档里出现的所有数字（学习率、维度、阈值、seed）**都是字面量，不要四舍五入**。
> - 不要新增章节、不要重命名文件、不要把目录扁平化。

---

## 0. 一句话目标

替换 Transformer 的 `softmax(QKᵀ/√d)`，改为
$$
\alpha_{ij} = \mathrm{softmax}_j\bigl(-D_{\psi_\theta}(k_j \,\|\, q_i)/T\bigr),
$$
其中 $\psi_\theta$ 是**学到的严格凸函数**，$D_\psi$ 是 Bregman divergence。然后在 §6 的可证伪 gate 下验证它**严格优于** softmax 注意力 + 三个强基线，否则丢弃此路径。

---

## 1. 数学前置（必读、不可跳过）

### 1.1 Bregman divergence 定义

设 $\psi : \mathbb{R}^d \to \mathbb{R}$ 严格凸、$C^2$、可微。对任意 $x, y \in \mathbb{R}^d$：

$$
D_\psi(x \,\|\, y) := \psi(x) - \psi(y) - \langle \nabla\psi(y), x - y \rangle .
$$

性质（必须记住）：
- (B1) $D_\psi(x\|y) \geq 0$，等号当且仅当 $x = y$。
- (B2) **不对称**：$D_\psi(x\|y) \neq D_\psi(y\|x)$ 一般情况下。
- (B3) **不满足三角不等式**——所以它不是 metric，是 divergence。
- (B4) 关于第一个参数严格凸。
- (B5) 局部展开：$D_\psi(x\|y) = \frac{1}{2}(x-y)^\top \nabla^2\psi(y)(x-y) + O(\|x-y\|^3)$。
  - **关键直觉**：$\nabla^2\psi(y)$ 是"在 $y$ 这一点的局部度量张量"。整个方案的"输入依赖几何"由 ψ 的 Hessian 提供，**不需要任何 Christoffel 符号 / Ricci 张量**。

### 1.2 与 softmax 注意力的关系

取 $\psi(x) = \frac{1}{2}\|x\|^2$：
$$
D_\psi(k\|q) = \tfrac{1}{2}\|k\|^2 - \tfrac{1}{2}\|q\|^2 - \langle q, k-q \rangle = \tfrac{1}{2}\|k-q\|^2 .
$$
所以
$$
-D_\psi(k_j\|q_i)/T = \tfrac{1}{T}\langle q_i, k_j\rangle - \tfrac{1}{2T}\|k_j\|^2 - \tfrac{1}{2T}\|q_i\|^2 .
$$
softmax 对 $j$ 取归一化时，$\|q_i\|^2$ 项（与 $j$ 无关）被吸收，**剩余项与标准 attention 相差一个 key-norm 惩罚 $-\|k_j\|^2/(2T)$**。

> **重要**：这意味着即使 $\psi = \frac{1}{2}\|\cdot\|^2$（"零曲率"），Bregman attention **也不等于标准 attention**。这不是 bug。详见 §2.4 的"baseline equivalence test"。

### 1.3 参数化：保证严格凸的最小化形式

$$
\boxed{\;\psi_\theta(x) = \tfrac{1}{2}\|x\|^2 + \sum_{i=1}^m \mathrm{softplus}(w_i^\top x + b_i)\;}
$$

- $w_i \in \mathbb{R}^d, b_i \in \mathbb{R}$，共 $m(d+1)$ 个参数。
- softplus $= \log(1+e^z)$ 是凸函数。
- 凸性证明：$\frac{1}{2}\|x\|^2$ 严格凸；$\mathrm{softplus}\circ\text{affine}$ 凸；凸函数之和凸；严格凸 + 凸 = 严格凸。**不需要再证**。
- 梯度（手动给出，避免 autograd 数值不稳）：
  $$
  \nabla\psi(x) = x + \sum_i \sigma(w_i^\top x + b_i)\, w_i, \qquad \sigma = \text{sigmoid}.
  $$
- Hessian：
  $$
  \nabla^2\psi(x) = I + \sum_i \sigma'(w_i^\top x + b_i)\, w_i w_i^\top, \qquad \sigma'(z) = \sigma(z)(1-\sigma(z)) \in [0, 1/4].
  $$
  → eigenvalues $\geq 1$，严格正定。

### 1.4 不要做的事

- ❌ 不要用 ICNN（Input-Convex NN, [Amos et al. 2017]）的全连接堆叠形式作为首选——它需要权重非负约束、训练敏感。
- ❌ 不要让 ψ 直接输出 attention 分数——必须经过 $D_\psi$ 公式。
- ❌ 不要让 ψ 跨 head 不同——每层一个 ψ，**所有 head 共享**（理由：head 间度量统一，方便消融）。
- ❌ 不要训练 backbone——backbone 在所有阶段都冻结。
- ❌ 不要替换 LayerNorm、FFN、残差结构。**只动 attention 的 score 计算**。

---

## 2. 架构与代码骨架

### 2.1 模块清单

```
bregman_attn/
├── psi.py                  # ConvexPotential
├── attention.py            # BregmanAttention
├── model.py                # patch_gpt2_with_bregman(model)
├── data.py                 # WikiText-2 / Pythia data loaders
├── train.py                # 训练入口
├── eval_ppl.py             # PPL 评测
├── eval_ood.py             # OOD AUROC 评测
├── baselines/
│   ├── mahalanobis.py
│   ├── softmax_entropy.py
│   └── lambda_flow_adapter.py  # 调你已有的 Λ-Flow 代码
├── configs/
│   ├── base.yaml
│   └── pythia_410m.yaml
└── scripts/
    ├── run_gate_g1.sh
    ├── run_gate_g2.sh
    ├── run_gate_g3.sh
    ├── run_gate_g4.sh
    └── run_all.sh
```

**不要把任何一个文件放到别处，不要合并文件，不要新增文件。**

### 2.2 `psi.py` —— ConvexPotential

签名（必须照抄）：

```python
# bregman_attn/psi.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvexPotential(nn.Module):
    """
    psi(x) = 0.5 * ||x||^2 + sum_i softplus(w_i^T x + b_i)

    严格凸，C^2，Hessian eigenvalue >= 1。
    """
    def __init__(self, dim: int, num_units: int = 256, init_scale: float = 0.01):
        super().__init__()
        self.dim = dim
        self.num_units = num_units
        # 小初始化：训练初期 psi ≈ 0.5 * ||x||^2，行为接近欧氏
        self.W = nn.Parameter(torch.randn(num_units, dim) * init_scale)
        self.b = nn.Parameter(torch.zeros(num_units))

    def psi(self, x: torch.Tensor) -> torch.Tensor:
        # x: [..., dim] -> [...]
        z = F.linear(x, self.W, self.b)            # [..., num_units]
        return 0.5 * x.pow(2).sum(dim=-1) + F.softplus(z).sum(dim=-1)

    def grad_psi(self, x: torch.Tensor) -> torch.Tensor:
        # 手写梯度，避免高阶 autograd
        z = F.linear(x, self.W, self.b)            # [..., num_units]
        sig = torch.sigmoid(z)                     # [..., num_units]
        return x + torch.einsum('...m,md->...d', sig, self.W)

    def bregman(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        D_psi(x || y) = psi(x) - psi(y) - <grad psi(y), x - y>
        x, y: [..., dim], broadcastable.
        return: [...]
        """
        psi_x = self.psi(x)
        psi_y = self.psi(y)
        gy = self.grad_psi(y)
        cross = (gy * (x - y)).sum(dim=-1)
        return psi_x - psi_y - cross
```

**单元测试（必须存在，路径 `tests/test_psi.py`）**：
1. `D_psi(x, x) == 0`（容忍 `1e-5`）。
2. `D_psi(x, y) >= -1e-5` 在 1000 个随机 (x,y) 上。
3. 当 `num_units = 0` 时（构造一个特殊 init），`D_psi(x,y) ≈ 0.5*||x-y||^2`。
4. Hessian 数值验证：`torch.autograd.functional.hessian(psi.psi, x)` 与解析 Hessian 误差 `< 1e-4`。

### 2.3 `attention.py` —— BregmanAttention

**Pairwise Bregman 的高效计算（必须按下面的展开式做，不要用 broadcast 直接算 N×N 个 D_ψ）：**

$$
D_\psi(k_j \| q_i) = \psi(k_j) - \psi(q_i) - \langle \nabla\psi(q_i), k_j - q_i\rangle
$$

展开：
$$
= \psi(k_j) - \psi(q_i) - \langle \nabla\psi(q_i), k_j\rangle + \langle \nabla\psi(q_i), q_i\rangle .
$$

设
- $a_j := \psi(k_j)$，形状 `[B, H, S]`
- $b_i := \psi(q_i) - \langle \nabla\psi(q_i), q_i\rangle$，形状 `[B, H, S]`
- $G_i := \nabla\psi(q_i)$，形状 `[B, H, S, d]`

则
$$
D_\psi(k_j\|q_i) = a_j - b_i - \langle G_i, k_j\rangle .
$$

矩阵形式：`D[i,j] = a[None,:] - b[:,None] - G @ K^T`。

签名：

```python
# bregman_attn/attention.py
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D
from .psi import ConvexPotential

class BregmanAttention(nn.Module):
    """
    Drop-in replacement for GPT2Attention. Backbone weights (c_attn, c_proj)
    are copied from GPT-2 and frozen by default; only psi is trainable
    unless `train_proj=True`.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int,
        psi_units: int = 256,
        temperature: float | None = None,   # None -> sqrt(d_head)
        max_seq_len: int = 1024,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.temperature = temperature or math.sqrt(self.head_dim)

        self.c_attn = Conv1D(3 * dim, dim)
        self.c_proj = Conv1D(dim, dim)

        # 一个 psi per layer, head_dim 维, head 之间共享
        self.psi = ConvexPotential(self.head_dim, num_units=psi_units)

        causal = torch.triu(
            torch.ones(max_seq_len, max_seq_len, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, x: torch.Tensor, attention_mask=None, **kwargs) -> torch.Tensor:
        B, S, D = x.shape
        H, dh = self.num_heads, self.head_dim

        qkv = self.c_attn(x)                                  # [B, S, 3D]
        q, k, v = qkv.split(D, dim=-1)
        q = q.view(B, S, H, dh).transpose(1, 2)               # [B, H, S, dh]
        k = k.view(B, S, H, dh).transpose(1, 2)
        v = v.view(B, S, H, dh).transpose(1, 2)

        # a_j = psi(k_j),  b_i = psi(q_i) - <grad psi(q_i), q_i>
        a = self.psi.psi(k)                                   # [B, H, S]
        psi_q = self.psi.psi(q)
        grad_q = self.psi.grad_psi(q)                         # [B, H, S, dh]
        b = psi_q - (grad_q * q).sum(dim=-1)                  # [B, H, S]

        # D[i,j] = a[j] - b[i] - <grad_q[i], k[j]>
        cross = torch.matmul(grad_q, k.transpose(-2, -1))     # [B, H, S, S]
        D = a.unsqueeze(-2) - b.unsqueeze(-1) - cross         # [B, H, S, S]
        D = D.clamp(min=0.0)                                  # 数值安全

        scores = -D / self.temperature

        # causal mask
        mask = self.causal_mask[:S, :S].unsqueeze(0).unsqueeze(0)
        scores = scores.masked_fill(mask, float("-inf"))

        if attention_mask is not None:
            # HF 风格 attention_mask: [B, 1, 1, S]，加性
            scores = scores + attention_mask

        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, S, D)
        return self.c_proj(out)
```

**不要做的事**：
- ❌ 不要用 `torch.cdist` 或 vmap，会把内存爆掉。
- ❌ 不要把 `psi(k)` 算在 `q` 的 batch 维度上（k 和 q 是同一个 tensor，但 grad_psi 只算 q）。
- ❌ 不要去手动 fuse 因果掩码到 cross matmul（用 score masking 即可）。

### 2.4 Baseline equivalence test（必须写）

`tests/test_attention_baseline.py`：构造一个 `BregmanAttention`，把 `psi.W` 强行置零（→ ψ = ½‖·‖²）。然后：
- 对随机输入比较 `BregmanAttention.forward(x)` 与一个手写的 `softmax(QKᵀ/√d - ‖K‖²/(2√d))` 实现的输出。
- 误差 `< 1e-5`。
- 通过此测试是 §6 Gate G0 的前提。

### 2.5 `model.py` —— GPT-2 patch

```python
# bregman_attn/model.py
import torch
from transformers import GPT2LMHeadModel
from .attention import BregmanAttention

def patch_gpt2_with_bregman(
    model: GPT2LMHeadModel,
    psi_units: int = 256,
    freeze_proj: bool = True,
) -> GPT2LMHeadModel:
    cfg = model.config
    for block in model.transformer.h:
        old = block.attn
        new = BregmanAttention(
            dim=cfg.n_embd,
            num_heads=cfg.n_head,
            psi_units=psi_units,
            max_seq_len=cfg.n_positions,
        ).to(next(old.parameters()).device, dtype=next(old.parameters()).dtype)
        with torch.no_grad():
            new.c_attn.weight.copy_(old.c_attn.weight)
            new.c_attn.bias.copy_(old.c_attn.bias)
            new.c_proj.weight.copy_(old.c_proj.weight)
            new.c_proj.bias.copy_(old.c_proj.bias)
        if freeze_proj:
            new.c_attn.weight.requires_grad_(False)
            new.c_attn.bias.requires_grad_(False)
            new.c_proj.weight.requires_grad_(False)
            new.c_proj.bias.requires_grad_(False)
        block.attn = new
    # 冻结 backbone 的所有非 psi 参数
    for n, p in model.named_parameters():
        if "psi" not in n:
            p.requires_grad_(False)
    return model
```

---

## 3. 数据与协议（与 Λ-Flow 论文 §9.1 对齐，确保可对账）

### 3.1 数据集（**不要换**）

| 用途 | 数据集 | 切分 |
|---|---|---|
| 训练 (ID) | WikiText-2-raw-v1 | `train` (~2M tokens) |
| 验证 (ID, dev) | WikiText-2-raw-v1 | `validation` |
| 测试 (ID, test) | WikiText-2-raw-v1 | `test` |
| OOD 任务 1：domain | GSM8K | `test` 前 1000 题，拼接 question+answer |
| OOD 任务 2：structural | code_search_net (Python) | `test` 前 1000 个函数 docstring+code |
| OOD 任务 3：factual | HaluEval (qa split) | `test` 前 1000 对 (real, hallucinated) |

加载脚本：`bregman_attn/data.py`，使用 `datasets` 库的 `load_dataset`。**不要本地化路径、不要预处理后保存中间文件**。

### 3.2 切分协议（防止 §6 cherry-picking）

- 在 WikiText-2 `validation` 上做所有超参选择（layer 编号、温度 T、$\psi_\text{units}$、λ 等）。
- 在 WikiText-2 `test` 上报告 PPL（一次性）。
- 在每个 OOD 任务上：
  - 从其 `test` 拆 50/50 为 `ood-dev` / `ood-test`（**用 seed=20260628 固定切分**）。
  - 在 `ood-dev` 上选 (layer, T)；在 `ood-test` 上报告 AUROC（一次性）。
- **测试集 AUROC 一旦上报，不允许返回去调参**。如果你想再跑，必须在论文里写"我们改动了协议"。

### 3.3 训练超参（**不要改**）

| 项 | 值 |
|---|---|
| Backbone | `gpt2` (124M, HF checkpoint) |
| 冻结策略 | backbone 全冻，c_attn/c_proj 冻，只训 ψ |
| 优化器 | AdamW |
| Learning rate | 5e-4（注意：比 Λ-Flow 高一个量级，因为只训 ψ） |
| Weight decay | 0.0（凸函数参数化已经够正则） |
| Warmup | 500 steps linear |
| Schedule | cosine to 0 |
| Batch (tokens) | 8 sequences × 1024 tokens |
| Steps | 5000 |
| Precision | bf16 if Ampere+, else fp16 |
| Grad clip | 1.0 |
| Seed | 20260628 |
| Eval every | 500 steps |
| Early stop | patience=3 on val PPL |

`psi_units` 默认 256（每层 ≈ 0.2M 参数，12 层 ≈ 2.4M，**比 Λ-Flow 的 3.5M 少**，便于声称参数公平）。

---

## 4. 训练循环（伪代码可直接翻译为 PyTorch）

```python
# bregman_attn/train.py
import torch, yaml, random
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2LMHeadModel, GPT2TokenizerFast
from .model import patch_gpt2_with_bregman
from .data import wikitext2_loader

def main(cfg_path: str):
    cfg = yaml.safe_load(open(cfg_path))
    torch.manual_seed(cfg["seed"]); random.seed(cfg["seed"])

    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    model = GPT2LMHeadModel.from_pretrained("gpt2").cuda()
    model = patch_gpt2_with_bregman(model, psi_units=cfg["psi_units"])

    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(trainable) > 0
    opt = AdamW(trainable, lr=cfg["lr"], weight_decay=0.0)

    def lr_lambda(step):
        if step < cfg["warmup"]:
            return step / cfg["warmup"]
        prog = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
        return 0.5 * (1 + math.cos(math.pi * prog))
    sched = LambdaLR(opt, lr_lambda)

    train_iter = wikitext2_loader(tok, split="train",
                                  batch_seqs=cfg["batch_seqs"],
                                  seq_len=1024, infinite=True)

    best_val = float("inf"); patience = 0
    for step in range(cfg["steps"]):
        batch = next(train_iter)
        out = model(input_ids=batch["input_ids"].cuda(),
                    labels=batch["input_ids"].cuda())
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step(); sched.step(); opt.zero_grad()

        if (step+1) % cfg["eval_every"] == 0:
            val_ppl = evaluate_ppl(model, tok, split="validation")
            if val_ppl < best_val - 1e-3:
                best_val = val_ppl; patience = 0
                torch.save(model.state_dict(), cfg["ckpt"])
            else:
                patience += 1
                if patience >= 3: break
```

**禁止**：
- ❌ 不要加 mixup / dropout / EMA / 任何"训练 tricks"，先把裸基线跑出来。
- ❌ 不要 fp32 精度，会跑不完。
- ❌ 不要把 backbone 解冻，"反正只多了几百万参数"——会污染对照。

---

## 5. 评测（**指标和协议都不可改**）

### 5.1 PPL 评测

`eval_ppl.py`：对 WikiText-2 test 用滑动窗口 1024，stride 512，标准 perplexity 计算。**与 HuggingFace tutorial 一致**。报 `ppl_test`。

### 5.2 OOD AUROC 评测

对每个待测信号 `s(x)`（每个样本一个标量），sklearn `roc_auc_score(labels, s)`，**不做方向翻转**。如果某层 AUROC < 0.5，照实上报；不要写 "inv"。

候选信号（每个都要算）：
1. `s_bregman_layer_ℓ(x)`：在 layer ℓ 的 BregmanAttention 出口取 `D[i,j]` 的对角 mean（即 `D[i,i]`）按 token 平均。**这是主信号**。
2. `s_bregman_psi_layer_ℓ(x)`：`psi(h)` 在 layer ℓ 的 token mean。
3. `s_bregman_hess_layer_ℓ(x)`：`trace(∇²ψ(h)) - d` 在 layer ℓ 的 token mean。

选层方式：在 `ood-dev` 上对每个信号选 best ℓ，在 `ood-test` 上报 AUROC。

### 5.3 基线（**全部要跑**）

| 基线 | 描述 |
|---|---|
| `softmax_entropy` | 最后一层 next-token softmax 熵的 token mean |
| `mahalanobis` | [Lee et al. 2018]，用 WikiText-2 train 拟合 layer ℓ 的均值/协方差，取最小 Mahalanobis 距离 |
| `lambda_flow` | 调你已有的 Λ-Flow checkpoint（**同样冻结 GPT-2 + 3.5M ψ 参数**），按相同协议跑 OOD |
| `bregman_psi_zero` | 把 BregmanAttention 的 ψ 强制为 ½‖·‖²（不训练），跑同一评测，作为"几何无效"的下界 |

---

## 6. 可证伪 gate（**任何一项 fail 就停掉这条路径**）

| Gate | 名称 | 判据 | 通过则进入 |
|---|---|---|---|
| G0 | Baseline equivalence | §2.4 单元测试通过；ψ.W=0 时与手写 baseline 误差 < 1e-5 | 训练 |
| G1 | ψ 非平凡 | 训练后 `mean over layers of ‖∇²ψ(h̄) - I‖_F / ‖I‖_F > 0.10`（`h̄` 为 100 个 val batch 的均值激活） | G2 |
| G2 | PPL 不退化 | `ppl_test(Bregman) ≤ ppl_test(GPT-2) × 1.01` | G3 |
| G3 | OOD 击败 Mahalanobis | mean AUROC over {GSM8K, code-OOD} 比 Mahalanobis baseline 至少 +0.03，在 `ood-test` 上 | G4 |
| G4 | OOD 击败 Λ-Flow | mean AUROC over {GSM8K, code-OOD} ≥ Λ-Flow 在同协议下的最佳值 | G5 |
| G5 | 规模保留 | 在 Pythia-410M 上重跑 G1–G4，G3 / G4 gain 保持 ≥ 0.02 | 写论文 |

> Gate 失败时**不要**说"我们再调一下超参"。每个 gate 允许重跑一次（换 seed 21260628），第二次仍失败则**这条路径死亡**。诚实写进 negative results。

---

## 7. 阶段性 milestone（顺序不可调换）

| Stage | 产出物 | 通过判据 |
|---|---|---|
| S0 | `psi.py` + `tests/test_psi.py` 全绿 | 4 个单元测试通过 |
| S1 | `attention.py` + `tests/test_attention_baseline.py` 全绿 | Gate G0 通过 |
| S2 | `train.py` 跑通 100 steps，loss 下降，无 NaN | step-100 loss < step-0 loss |
| S3 | 5000-step 训练 + `eval_ppl.py` | Gate G1 + G2 通过 |
| S4 | 跑完 4 个基线 + Bregman 的 OOD 评测 | 一张完整的 AUROC 表 |
| S5 | Gate G3 / G4 判定 | 详见 §6 |
| S6 | Pythia-410M 重跑 | Gate G5 判定 |
| S7 | 论文初稿 | §10 提交物清单 |

**每个 stage 必须产出 `report/Sx_report.md`，记录命令、commit hash、关键数字**。没写 report 不许进下一 stage。

---

## 8. 反作弊清单（你最容易犯的错，必须自查）

1. **测试集泄漏**：OOD 测试集的样本不要进入 train / ood-dev。Hash 校验：每个 split 算一遍样本 hash，存到 `report/data_hashes.json`。
2. **方向翻转**：禁止用 `max(AUROC, 1 - AUROC)`。一旦写了这行代码，你已经在作弊。
3. **多层 cherry-pick**：选最佳层只能在 `ood-dev`，不能在 `ood-test`。验证：把 `ood-test` 评测函数里关于 layer selection 的逻辑删掉，只接受一个 `--layer` 参数。
4. **基线不公平**：Mahalanobis / softmax-entropy 必须 access 同一组隐状态（同样的 frozen GPT-2 layer 输出），不要给 Bregman 多看 attention 内部信号而不给基线看。
5. **温度自由度**：T = √d_head 是默认；如果你想调 T，必须把 T 也作为 ψ 的一部分（写进 trainable params），而不是手动 grid search。
6. **psi 初始化偷跑**：`init_scale` 不要超过 0.05，否则 ψ 在 step 0 就远离 ½‖·‖²，G0 测试可能侥幸通过但 G1 是"先天的"而非训练得到的。
7. **数值不稳定隐藏**：`D.clamp(min=0)` 之后必须打印每个 batch 被 clamp 的 fraction，写到 wandb / tensorboard。如果 > 1%，说明 ψ 实现有 bug。
8. **OOD label 反了**：HaluEval 里 "real" 是 ID, "hallucinated" 是 OOD，label=1 给 OOD，label=0 给 ID。**写死在 data.py 里，加 unit test**。

---

## 9. 备用路径：Random-Feature Kernel Attention（如果 Bregman 路径在 G3 死亡）

只在 Gate G3 失败后启动。

替换公式：
$$
\alpha_{ij} = \mathrm{softmax}_j\bigl(\phi_\theta(q_i)^\top \phi_\theta(k_j) / T\bigr),
$$
其中 $\phi_\theta : \mathbb{R}^{d_\text{head}} \to \mathbb{R}^{2m}$ 是学到的 random Fourier features：
$$
\phi_\theta(x) = \frac{1}{\sqrt{m}} \bigl[\cos(W x), \sin(W x)\bigr], \quad W \in \mathbb{R}^{m \times d_\text{head}}.
$$
W 可训练，$m = 128$。这对应一个学到的 shift-invariant kernel $k_\theta(x,y) = \mathbb{E}[\phi(x)^\top \phi(y)]$。

代码骨架与 §2 一致，只把 `ConvexPotential` 换成 `RandomFeatureMap`，把 attention 内部的 `D` 计算换成 `phi(q) @ phi(k)^T`。

**所有 gate（G0 改为 "ψ=identity 时退化为 cosine kernel"）和 §6 / §7 流程保持不变**。不要双轨同时进行——按时间窗口先杀死 Bregman 再启动 RFF。

---

## 10. 提交物清单（论文交付前必须齐）

1. `bregman_attn/` 完整代码，pytest 全绿。
2. `report/` 目录：S0–S7 共 8 份 markdown，每份含命令 + 关键数字 + commit hash。
3. `report/results_table.md`：包含
   - PPL: GPT-2 vs Bregman-ψ₀ vs Bregman-trained
   - AUROC: 3 个任务 × 4 个基线 × 2 个 Bregman 信号
   - Hessian 偏离度：`‖∇²ψ - I‖_F / ‖I‖_F` per layer
4. `report/ablations.md`：psi_units ∈ {0, 64, 256, 1024} 各跑一次的 PPL / AUROC。
5. `report/scale.md`：Pythia-410M 的 G1–G4 结果。
6. `report/data_hashes.json`：所有 split 的 SHA-256。
7. `report/negative_results.md`：失败的 gate、原因、是否触发路径死亡。
8. `paper/draft.md`：≤ 8 页（NeurIPS 格式估算）。结构：
   - Abstract：1 段，给出 G3 / G4 数字。
   - §1 Why Bregman, not Riemannian（半页，**禁止**用"流形 / Ricci / geodesic"任何一词，除非作为对比批判 Λ-Flow）。
   - §2 Method（含 §1.1–§1.3 数学，§2.3 公式）。
   - §3 Experiments（含完整 §6 gate 通过证据）。
   - §4 Negative results：哪些 gate 你差点没过，HaluEval 为何依旧不行。
   - §5 Limitations & relation to Λ-Flow。

---

## 11. 一页 cheat sheet

```
Goal:  attention score = -D_psi(k || q) / T
       psi(x) = 0.5||x||^2 + sum_i softplus(w_i^T x + b_i)
       D_psi(x||y) = psi(x) - psi(y) - <grad psi(y), x - y>

Gates (in order; failing any kills the path):
  G0: psi.W=0 attention == hand-baseline   (<1e-5)
  G1: ||Hessian - I||_F / ||I||_F > 0.10   (post-training)
  G2: PPL_test <= 1.01 * GPT-2 baseline
  G3: AUROC_OOD - AUROC_Mahalanobis >= 0.03
  G4: AUROC_OOD >= Lambda-Flow AUROC
  G5: G3/G4 still holds on Pythia-410M (>= 0.02 gain)

Forbidden:
  - direction flipping ("inv")
  - test-set hyperparameter tuning
  - unfreezing backbone
  - "we'll just tune lr a bit more"
  - calling anything "geodesic" / "Ricci" / "manifold"
```

---

**文档结束。如果你（执行体）在执行过程中产生任何疑问，先回到 §0 的硬性约定，再看 §6 gate。两边都没覆盖的疑问，**停下来问人**，不要自己改协议。**
