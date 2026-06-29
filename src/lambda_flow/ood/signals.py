"""LambdaFlow OOD 信号提取模块。"""
from typing import Dict, List, Tuple, Optional
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import GPT2LMHeadModel
from lambda_flow.models.lambda_transformer import LambdaTransformer


class GDiagExtractor:
    """从 Lambda-Transformer 提取各层 ``g_diag`` 信号。"""

    def __init__(
        self,
        checkpoint_path: str,
        config,
        lambda_scale: float = 0.1,
        device: str = "cuda",
    ):
        self.model = LambdaTransformer(config, lambda_scale=lambda_scale, use_cgl=False).to(device)
        self.model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def extract(
        self,
        input_ids: torch.Tensor,
        layer_range: Tuple[int, int] = (0, 12),
    ) -> Dict[str, float]:
        """提取 ``g_diag`` 相关信号。

        Returns:
            信号字典，键如 ``g_mean_L0``、``g_max_L0``、``g_std_L0``。
        """
        outputs = self.model(input_ids)
        g_diags = outputs["g_diags"]  # [L, B, S, D]
        signals = {}
        for layer_idx in range(layer_range[0], layer_range[1]):
            g = g_diags[layer_idx]
            signals[f"g_mean_L{layer_idx}"] = g.mean().item()
            signals[f"g_max_L{layer_idx}"] = g.max().item()
            signals[f"g_std_L{layer_idx}"] = g.std().item()
        return signals


class AttentionExtractor:
    """从标准 GPT-2 提取各层注意力信号。"""

    def __init__(self, device: str = "cuda"):
        self.model = GPT2LMHeadModel.from_pretrained(
            "gpt2", attn_implementation="eager"
        ).to(device)
        self.model.eval()
        self.device = device

    @torch.no_grad()
    def extract(
        self,
        input_ids: torch.Tensor,
        layer_range: Tuple[int, int] = (0, 12),
    ) -> Dict[str, float]:
        """提取注意力相关信号。

        Returns:
            信号字典，键如 ``attn_entropy_L0``、``attn_max_L0``。
        """
        outputs = self.model(input_ids, output_attentions=True)
        attentions = outputs.attentions
        signals = {}
        for layer_idx in range(layer_range[0], layer_range[1]):
            attn = attentions[layer_idx]
            attn_probs = attn + 1e-10
            entropy = -(attn_probs * torch.log(attn_probs)).sum(dim=-1)
            signals[f"attn_entropy_L{layer_idx}"] = entropy.mean().item()
            max_attn = attn.max(dim=-1)[0]
            signals[f"attn_max_L{layer_idx}"] = max_attn.mean().item()
        return signals


@torch.no_grad()
def extract_g_diag_per_layer(
    model,
    dataloader: DataLoader,
    device: str,
    num_layers: int = 12,
) -> List[List[float]]:
    """提取每个样本在每层的 ``g_diag`` 均值。

    Returns:
        外层列表长度为 ``num_layers``，内层列表为各样本分数。
    """
    model.eval()
    all_layer_scores = [[] for _ in range(num_layers)]

    for batch in tqdm(dataloader, desc="Extract g_diag"):
        input_ids = batch["input_ids"].to(device)
        outputs = model(input_ids)
        g_diags = outputs["g_diags"]  # shape: (num_layers, B, S, D)

        for layer_idx in range(num_layers):
            layer_g = g_diags[layer_idx]  # (B, S, D)
            score = (layer_g - 1.0).mean(dim=[1, 2])  # (B,)
            all_layer_scores[layer_idx].extend(score.cpu().numpy().tolist())

    return all_layer_scores


# ============================================================================
# 增强信号：层间自由能梯度与全局语义一致性（Coder 2 — HaluEval 增强）
# ============================================================================

@torch.no_grad()
def compute_free_energy_gradient(
    g_diags: torch.Tensor,
    log_vars: torch.Tensor,
    lambda_scale: float = 0.1,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """计算层间自由能梯度信号。

    理论基础：Friston 自由能 Φ = 精度加权预测误差 + 熵正则。
    在 Λ-Flow 中，g_diag = 1 + λ·σ²，故 g_diag−1 编码预测误差幅度；
    log_var 编码 log(σ²)。层间自由能的累积反映模型对输入的“惊讶”积累——
    OOD/幻觉输入应在深层累积更高自由能。

    Args:
        g_diags: ``[L, B, S, D]`` 每层每 token 的度量张量对角。
        log_vars: ``[L, B, S, D]`` 每层每 token 的 log(σ²)。
        lambda_scale: Λ-Flow 的 λ 系数。
        eps: 数值稳定常数。

    Returns:
        字典，包含：
        - ``fe_per_layer``: ``[L, B]`` 每层自由能（对 S, D 平均）。
        - ``fe_gradient``: ``[L-1, B]`` 层间自由能变化率 ΔΦ/Δz。
        - ``cumulative_fe``: ``[B]`` 累积自由能（建议用于 HaluEval）。
        - ``fe_peak``: ``[B]`` 层间最大自由能跳跃（对 Code-OOD 敏感）。
    """
    # σ² 与精度
    log_var_clamped = torch.clamp(log_vars, min=-10.0, max=10.0)
    sigma_sq = torch.exp(log_var_clamped) + eps
    precision = 1.0 / sigma_sq

    # 预测误差：g_diag 偏离身份度量 1 的程度
    # 在 Λ-Flow 中 g_diag = 1 + λ·σ²，所以误差项直接取 (g_diag - 1)²
    prediction_error = (g_diags - 1.0) ** 2

    # 自由能密度：精度加权误差 + 熵正则（log_var 本身即为熵相关项）
    free_energy = precision * prediction_error + log_var_clamped  # [L, B, S, D]

    # 每层的自由能：在空间维度上取平均，保留 batch 维度
    fe_per_layer = free_energy.mean(dim=[2, 3])  # [L, B]

    # 层间梯度：相邻层自由能的变化率（离散 dz=1）
    fe_gradient = fe_per_layer[1:, :] - fe_per_layer[:-1, :]  # [L-1, B]

    # 累积自由能：全层求和（或平均）——对持续语义不一致更敏感
    cumulative_fe = fe_per_layer.sum(dim=0)  # [B]

    # 峰值自由能跳跃：捕捉最剧烈的层间变化（中层突变标志）
    fe_peak = fe_gradient.abs().max(dim=0).values  # [B]

    # 新增：token 级自由能（对序列平均）——用于后续 token 级分析
    fe_per_token = free_energy.mean(dim=-1)  # [L, B, S]

    return {
        "fe_per_layer": fe_per_layer,
        "fe_gradient": fe_gradient,
        "cumulative_fe": cumulative_fe,
        "fe_peak": fe_peak,
        "fe_per_token": fe_per_token,
    }


@torch.no_grad()
def compute_semantic_consistency(
    g_diag_layer: torch.Tensor,
    method: str = "effective_rank",
    eps: float = 1e-6,
) -> torch.Tensor:
    """计算全局语义一致性信号（基于 g_diag 的 token 间结构）。

    理论基础：正常语义序列中，token 的不确定性受语法/语义结构约束，
    g_diag 在 token 间的协方差矩阵呈现低秩或低有效秩；幻觉序列中，
    部分 token 被强制压入不自然的语义流形，导致不确定性模式混乱，
    协方差矩阵的有效秩升高。因此用协方差矩阵的奇异值熵（有效秩）
    作为一致性度量——有效秩越低，一致性越高。

    Args:
        g_diag_layer: ``[B, S, D]`` 单层的 g_diag。
        method: 结构度量方法，可选 ``"effective_rank"`` 或 ``"spectral_gap"``。
        eps: 数值稳定常数。

    Returns:
        ``[B]`` 结构分数。method="effective_rank" 时返回有效秩（越高越 OOD）。
    """
    B, S, D = g_diag_layer.shape

    # 1. 对 g_diag 做中心化：关注各 token 相对平均不确定性的偏差
    g_centered = g_diag_layer - g_diag_layer.mean(dim=1, keepdim=True)  # [B, S, D]

    # 2. 计算 token 间协方差矩阵（以 D 维度为特征，S 维度为样本）
    cov = torch.bmm(g_centered, g_centered.transpose(1, 2)) / (D + eps)  # [B, S, S]

    # 3. 奇异值分解
    u, s, v = torch.svd(cov)  # s: [B, S]

    if method == "effective_rank":
        # 4. 奇异值归一化后计算熵 -> 有效秩
        s_sum = s.sum(dim=1, keepdim=True) + eps
        p = s / s_sum
        entropy = -(p * torch.log(p + eps)).sum(dim=1)  # [B]
        effective_rank = torch.exp(entropy)  # [B]
        return effective_rank
    elif method == "spectral_gap":
        # 谱间隙：最大与次大奇异值之差（越大表示越结构化）
        if S > 1:
            gap = (s[:, 0] - s[:, 1]) / (s[:, 0] + eps)
            return gap
        else:
            return torch.ones(B, device=g_diag_layer.device, dtype=g_diag_layer.dtype)
    else:
        raise ValueError(f"Unknown method: {method}")


@torch.no_grad()
def compute_uncertainty_mismatch(
    g_diag_layer: torch.Tensor,
    logits: torch.Tensor,
    eps: float = 1e-10,
) -> torch.Tensor:
    """计算不确定性-置信度不匹配信号（Uncertainty-Confidence Mismatch）。

    理论基础：正常语义中，模型的内部不确定性（g_diag）与预测熵
    （logits 上的分布熵）应正相关——越不确定的 token，其下一 token
    预测也越弥散。幻觉/错误语义中，模型可能出现“自信地错”：
    g_diag 高（内部表征不自然）但预测熵低（被锁定在连贯的虚假叙述）。
    此时 g_diag 与预测熵的跨 token 相关系数降低甚至为负。

    Args:
        g_diag_layer: ``[B, S, D]`` 单层的 g_diag。
        logits: ``[B, S, V]`` 最终层 logits（next-token 预测分布）。
        eps: 数值稳定常数。

    Returns:
        ``[B]`` 不匹配分数。越高表示越 OOD（越不匹配）。
    """
    B, S, D = g_diag_layer.shape

    # 1. 逐 token 预测熵
    probs = torch.softmax(logits, dim=-1)  # [B, S, V]
    entropy = -(probs * torch.log(probs + eps)).sum(dim=-1)  # [B, S]

    # 2. 逐 token g_diag（对 D 维度平均）
    g_per_token = g_diag_layer.mean(dim=-1)  # [B, S]

    # 3. 跨 token 皮尔逊相关系数
    mismatch_scores = []
    for b in range(B):
        g = g_per_token[b]  # [S]
        h = entropy[b]      # [S]
        g_c = g - g.mean()
        h_c = h - h.mean()
        g_norm = g_c.norm()
        h_norm = h_c.norm()
        # 若任一变量为常数，无法计算相关，回退到 0.5（中性不匹配）
        if g_norm < eps or h_norm < eps:
            mismatch_scores.append(0.5)
            continue
        corr = (g_c * h_c).sum() / (g_norm * h_norm)
        # 处理数值异常
        if not torch.isfinite(corr):
            mismatch_scores.append(0.5)
            continue
        mismatch_scores.append(1.0 - corr.item())
    return torch.tensor(mismatch_scores, device=g_diag_layer.device, dtype=g_diag_layer.dtype)


@torch.no_grad()
def compute_g_diag_spikiness(
    g_diag_layer: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """计算 g_diag 的序列级尖峰度（spikiness）。

    理论基础：正常文本中，token 间的不确定性分布相对平滑；幻觉文本中，
    个别 token 可能因被强制压入不自然语义空间而呈现异常高的 g_diag，
    导致分布出现尖峰。尖峰度（kurtosis）或最大/均值比可捕捉此现象。

    Args:
        g_diag_layer: ``[B, S, D]`` 单层的 g_diag。
        eps: 数值稳定常数。

    Returns:
        ``[B]`` 尖峰度分数（越高越 OOD）。
    """
    # 对 D 维度取平均，得到逐 token 分数
    g_per_token = g_diag_layer.mean(dim=-1)  # [B, S]
    mean_g = g_per_token.mean(dim=1, keepdim=True)  # [B, 1]
    std_g = g_per_token.std(dim=1, keepdim=True) + eps  # [B, 1]
    z = (g_per_token - mean_g) / std_g  # [B, S]
    kurtosis = (z ** 4).mean(dim=1)  # [B]
    # 替换 NaN/Inf（理论上 std_g 加 eps 后不应出现，但做保险）
    kurtosis = torch.where(torch.isfinite(kurtosis), kurtosis, torch.zeros_like(kurtosis))
    return kurtosis


@torch.no_grad()
def compute_layer_trajectory_variance(
    g_diags: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """计算 g_diag 的跨层轨迹方差（Layer Trajectory Variance）。

    理论基础：正常文本中，模型逐层处理信息，每个 token 的 g_diag
    通常沿层演化趋于稳定；幻觉文本中，模型因内部矛盾而持续“挣扎”，
    导致各 token 的 g_diag 在跨层轨迹上波动更大。

    Args:
        g_diags: ``[L, B, S, D]`` 所有层的 g_diag。
        eps: 数值稳定常数。

    Returns:
        ``[L, B]`` 轨迹方差（对每层，计算到该层为止的累积轨迹方差）。
        Layer 0 返回 0.0（无轨迹变化）。
    """
    L, B, S, D = g_diags.shape
    # 对 D 维度取平均 -> [L, B, S]
    g_per_token = g_diags.mean(dim=-1)
    # 累积到当前层的方差
    traj_var = []
    for l in range(L):
        g_slice = g_per_token[: l + 1, :, :]  # [l+1, B, S]
        if l == 0:
            # 只有一层，无变化，轨迹方差为 0
            var = torch.zeros(B, S, device=g_diags.device, dtype=g_diags.dtype)
        else:
            var = g_slice.var(dim=0, unbiased=False)  # [B, S]
        traj_var.append(var.mean(dim=1))  # [B]
    return torch.stack(traj_var, dim=0)  # [L, B]


@torch.no_grad()
def extract_enhanced_signals_per_layer(
    model,
    dataloader: DataLoader,
    device: str,
    num_layers: int = 12,
) -> Dict[str, List[List[float]]]:
    """提取每层增强信号（兼容原有 ``extract_g_diag_per_layer`` 的返回结构）。

    返回字典，每个键对应 ``[num_layers][num_samples]`` 的列表结构。
    """
    model.eval()

    # 预分配：外层长度 num_layers，内层累积样本
    all_g_mean = [[] for _ in range(num_layers)]
    all_g_std = [[] for _ in range(num_layers)]
    all_g_max = [[] for _ in range(num_layers)]
    all_fe_cum = [[] for _ in range(num_layers)]
    all_sem_cons = [[] for _ in range(num_layers)]
    all_mismatch = [[] for _ in range(num_layers)]
    all_spikiness = [[] for _ in range(num_layers)]
    all_traj_var = [[] for _ in range(num_layers)]

    for batch in tqdm(dataloader, desc="Extract enhanced signals"):
        input_ids = batch["input_ids"].to(device)
        outputs = model(input_ids)
        g_diags = outputs["g_diags"]  # [L, B, S, D]
        log_vars = outputs["log_vars"]  # [L, B, S, D]
        logits = outputs["logits"]  # [B, S, V]

        # 先计算全局自由能梯度（与层无关的部分）
        fe_dict = compute_free_energy_gradient(g_diags, log_vars)
        fe_per_layer = fe_dict["fe_per_layer"]  # [L, B]

        # 跨层轨迹方差（一次性计算）
        traj_var_all = compute_layer_trajectory_variance(g_diags)  # [L, B]

        for layer_idx in range(num_layers):
            g = g_diags[layer_idx]  # [B, S, D]

            # 1. 原有 g_mean 信号（保留兼容）
            g_mean_score = (g - 1.0).mean(dim=[1, 2])  # [B]
            all_g_mean[layer_idx].extend(g_mean_score.cpu().numpy().tolist())

            # 2. g_std 与 g_max
            g_std_score = g.std(dim=[1, 2])
            g_max_score = g.max(dim=2).values.max(dim=1).values - 1.0
            all_g_std[layer_idx].extend(g_std_score.cpu().numpy().tolist())
            all_g_max[layer_idx].extend(g_max_score.cpu().numpy().tolist())

            # 3. 自由能：到该层为止的累积
            if layer_idx == 0:
                fe_score = fe_per_layer[0]
            else:
                fe_score = fe_per_layer[: layer_idx + 1].sum(dim=0)  # [B]
            all_fe_cum[layer_idx].extend(fe_score.cpu().numpy().tolist())

            # 4. 语义一致性：该层 g_diag 的 token 间有效秩
            eff_rank = compute_semantic_consistency(g, method="effective_rank")
            all_sem_cons[layer_idx].extend(eff_rank.cpu().numpy().tolist())

            # 5. 不确定性-置信度不匹配
            mm = compute_uncertainty_mismatch(g, logits)
            all_mismatch[layer_idx].extend(mm.cpu().numpy().tolist())

            # 6. 尖峰度
            spik = compute_g_diag_spikiness(g)
            all_spikiness[layer_idx].extend(spik.cpu().numpy().tolist())

            # 7. 跨层轨迹方差
            all_traj_var[layer_idx].extend(traj_var_all[layer_idx].cpu().numpy().tolist())

    return {
        "g_mean": all_g_mean,
        "g_std": all_g_std,
        "g_max": all_g_max,
        "fe_cumulative": all_fe_cum,
        "semantic_consistency": all_sem_cons,
        "uncertainty_mismatch": all_mismatch,
        "spikiness": all_spikiness,
        "traj_var": all_traj_var,
    }


def compute_g_diag_mean(g: torch.Tensor) -> float:
    """计算单样本单层 ``g_diag`` 均值。"""
    return g.mean().item()


@torch.no_grad()
def free_energy_gradient_signal(
    g_diags: torch.Tensor,
    log_vars: torch.Tensor,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """计算层间自由能梯度信号。

    理论基础：Friston 自由能 Φ = 精度加权预测误差 + 熵正则。
    在 Λ-Flow 中，g_diag = 1 + λ·σ²，故 g_diag−1 编码预测误差幅度；
    log_var 编码 log(σ²)。层间自由能的累积反映模型对输入的“惊讶”积累——
    OOD/幻觉输入应在深层累积更高自由能。

    Args:
        g_diags: ``[L, B, S, D]`` 每层每 token 的度量张量对角。
        log_vars: ``[L, B, S, D]`` 每层每 token 的 log(σ²)。
        eps: 数值稳定常数。

    Returns:
        字典，包含：
        - ``fe_per_layer``: ``[L, B]`` 每层自由能（对 S, D 平均）。
        - ``fe_gradient``: ``[L-1, B]`` 层间自由能变化率 ΔΦ/Δz。
        - ``cumulative_fe``: ``[B]`` 累积自由能（建议用于 HaluEval）。
        - ``peak_fe_layer``: ``[B]`` 自由能峰值所在层。
    """
    # 数值稳定性：clamp 到 [-5, 3]
    log_var_clamped = torch.clamp(log_vars, min=-5.0, max=3.0)

    # 精度：precision = 1/σ² = exp(-log_var)
    precision = torch.exp(-log_var_clamped)

    # 预测误差：(g_diag - 1)²
    prediction_error = (g_diags - 1.0) ** 2

    # 精度加权预测误差 + 熵正则（log_var 本身即为熵相关项）
    free_energy = precision * prediction_error + log_var_clamped  # [L, B, S, D]

    # 每层自由能：在空间维度上取平均，保留 batch 维度
    fe_per_layer = free_energy.mean(dim=[2, 3])  # [L, B]

    # 层间梯度：相邻层自由能的变化率（离散 dz=1）
    fe_gradient = fe_per_layer[1:, :] - fe_per_layer[:-1, :]  # [L-1, B]

    # 累积自由能：全层求和
    cumulative_fe = fe_per_layer.sum(dim=0)  # [B]

    # 自由能峰值所在层
    peak_fe_layer = fe_per_layer.argmax(dim=0)  # [B]

    return {
        "fe_per_layer": fe_per_layer,
        "fe_gradient": fe_gradient,
        "cumulative_fe": cumulative_fe,
        "peak_fe_layer": peak_fe_layer,
    }


@torch.no_grad()
def semantic_consistency_signal(
    g_diag_layer: torch.Tensor,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    """计算语义一致性信号（基于单层 g_diag 的 token 间结构）。

    理论基础：在幻觉序列中，token 的不确定性与上下文的相关性被破坏。
    正常语义中，相邻 token 的 g_diag 有结构（语法位置相关），幻觉中混乱。
    通过 g_diag 矩阵的 SVD 奇异值熵（有效秩）和 token 间相关性来度量一致性。

    Args:
        g_diag_layer: ``[B, S, D]`` 某层的 g_diag。
        eps: 数值稳定常数。

    Returns:
        字典，包含：
        - ``effective_rank``: ``[B]`` 奇异值熵（高 = 结构复杂/混乱，低 = 结构简单/一致）。
        - ``correlation_structure``: ``[B]`` 平均 token 间相关系数。
        - ``consistency_score``: ``[B]`` 综合一致性分数（越高 = 越一致/正常）。
    """
    B, S, D = g_diag_layer.shape

    # 1. SVD（批次 SVD，对每样本的 [S, D] 矩阵）
    u, s, vh = torch.linalg.svd(g_diag_layer, full_matrices=False)  # s: [B, min(S, D)]

    # 2. 奇异值归一化
    s_sum = s.sum(dim=1, keepdim=True) + eps
    s_norm = s / s_sum

    # 3. 有效秩（奇异值熵）
    entropy = -(s_norm * torch.log(s_norm + eps)).sum(dim=1)  # [B]
    effective_rank = torch.exp(entropy)  # [B]

    # 4. Token 间相关性（Pearson 相关矩阵的上三角均值）
    g_centered = g_diag_layer - g_diag_layer.mean(dim=1, keepdim=True)  # [B, S, D]
    # 无偏方差估计，避免除以零
    var = (g_centered ** 2).sum(dim=2) / D + eps  # [B, S]
    std = torch.sqrt(var)  # [B, S]
    std_outer = std.unsqueeze(2) * std.unsqueeze(1)  # [B, S, S]
    cov = torch.bmm(g_centered, g_centered.transpose(1, 2)) / D  # [B, S, S]
    corr = cov / std_outer  # [B, S, S]
    # 上三角（不含对角）均值
    mask = torch.triu(torch.ones(S, S, device=g_diag_layer.device, dtype=torch.bool), diagonal=1)
    correlation_structure = corr[:, mask].mean(dim=1)  # [B]

    # 5. 综合一致性分数：1 - 归一化熵 + 平均相关性
    max_rank = min(S, D)
    normalized_entropy = effective_rank / max_rank  # [B]
    consistency_score = 1.0 - normalized_entropy + correlation_structure  # [B]

    return {
        "effective_rank": effective_rank,
        "correlation_structure": correlation_structure,
        "consistency_score": consistency_score,
    }



def compute_g_diag_max(g: torch.Tensor) -> float:
    """计算单样本单层 ``g_diag`` 最大值。"""
    return g.max().item()


def compute_g_diag_std(g: torch.Tensor) -> float:
    """计算单样本单层 ``g_diag`` 标准差。"""
    return g.std().item()


def compute_attention_entropy(attn: torch.Tensor) -> float:
    """计算注意力熵。"""
    attn_probs = attn + 1e-10
    entropy = -(attn_probs * torch.log(attn_probs)).sum(dim=-1)
    return entropy.mean().item()


def compute_attention_max(attn: torch.Tensor) -> float:
    """计算注意力最大权重的均值。"""
    return attn.max(dim=-1)[0].mean().item()


def compute_g_diag_grad(
    model: LambdaTransformer,
    input_ids: torch.Tensor,
    layer_idx: int = 0,
) -> float:
    """计算 ``g_diag`` 对输入嵌入的梯度范数（辅助接口）。

    对连续隐状态 ``h = wte(input_ids) + wpe(position_ids)`` 求梯度，
    衡量输入微小扰动对第 ``layer_idx`` 层度量的敏感度。

    Args:
        model: LambdaTransformer 实例。
        input_ids: ``[B, S]`` 输入 token IDs。
        layer_idx: 目标层索引。

    Returns:
        梯度范数（标量）。若无法计算则返回 0.0。
    """
    # 构造连续嵌入（对离散 input_ids 不做 requires_grad）
    position_ids = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
    h = model.wte(input_ids) + model.wpe(position_ids)
    h.requires_grad_(True)

    # 手动通过 block 层计算到目标层，获取该层 g_diag
    for i in range(layer_idx + 1):
        block = model.lambda_blocks[0] if model.shared_weights else model.lambda_blocks[i]
        h, g_diag = block(h, z=i, return_full=False)

    grad = torch.autograd.grad(
        g_diag.sum(), h, retain_graph=True, allow_unused=True
    )[0]
    if grad is None:
        return 0.0
    return grad.norm().item()
