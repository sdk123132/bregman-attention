# bregman_attn/baselines/mahalanobis.py
"""Mahalanobis 距离 OOD 基线 [Lee et al. 2018]。"""
import torch
from bregman_attn.eval_ood import fit_mahalanobis_stats, _extract_mahalanobis_scores


def fit_stats(model, tok, n_samples=5000, batch_size=8):
    """在 WikiText-2 train 上拟合 layer-wise 均值/协方差。"""
    return fit_mahalanobis_stats(model, tok, n_samples=n_samples, batch_size=batch_size)


def extract_scores(model, input_ids, fit_stats):
    """提取 Mahalanobis 距离分数。"""
    return _extract_mahalanobis_scores(model, input_ids, fit_stats)
