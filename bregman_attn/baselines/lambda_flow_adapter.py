# bregman_attn/baselines/lambda_flow_adapter.py
"""Λ-Flow 适配器 — 调用已有的 LambdaFlow 代码作为基线。"""
import sys
import torch

# 将旧代码路径加入搜索路径
sys.path.insert(0, "src")

from lambda_flow.diagnostics.ood_eval_v2 import extract_ood_signals as lambda_flow_signals


def extract_scores(model, input_ids, task="gsm8k"):
    """调用 Λ-Flow 已有的 OOD 信号提取函数。"""
    # 要求 model 是已 patch 了 Λ-Flow 的 GPT2LMHeadModel
    # 这里假设 model 已有 lambda_flow 所需的属性
    return lambda_flow_signals(model, input_ids, task=task)
