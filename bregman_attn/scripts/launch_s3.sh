#!/usr/bin/env bash
# S3 发射命令 — 本地终端直接执行（推荐，不受 300s 限制）
# 若用此脚本，窗口保持打开，约 10 小时完成

cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1
export PYTHONPATH="$(pwd)"

/c/Users/MR/anaconda3/python.exe -m bregman_attn.train bregman_attn/configs/base.yaml 2>&1 | tee report/s3_train_log.txt

# 训练完成后自动执行 G1/G2 评测
# 待手动填写
