#!/usr/bin/env bash
# scripts/run_gate_g2.sh
# Gate G2: PPL 不退化
set -e
cd "$(dirname "$0")/.."
echo "=== Gate G2: PPL non-degeneration ==="
python -m bregman_attn.eval_ppl --config bregman_attn/configs/base.yaml
