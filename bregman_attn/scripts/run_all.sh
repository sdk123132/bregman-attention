#!/usr/bin/env bash
# scripts/run_all.sh
# 顺序运行 Gate G0 -> G4
# Roadmap §2.1 只列 G1-G4 shell scripts；G0 是单元测试，不单独成 .sh
set -e
cd "$(dirname "$0")/.."

# G0: Baseline equivalence (pytest)
echo "=== Gate G0: Baseline equivalence ==="
python -m pytest tests/test_attention_baseline.py -v

bash bregman_attn/scripts/run_gate_g1.sh
bash bregman_attn/scripts/run_gate_g2.sh
bash bregman_attn/scripts/run_gate_g3.sh
bash bregman_attn/scripts/run_gate_g4.sh
echo "=== All gates passed. ==="
