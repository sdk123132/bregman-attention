#!/usr/bin/env bash
# scripts/run_gate_g1.sh
# Gate G1: ψ 非平凡
set -e
cd "$(dirname "$0")/.."
echo "=== Gate G1: ψ non-trivial ==="
python -m pytest tests/test_psi.py -v
echo "Running training to evaluate post-training Hessian deviation..."
python -m bregman_attn.train bregman_attn/configs/base.yaml
python -m bregman_attn.eval_ood --gate g1 --config bregman_attn/configs/base.yaml
