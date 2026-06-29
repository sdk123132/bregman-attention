#!/usr/bin/env bash
# scripts/run_gate_g3.sh
# Gate G3: OOD 击败 Mahalanobis
set -e
cd "$(dirname "$0")/.."
echo "=== Gate G3: OOD beats Mahalanobis ==="
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --baseline mahalanobis
