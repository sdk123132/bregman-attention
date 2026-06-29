#!/usr/bin/env bash
# scripts/run_gate_g4.sh
# Gate G4: OOD 击败 Λ-Flow
set -e
cd "$(dirname "$0")/.."
echo "=== Gate G4: OOD beats Lambda-Flow ==="
python -m bregman_attn.eval_ood --config bregman_attn/configs/base.yaml --baseline lambda_flow
