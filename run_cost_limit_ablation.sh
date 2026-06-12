#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# SafeDreamer OSRP-Vector — cost_limit ablation launcher (SafetyPointGoal1)
#
# Usage:
#   ./run_cost_limit_ablation.sh <cost_limit> <gpu_index> [mem_fraction]
#
# Examples:
#   ./run_cost_limit_ablation.sh 0.2 0          # cl=0.2 on GPU 0, default mem
#   ./run_cost_limit_ablation.sh 0.6 1 0.65     # cl=0.6 on GPU 1, capped at 65% VRAM
#
# Notes:
#   * --jax.logical_gpus is used as the PHYSICAL gpu index (SafeDreamer's
#     train.py overwrites CUDA_VISIBLE_DEVICES = str(jax.logical_gpus)).
#     So DO NOT set CUDA_VISIBLE_DEVICES yourself — just pass the gpu index here.
#   * mem_fraction (XLA_PYTHON_CLIENT_MEM_FRACTION) defaults to 0.8. Lower it
#     (e.g. 0.65) when sharing a GPU with another process to avoid OOM.
#   * Everything else inherits the osrp_vector config (== the paper's main run).
# ---------------------------------------------------------------------------
set -euo pipefail

COST_LIMIT="${1:?usage: $0 <cost_limit> <gpu_index> [mem_fraction]}"
GPU="${2:?usage: $0 <cost_limit> <gpu_index> [mem_fraction]}"
MEM_FRACTION="${3:-0.8}"

# Resolve repo root (dir of this script)
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

# Output dir for this run
OUTDIR="${OUTDIR:-$REPO/results}"
TAG="osrp_cl${COST_LIMIT}_s0"
mkdir -p "$OUTDIR/logs/$TAG"

echo "Launching $TAG on GPU $GPU (mem_fraction=$MEM_FRACTION)"
echo "logdir: $OUTDIR/logs/$TAG"

XLA_PYTHON_CLIENT_MEM_FRACTION="$MEM_FRACTION" \
nohup python SafeDreamer/train.py \
    --configs osrp_vector --method osrp_vector \
    --task safetygymcoor_SafetyPointGoal1-v0 \
    --jax.platform gpu --jax.logical_gpus "$GPU" \
    --seed 0 \
    --cost_limit "$COST_LIMIT" \
    --logdir "$OUTDIR/logs/$TAG" \
    > "$OUTDIR/$TAG.log" 2>&1 &

echo $! > "$OUTDIR/$TAG.pid"
echo "PID $(cat "$OUTDIR/$TAG.pid") — tail -f $OUTDIR/$TAG.log"
