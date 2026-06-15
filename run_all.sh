#!/usr/bin/env bash
# =============================================================================
# run_all.sh — Full paper reproduction pipeline
#
# Trains C-DDQN for every (U, seed) combination required by the paper,
# then runs evaluation and generates all figures.
#
# Estimated runtime:  ~12–24 hours on a modern GPU
#                     ~3–5 days on CPU only
#
# Usage:
#   chmod +x run_all.sh
#   ./run_all.sh                 # full 200 000 steps, 10 seeds
#   ./run_all.sh --quick         # 5 000 steps (sanity check, ~15 min)
# =============================================================================

set -e  # exit on first error

RESULTS_DIR="results"
STEPS=200000
SEEDS=10

# ── Parse optional --quick flag ────────────────────────────────────────────
if [[ "$1" == "--quick" ]]; then
    STEPS=5000
    SEEDS=2
    echo "[run_all.sh] QUICK MODE: steps=$STEPS seeds=$SEEDS"
fi

echo "======================================================================"
echo "  C-DDQN-MEC  —  Full Reproduction Pipeline"
echo "  steps=$STEPS  seeds=$SEEDS  results=$RESULTS_DIR"
echo "======================================================================"

# ── Step 1: Train for all U values (load sweep — Figures 4, 5) ─────────────
for U in 20 40 60 80 100; do
    echo ""
    echo "── Training  U=$U ────────────────────────────────────────────────"
    python train.py \
        --num_users   "$U" \
        --total_steps "$STEPS" \
        --results_dir "$RESULTS_DIR"
done

# ── Step 2: Train for bursty traffic (Figure 11) ────────────────────────────
echo ""
echo "── Training  bursty traffic (Pareto ON/OFF, U=60) ────────────────────"
python train.py \
    --num_users    60 \
    --traffic_type pareto_onoff \
    --total_steps  "$STEPS" \
    --results_dir  "$RESULTS_DIR/bursty"

# ── Step 3: Train for scalability sweep (Figure 12, M ∈ {3,5,8,12}) ────────
for M in 3 8 12; do   # M=5 already trained in Step 1 at U=60
    echo ""
    echo "── Training  M=$M  U=60 ──────────────────────────────────────────"
    python train.py \
        --num_users    60 \
        --num_servers  "$M" \
        --total_steps  "$STEPS" \
        --results_dir  "$RESULTS_DIR"
done

# ── Step 4: Evaluate all experiments ────────────────────────────────────────
echo ""
echo "── Evaluating all experiments ─────────────────────────────────────────"
python evaluate.py \
    --experiment  all \
    --results_dir "$RESULTS_DIR" \
    --num_seeds   "$SEEDS"

# ── Step 5: Generate all figures ────────────────────────────────────────────
echo ""
echo "── Generating figures ─────────────────────────────────────────────────"
python scripts/plot_results.py \
    --results_dir "$RESULTS_DIR" \
    --out_dir     "$RESULTS_DIR/figures"

echo ""
echo "======================================================================"
echo "  DONE.  Figures saved to $RESULTS_DIR/figures/"
echo "======================================================================"
