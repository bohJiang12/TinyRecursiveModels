#!/bin/bash
# Run all SAT cycles sweep experiments
#
# Usage:
#   CHECKPOINT_BASE=/path/to/checkpoints ./run_all.sh
#   CHECKPOINT_BASE=/path/to/checkpoints ./run_all.sh --dry-run

set -e

# Check CHECKPOINT_BASE is set
if [ -z "$CHECKPOINT_BASE" ]; then
    echo "Error: CHECKPOINT_BASE environment variable must be set"
    echo "Usage: CHECKPOINT_BASE=/path/to/checkpoints ./run_all.sh"
    exit 1
fi

# Parse arguments
DRY_RUN=false
if [ "$1" == "--dry-run" ]; then
    DRY_RUN=true
fi

# Experiment configs (in config/)
EXPERIMENTS=(
    "sat_h2_l4"
    "sat_h2_l6"
    "sat_h2_l8"
    "sat_h3_l4"
    "sat_h3_l6"
    "sat_h3_l8"
    "sat_h4_l4"
    "sat_h4_l6"
    "sat_h4_l8"
)

echo "=========================================="
echo "SAT Cycles Sweep Experiments"
echo "=========================================="
echo "CHECKPOINT_BASE: $CHECKPOINT_BASE"
echo "Experiments: ${#EXPERIMENTS[@]}"
echo "Dry run: $DRY_RUN"
echo "=========================================="

# Run each experiment
for exp in "${EXPERIMENTS[@]}"; do
    echo ""
    echo ">>> Running experiment: $exp"

    CMD="uv run pretrain.py --config-name $exp"

    if [ "$DRY_RUN" == "true" ]; then
        echo "[DRY RUN] $CMD"
    else
        echo "Executing: $CMD"
        $CMD
    fi
done

echo ""
echo "=========================================="
echo "All experiments completed!"
echo "=========================================="

# Run analysis
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo ""
echo ">>> Running analysis..."

if [ "$DRY_RUN" == "true" ]; then
    echo "[DRY RUN] python $SCRIPT_DIR/analyze_results.py --checkpoint-base $CHECKPOINT_BASE"
else
    uv run "$SCRIPT_DIR/analyze_results.py" --checkpoint-base "$CHECKPOINT_BASE" --output-dir "$SCRIPT_DIR/results"
fi

echo "Done!"
