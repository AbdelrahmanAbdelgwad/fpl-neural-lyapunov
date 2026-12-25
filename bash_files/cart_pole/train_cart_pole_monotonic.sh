#!/usr/bin/env bash
# Baseline (no FPL) cart-pole training over bound levels 1..100.
# Cart-pole is a supplementary example: it is NOT one of the paper's experiments.
# Writes the bound-100 checkpoints that cart_pole_viz_compare.py --bound_level 100 loads.
#
# Prerequisites (see README.md):
#   - Python env with requirements.txt installed and a valid Gurobi license
#   - Activate the env yourself before running this script.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
cd "${REPO_ROOT}"

SECONDS=0

# Curriculum: each bound level warm-starts from the previous one.
for i in {1..100}; do
    python neural_network_lyapunov/examples/cart_pole/monotonic_train_cart_pole_demo.py \
        --bound_level=${i} \
        --bound_level_last=$((i-1)) \
        --search_R
done

duration=${SECONDS}
echo "Total execution time: $((duration / 3600))h $(((duration / 60) % 60))m $((duration % 60))s"
