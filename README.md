# Accelerating Lyapunov-Stable Neural Control using Fulfillment Priority Logic

This repository contains the code accompanying the ACC 2026 paper:

> **Accelerating Lyapunov-Stable Neural Control using Fulfillment Priority Logic**
> Abdelrahman Abdelgawad, Bassel El Mabsout, Zili Wang, Renato Mancuso, Sean B. Andersson, Roberto Tron
> *American Control Conference (ACC), 2026*

The method combines monotonic neural Lyapunov functions
([Wang, Andersson, Tron, ACC 2024](https://doi.org/10.23919/ACC60939.2024.10644877))
with Fulfillment Priority Logic
([Mabsout, Abdelgawad, Mancuso, IROS 2025](https://doi.org/10.1109/IROS60139.2025.11247623))
to dramatically reduce training time while preserving formal Lyapunov stability
guarantees obtained via MILP verification.

The pipeline has two stages:

1. **Stage I — FPL pre-training.** A sampling-based FPL objective jointly
   initializes the controller and Lyapunov networks using gradient descent on
   short rollouts. No MILP calls in this stage.
2. **Stage II — MILP certify-repair.** Exactly the procedure of the monotonic
   Lyapunov baseline: iteratively solve a MILP for the worst-case
   Lyapunov-decrease violation and take a gradient step on the active-set
   surrogate until the system is certified.

Prepending Stage I reduces wall-clock training time by ~95% on the pendulum
and ~94% on the path-following unicycle benchmarks (see paper, Table II).

> **Note.** This repository was forked from an earlier codebase. Irrelevant
> examples have been removed; what remains is what's needed to reproduce the
> ACC 2026 paper.

## Repository layout

```
.
├── bash_files/                          # Paper reproduction wrappers
│   ├── pendulum/
│   │   ├── train_pendulum_monotonic.sh         # Baseline (no FPL)
│   │   └── train_pendulum_monotonic_fpl.sh     # FPL-accelerated
│   ├── path_following/
│   │   ├── train_path_following_unicycle_monotonic_40.sh   # Baseline
│   │   └── train_path_following_unicycle_monotonic_fpl.sh  # FPL-accelerated
│   └── cart_pole/                       # Supplementary, not in the paper
│       ├── train_cart_pole_monotonic.sh
│       └── train_cart_pole_monotonic_fpl.sh
├── neural_network_lyapunov/             # Library + example systems
│   ├── monotonic_lyapunov/              # Monotonic NN Lyapunov core
│   ├── monotonic_lyapunov_init/         # Pre-training/init utilities
│   └── examples/
│       ├── pendulum/
│       ├── path_following_unicycle/
│       └── cart_pole/                   # Supplementary, not in the paper
├── paper_viz.py                         # Generates Figs. 1–3 of the paper
├── acc_viz.py                           # Support module for paper_viz.py
└── requirements.txt
```

### A note on the two `monotonic_utils*.py`

`neural_network_lyapunov/monotonic_lyapunov/` contains two parallel
implementations of the monotonic-layer helpers:

- `monotonic_utils.py` — axis-aligned + random partition of direction vectors;
  used only by the inner `custom_mip_utils.py` / `custom_relu_to_optimization*`
  chain.
- `monotonic_utils_0615.py` — unit-circle partition
  (`theta = linspace(0, 2π)`); used by the paper's training entrypoints,
  `path_following_viz_compare.py`, `pendulum_viz_compare.py`, and the
  `monotonic_lyapunov_init/` training-time utilities.

The paper's reproducibility depends on `monotonic_utils_0615.py`. Both are
preserved so the parallel import chains keep working; do not merge them.

## Setup

### 1. Python environment

The original experiments used Python 3.8. The code also runs on current
versions (tested with Python 3.12 / PyTorch 2.4 / NumPy 1.26 and
Python 3.13 / PyTorch 2.16 / NumPy 2.5). For example:

```bash
conda create -n fpl-lyap python=3.12 -y
conda activate fpl-lyap
pip install -r requirements.txt
```

### 2. Gurobi license

Every training script ends with Stage II, which solves MILPs with Gurobi, so
training needs a valid Gurobi license. Academic licenses are free: see
https://www.gurobi.com/ and activate yours with `grbgetkey ...`.

`gurobipy` from pip also bundles a size-limited trial license with an expiry
date. The one in `gurobipy` 14.0 is large enough for the pendulum and unicycle
problems here. The one in `gurobipy` 11.0, the newest release for Python 3.8,
has expired, so on Python 3.8 you need your own license. Check with:

```bash
python -c "import gurobipy; gurobipy.Model()"   # prints the license in use, or an error
```

### 3. PYTHONPATH

The training `bash_files/*` scripts add the repo root to `PYTHONPATH`
automatically. If you invoke any Python file directly, do the same from the
repo root once per shell:

```bash
export PYTHONPATH="$(pwd):${PYTHONPATH}"
```

## Reproducing paper results

All commands below assume you have activated your Python environment and are
at the repository root.

### 1. Training (Table II)

Pendulum:

```bash
# Baseline (no FPL) — Stage II only
bash bash_files/pendulum/train_pendulum_monotonic.sh

# With FPL — Stage I + Stage II
bash bash_files/pendulum/train_pendulum_monotonic_fpl.sh
```

Path-following unicycle:

```bash
# Baseline (no FPL)
bash bash_files/path_following/train_path_following_unicycle_monotonic_40.sh

# With FPL
bash bash_files/path_following/train_path_following_unicycle_monotonic_fpl.sh
```

Trained weights are written under
`neural_network_lyapunov/examples/<system>/data/`. Wall-clock time is printed
at the end of each run (measured via the `SECONDS` builtin).

**Run both the baseline and the FPL script for a system before plotting it.**
Trained checkpoints are not included in the repository, and the commands below
load them from the directories above.

Stage II stops after 5000 iterations even if the system is not certified yet. It
then prints `WARNING: not certified` and still saves the weights, and the
pendulum baseline goes on to the next bound level. Check the log for that line
before relying on the guarantees of a trained controller.

Notes on repeatability:

- Training always uses random seed 0: `utils.setup_relu` and the monotonic layer
  call `torch.manual_seed(0)`. Repeating a run on the same machine with the same
  library versions gives the same weights.
- Weights can change with library versions, and so can the exact values in the
  figures.

### 2. Paper figures (Figs. 1–3)

`paper_viz.py` evaluates learned controllers in closed loop and generates the
settling-time, control-effort, and phase-diagram plots used in the paper
(`*_roa_continuous`, `*_effort_map` and `*_phase_diagrams` in `--save_dir`).
It also saves Lyapunov surface plots, and a GIF of them with `--gif`.
`--gpu` falls back to the CPU when CUDA is unavailable.

```bash
# Pendulum (Fig. 1a, 2a, 3a)
python paper_viz.py --env pendulum --bound_level 10 --precision float64 \
    --T 100 --dt 0.01 --eps 1e-3 --stride 1 \
    --ic_phase 10 --sample_mode_phase random --ic_seed 12345 \
    --roa_samples 5000 --ic_effort 5000 --sample_mode_effort random \
    --save_dir paper_figs/pendulum/ --gif

# Unicycle (Fig. 1b, 2b, 3b)
python paper_viz.py --env unicycle --bound_level 40 --gpu --precision float64 \
    --T 50 --dt 0.01 --eps 1e-3 --stride 1 \
    --ic_phase 10 --sample_mode_phase random --ic_seed 12345 \
    --roa_samples 5000 --ic_effort 5000 --sample_mode_effort random \
    --save_dir paper_figs/unicycle/ --gif
```

### 3. Per-system comparison plots

Side-by-side comparisons between a controller trained without FPL and one
trained with FPL. Each script saves a PNG to the current directory and then
opens a window; set `MPLBACKEND=Agg` on a machine without a display.

```bash
python neural_network_lyapunov/examples/pendulum/pendulum_viz_compare.py \
    --bound_level 10 --save_figs

python neural_network_lyapunov/examples/path_following_unicycle/path_following_viz_compare.py \
    --bound_level 40 --save_figs
```

### 4. Interactive teleop / closed-loop rollout

Roll out a learned controller from a user-specified initial condition:

```bash
# Pendulum (FPL controller, bound 10)
python neural_network_lyapunov/examples/pendulum/teleop_pendulum.py \
    --model neural_network_lyapunov/examples/pendulum/data/pendulum_second_order_forward_relu2.pt \
    --controller NN \
    --controller-model neural_network_lyapunov/examples/pendulum/data/monotonic_bound10_fpl/monotonic_bound10_fpl_controller.pt \
    --init 3 3 --clamp-bounds --compare --umax 20 --dt 0.01

# Unicycle (FPL controller, bound 40)
python neural_network_lyapunov/examples/path_following_unicycle/teleop_path_following.py \
    --model neural_network_lyapunov/examples/path_following_unicycle/data/preprocess/path_following_unicycle_forward_model.pt \
    --clamp-bounds --controller NN \
    --controller-path neural_network_lyapunov/examples/path_following_unicycle/data/monotonic/monotonic_bound40_fpl/monotonic_bound40_fpl_controller.pt \
    --init 0.8 -0.8
```

## Supplementary: cart-pole

Cart-pole is not one of the paper's experiments. The teleop demo needs no
training:

```bash
python neural_network_lyapunov/examples/cart_pole/teleop_cartpole.py \
    --controller zero \
    --model neural_network_lyapunov/examples/cart_pole/data/preprocess/cart_pole_forward_model_3d.pt \
    --clamp-bounds --model-output accel --model-input theta \
    --x-init 0.0 3.0 0.0 0.0 --dt 0.01 --umax 30 --compare
```

The comparison plot needs both bound-100 checkpoints. Each script below trains
bound levels 1 to 100 in sequence:

```bash
bash bash_files/cart_pole/train_cart_pole_monotonic.sh
bash bash_files/cart_pole/train_cart_pole_monotonic_fpl.sh

python neural_network_lyapunov/examples/cart_pole/cart_pole_viz_compare.py \
    --bound_level 100 --save_figs
```

## Hardware used in the paper

All paper experiments ran on CPU only: AMD Ryzen Threadripper 3960x (24C/48T),
62.7 GiB RAM, Ubuntu 20.04.6 LTS. No GPU was required.

## Citation

```bibtex
@inproceedings{abdelgawad2026fpl,
  author    = {Abdelgawad, Abdelrahman and El Mabsout, Bassel and Wang, Zili
               and Mancuso, Renato and Andersson, Sean B. and Tron, Roberto},
  title     = {Accelerating {Lyapunov}-Stable Neural Control using
               {Fulfillment Priority Logic}},
  booktitle = {American Control Conference (ACC)},
  year      = {2026}
}
```

## Acknowledgments

This work was supported in part by NSF FRR-2212051. The authors thank the BU
Robotics Lab for providing computational resources and support.

This codebase is built on top of the monotonic neural Lyapunov baseline of
[Wang et al., ACC 2024](https://doi.org/10.23919/ACC60939.2024.10644877).
