# RL Drone Dispatch for Disaster Response

[![Python](https://img.shields.io/badge/Python-100%25-blue.svg)](https://github.com/Alizawwaris974/RL-Drone-Dispatch-for-Disaster-Response)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reinforcement-learning research project for coordinating battery-constrained drones in a simulated post-disaster environment. The project implements a cooperative 2D grid-world, dynamic fire and flood hazards, victim and hazard sensing, reporting to a command center, baseline policies, MAPPO training, evaluation, plots, failure analysis, and replay animation.

<p align="center">
  <img src="out/mappo_run.gif" alt="Animated replay of a trained MAPPO drone team" width="760">
</p>

<p align="center"><em>Animated replay generated from the trained MAPPO policy.</em></p>

## Overview

A team of drones explores a disaster area, searches for victims and hazards, reports detections to a command center, avoids collisions, and manages limited battery. The system is designed to study cooperative dispatch under uncertainty and partial observability.

The environment follows a PettingZoo `ParallelEnv` API and supports fixed-size observations across different grid sizes and team sizes, allowing one trained policy to be tested on scenarios larger than those used during training.

## Key Features

- Cooperative multi-agent PettingZoo environment
- 16x16, 24x24, and 32x32 environment presets
- Dynamic fire and flood propagation
- Victim detection, false positives, reporting delays, and information age
- Battery, charging stations, depletion, and safe-return behavior
- Egocentric observations and action masking
- Centralized MAPPO critic with a shared multi-agent actor
- Random, greedy, coverage-sweep, nearest-unexplored, and heuristic baselines
- Seeded train, validation, test, and out-of-distribution evaluation sets
- Metrics, plots, replay GIF generation, failure analysis, and reward ablations
- A pretrained MAPPO checkpoint in `release/final.pt`

## Demonstrations

### MAPPO Policy Replay

![MAPPO drone replay](out/mappo_run.gif)

The replay is recorded from the environment trajectory and shows drone positions, batteries, hazards, and victim-report status over time.

### Evaluation Results

![MAPPO comparison](out/mappo_comparison.png)

![Coverage over time](out/coverage_over_time.png)

The repository also includes a general return plot at [`returnplot.png`](returnplot.png).

## Environment

The main environment is [`DroneEnv`](drone_rl/env/drone_env.py), a cooperative grid-world that implements the detailed [environment specification](env_spec.md).

### World

- 2D grid containing open terrain, blocked roads, and rubble
- Charging stations
- Static victims
- Spreadable fire and flood hazards
- Elevation-dependent flood behavior and fire fuel/wind dynamics
- One step per environment cycle
- Drones fly over all terrain types

### Actions

Every drone has a discrete action space with seven choices:

| Action | ID | Description |
|---|---:|---|
| North | 0 | Move one cell north |
| South | 1 | Move one cell south |
| East | 2 | Move one cell east |
| West | 3 | Move one cell west |
| Scan | 4 | Perform a high-quality local sensor sweep |
| Report | 5 | Send pending detections to the command center |
| Recharge | 6 | Recharge while standing on a charging station |

Invalid actions are converted to a no-op and recorded in the episode event list.

### Observations

Each agent receives:

- `local`: an egocentric 12-channel crop, 7x7 by default
- `vec`: eight normalized position, battery, station, and pending-report features
- `action_mask`: a boolean mask for the seven actions

The centralized MAPPO critic also receives a fixed-size global state containing per-drone information and pooled mission maps.

## Project Structure

```text
RL-Drone-Dispatch-for-Disaster-Response/
├── drone_rl/
│   ├── env/                 # PettingZoo environment, state, map and config
│   ├── hazards/             # Fire/flood dynamics and victim/hazard sensing
│   ├── obs_reward/          # Observation builder, action masks and rewards
│   ├── training/            # MAPPO networks, rollout worker and training loop
│   ├── baselines/           # Random and hand-crafted policy baselines
│   └── eval/                # Metrics, comparisons, plots and replay generation
├── configs/                 # Small, medium, large and training YAML presets
├── experiments/             # Training orchestration, OOD evaluation and aggregation
├── tests/                   # Environment, hazard, API and experiment tests
├── notebooks/               # Google Colab training notebook
├── reports/                 # Project-part reports
├── results/                 # Ablation, failure, OOD and smoke-test outputs
├── release/final.pt         # Pretrained MAPPO checkpoint
├── out/                     # Generated comparison and replay artifacts
├── env_spec.md              # Complete environment and module specification
├── evaluate_trained.py      # Simple trained-policy evaluation and animation script
└── requirements.txt         # Python dependencies
```

## Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/Alizawwaris974/RL-Drone-Dispatch-for-Disaster-Response.git
cd RL-Drone-Dispatch-for-Disaster-Response

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

For a CPU-only PyTorch installation, the project requirements document the following form:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Quick Start

### Run the Environment Tests

```bash
pytest -q
```

The test suite covers:

- PettingZoo parallel API compatibility
- Deterministic map generation and rollouts
- Observation and state shapes
- Battery depletion and recharge
- Victim reporting and delay tracking
- Hazard modes and fire/flood overlap invariants
- Random rollout stability across seeds

### Evaluate Baselines

Evaluate the built-in baseline policies on validation seeds:

```bash
python -m drone_rl.eval --split val --seeds 30
```

Select a configuration and generate plots:

```bash
python -m drone_rl.eval \
  --config configs/small.yaml \
  --split test \
  --seeds 30 \
  --baselines random greedy coverage nearest heuristic \
  --plots out/
```

Generate a heuristic replay GIF:

```bash
python -m drone_rl.eval --config configs/small.yaml --replay out/heuristic.gif
```

### Train MAPPO

Train with the built-in small environment:

```bash
python -m drone_rl.training.train
```

Train with the provided training preset:

```bash
python -m drone_rl.training.train --config configs/train_small.yaml
```

Override important settings from the command line:

```bash
python -m drone_rl.training.train \
  --env-config configs/small.yaml \
  --total-env-steps 100000 \
  --rollout-steps 256 \
  --device cpu \
  --log-dir runs/small_smoke \
  --seed 0
```

Training creates:

- `<log-dir>/metrics.csv` — environment, episode, loss, and evaluation metrics
- `<log-dir>/ckpt_<update>.pt` — periodic checkpoints
- `<log-dir>/final.pt` — final model

The notebook [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb) provides a Google Colab workflow for training.

### Evaluate the Included Checkpoint

The included checkpoint is located at `release/final.pt`. Copy or refer to it while evaluating:

```bash
cp release/final.pt final.pt
python evaluate_trained.py
```

This script:

- compares trained MAPPO, heuristic, and random policies
- writes `out/mappo_comparison.png`
- writes `out/coverage_over_time.png`
- records `out/mappo_run.gif`
- runs out-of-distribution robustness checks

## Training and Evaluation Presets

| Preset | Purpose |
|---|---|
| `configs/small.yaml` | 16x16 grid, 3 drones, 8 victims |
| `configs/medium.yaml` | 24x24 grid, 5 drones, 14 victims |
| `configs/large.yaml` | 32x32 grid, 8 drones, 24 victims |
| `configs/train_small.yaml` | MAPPO hyperparameters for the small preset |

The environment uses a fixed seed split:

- Training: seeds 0–999
- Validation: seeds 1000–1099
- Test: seeds 2000–2099
- OOD: test seeds combined with larger grids, more or fewer drones, changed battery values, or higher severity

## MAPPO Implementation

The MAPPO learner uses centralized training and decentralized execution:

- One shared actor consumes each drone's local and vector observations
- A centralized critic consumes a fixed global state
- Per-step team reward is used for the team advantage
- PPO clipping, generalized advantage estimation, value loss, entropy regularization, and gradient clipping are implemented
- Action masks are applied during action sampling and policy optimization
- Return normalization is supported
- CPU and CUDA execution are detected automatically

Core files:

- [`drone_rl/training/mappo.py`](drone_rl/training/mappo.py)
- [`drone_rl/training/networks.py`](drone_rl/training/networks.py)
- [`drone_rl/training/rollout.py`](drone_rl/training/rollout.py)
- [`drone_rl/training/train.py`](drone_rl/training/train.py)

## Baseline Policies

| Policy | Strategy |
|---|---|
| Random | Uniform selection from valid actions |
| Greedy | Report detections, chase visible victims, then explore |
| Coverage | Boustrophedon/lawnmower sweep in assigned grid bands |
| Nearest | Move toward the nearest unexplored or stale local cell |
| Heuristic | Battery-aware search, reporting, victim pursuit, and station return |

Baselines are implemented in [`drone_rl/baselines/policies.py`](drone_rl/baselines/policies.py).

## Metrics

The evaluation package reports team-level and episode-level values such as:

- Victim report rate
- Coverage fraction
- Mean victim detection and reporting delay
- Duplicate coverage ratio
- Hazard report rates
- Collision count
- Episode return
- Battery expenditure
- Episode length
- Fire/flood coverage and stale-information measures

## Running the Full Experiment Pipeline

The repository includes a resumable shell pipeline for broad experiments:

```bash
bash experiments/run_all.sh
```

It can run failure analysis, OOD evaluation, multiple-seed MAPPO training, reward ablations, robustness comparisons, aggregation, and result generation. It can take several hours on CPU, especially for 1-million-step runs.

Before running the pipeline, set `CKPT` if the checkpoint is not at `final.pt`:

```bash
CKPT=release/final.pt bash experiments/run_all.sh
```

## License

This project is licensed under the [MIT License](LICENSE).

## Citation

If you use this project in research or course work, cite the repository:

```bibtex
@misc{rl_drone_dispatch_disaster_response,
  title        = {RL Drone Dispatch for Disaster Response},
  author       = {Aliza},
  year         = {2026},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/Alizawwaris974/RL-Drone-Dispatch-for-Disaster-Response}}
}
```
