# C-DDQN-MEC: Constrained Double Deep Q-Network for Multi-Access Edge Computing

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-Computing%20Springer-green.svg)](#citation)

This repository contains the official implementation of the paper:

> A Constrained Deep Reinforcement Learning Framework for Joint Task Offloading and Resource Allocation in Multi-Access Edge Computing Systems
>
> Abdellah Amzil
>
> Computing (Springer), 2026

---

## 📖 Overview

This project implements C-DDQN (Constrained Double Deep Q-Network), a constrained reinforcement learning framework for joint task offloading and bandwidth allocation in AI-Defined Wireless Networking (AIDWN)-enabled multi-access edge computing (MEC) systems.

The framework formulates the joint offloading and resource allocation problem as a **Constrained Markov Decision Process (CMDP) and addresses it via:

- Lagrangian dual-variable updates for explicit capacity and delay constraint enforcement,
- A queue-aware end-to-end delay model capturing transmission, queueing, and execution components,
- Adaptive service-rate estimation and one-step-ahead delay prediction for proactive congestion control.

### Key Results

At U=100 users, C-DDQN achieves:
- 76% reduction in capacity violation rates vs. unconstrained DDQN
- **70% reduction** in delay violation rates vs. unconstrained DDQN
- Jain fairness index of J=0.950
- 58% violation reduction under bursty Pareto ON/OFF traffic (Hurst parameter H ≈ 0.8)

---



### Prerequisites

- Python 3.10 or higher
- PyTorch 2.0 or higher
- CUDA-capable GPU (optional but recommended)

### Installation

```bash
# Clone the repository
git clone https://github.com/amzil-abdellah/C-DDQN-MEC.git
cd C-DDQN-MEC

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Running Experiments

#### Reproduce all results from the paper

```bash
bash run_all.sh
```

#### Train a single C-DDQN agent

```bash
python train.py --config config/default.yaml --algorithm c_ddqn --seed 42
```

#### Run baselines

```bash
python train.py --config config/default.yaml --algorithm ppo_mec --seed 42
python train.py --config config/default.yaml --algorithm greedy_rate --seed 42
python train.py --config config/default.yaml --algorithm greedy_loadbalance --seed 42
```

#### Generate figures

```bash
python scripts/plot_results.py --results-dir results/
```

---

## 📂 Repository Structure

```
C-DDQN-MEC/
├── agent/                      # C-DDQN agent and neural network components
│   ├── c_ddqn_agent.py         # Main C-DDQN implementation with Lagrangian dual updates
│   ├── networks.py             # Q-network architecture
│   └── replay_buffer.py        # Experience replay buffer
│
├── baselines/                  # Comparison baselines
│   ├── greedy_rate.py          # Greedy-Rate heuristic
│   ├── greedy_loadbalance.py   # Greedy-LoadBalance heuristic
│   └── ppo_mec.py              # PPO-MEC policy-gradient baseline
│
├── env/                        # MEC environment simulation
│   ├── mec_environment.py      # Multi-MEC environment with mobility and queueing
│   └── channel_model.py        # Wireless channel model (path loss + Rayleigh fading)
│
├── config/
│   └── default.yaml            # Default hyperparameters and simulation settings
│
├── scripts/
│   └── plot_results.py         # Figure generation scripts
│
├── results/                    # Output directory for experiments
│   └── figures/                # Generated figures
│
├── train.py                    # Main training entry point
├── evaluate.py                 # Evaluation entry point
├── run_all.sh                  # Reproduction script for all paper results
├── requirements.txt            # Python dependencies
├── LICENSE                     # MIT License
└── README.md                   # This file
```

---

## ⚙️ Configuration

All simulation and training hyperparameters are externalized in `config/default.yaml`. Key parameters include:

| Parameter | Default | Description |
|---|---|---|
| `num_users` | 60 | Number of mobile users |
| `num_servers` | 5 | Number of MEC servers |
| `area_size` | 500 | Simulation area side length [m] |
| `delay_bound` | 0.04 | Maximum tolerable end-to-end delay [s] |
| `slot_duration` | 0.01 | Time slot duration [s] |
| `discount_factor` | 0.99 | RL discount factor γ |
| `learning_rate` | 1e-4 | Adam learning rate |
| `dual_step_size` | 1e-3 | Lagrangian dual step size η |
| `replay_buffer_size` | 100000 | Replay buffer capacity |
| `candidate_set_size` | 3 | Top-K candidate servers per user |

To modify a parameter, edit `config/default.yaml` directly or override via command line:

```bash
python train.py --config config/default.yaml --num-users 100
```

---

## 📊 Reproducing Paper Figures

To reproduce specific figures from the paper:

| Figure | Command |
|---|---|
| Fig. 3 (Convergence) | `python scripts/plot_results.py --figure convergence` |
| Fig. 4 (Violation rates) | `python scripts/plot_results.py --figure violations` |
| Fig. 5 (Throughput–fairness) | `python scripts/plot_results.py --figure fairness` |
| Fig. 9 (Ablation) | `python scripts/plot_results.py --figure ablation` |
| Fig. 11 (Bursty traffic) | `python scripts/plot_results.py --figure robustness` |

All reported metrics are averaged over `Nseeds = 10` independent runs with different random seeds. Run times depend on hardware; expect approximately 30–60 minutes per algorithm × user-load configuration on a modern GPU.

---



## 📜 Citation

If you use this code or framework in your research, please cite our paper:

```bibtex
@article{amzil2026cddqn,
  title={A Constrained Deep Reinforcement Learning Framework for Joint Task 
         Offloading and Resource Allocation in Multi-Access Edge Computing Systems},
  author={Amzil, Abdellah and Hanini, Mohamed and El Kafhali, Said},
  journal={Computing},
  publisher={Springer},
  year={2026},
  doi={TBD}
}
```

---

## 🤝 Contributing

This repository corresponds to the version of the code used to produce the results in the published paper. For follow-up work and extensions, please contact the corresponding author.

For bug reports related to reproducibility, please open an issue with:
- Your operating system and Python version
- The exact command that produced the issue
- The full error traceback

---



