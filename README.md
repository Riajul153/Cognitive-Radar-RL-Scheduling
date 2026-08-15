# Cognitive Radar: Multi-Target Beam Scheduling via Deep RL

This repository contains the codebase and simulation environment for learning intelligent beam scheduling policies for Phased Array Radars tracking multiple maneuvering targets.

The project models the radar resource management problem as a Partially Observable Markov Decision Process (POMDP) and solves it using Deep Reinforcement Learning (Soft Actor-Critic / PPO) combined with a permutation-equivariant **Set-Attention** neural architecture. 

## Key Features

- **Multi-Target Simulation Environment**: A high-fidelity, OpenAI Gym compatible environment simulating a phased-array radar interleaving a single beam across multiple dynamic targets (Singer maneuver models). Includes real-world radar constraints such as monopulse tracking, array factor attenuation ($P_d$), and mutual coupling.
- **Classical Baselines**: Fully implemented classical radar scheduling algorithms for rigorous benchmarking, including:
  - **UV-EKF** (Extended Kalman Filter in direction-cosine space) for robust track estimation.
  - Round-Robin, Max-Covariance, Longest-Since-Looked, and Whittle-MPI heuristic schedulers.
- **Set-Attention Architecture**: A specialized policy network that processes a variable-sized set of track features (Kalman covariance, time-since-revisit, estimated beam loss) using cross-target self-attention blocks. This ensures permutation equivariance—the scheduler scales gracefully to any number of targets without retraining.
- **Publication & Figures**: The `paper/` directory contains the complete LaTeX manuscript detailing the architecture, reward functions, and empirical validation. High-quality plotting scripts (`paper/figgen/`) recreate all 3D episode geometries, timelines, and quantitative results presented in the study.

## Repository Structure

- `src/environment/`: Radar physics, target dynamics, and the Gym scheduling environment.
- `src/agents/`: RL policies (Set-Attention, MLP-PPO) and Classical Schedulers.
- `src/antenna/`: Phased array beamforming and monopulse error discriminant logic.
- `scripts/`: Training loops, evaluation harnesses, and baseline benchmarks.
- `paper/`: The LaTeX manuscript (`main.tex`) and associated high-resolution vector figures.
- `logs_classical/` & `models/`: Pre-computed experimental data and trained model checkpoints.

## Getting Started

To train a new scheduler or evaluate the existing baselines, activate your Python environment and utilize the provided scripts:

```bash
# Evaluate the multi-target tracking baselines
python scripts/eval_scheduler.py

# Re-generate the paper plots
python paper/figgen/fig_scheduling.py
python paper/figgen/fig_episode3d.py
```

## Authors
**Riajul153** - Lead Developer & Researcher
