"""WebSocket experiment server for the DRL beamforming dashboard.

Loads RL checkpoints from disk, runs the simulation step-by-step inside the
event loop, and streams ``state_update`` frames to all connected dashboard
clients over WebSocket (port 8765). A lightweight HTTP server on port 8080
serves the dashboard HTML/CSS/JS assets so you only need a browser.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import http.server
import json
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import yaml

# ── Path setup so project imports work when invoked as a script ──────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import websockets

from stable_baselines3 import SAC, DQN, PPO
from src.environment.beam_tracking_env import BeamTrackingEnv
from src.environment.multi_target_env import (
    make_scheduling_env,
    sched_round_robin,
    sched_max_cov,
    sched_max_cov_null_aware,
    sched_smart,
    sched_oracle,
)
from src.agents.set_attention_policy import SetAttentionPolicy

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("ExperimentServer")


# ---------------------------------------------------------------------------
# Beam-pattern helper
# ---------------------------------------------------------------------------

def compute_beam_pattern(beamformer: Any, theta_steps: int = 20, phi_steps: int = 40) -> dict[str, list]:
    theta_grid = np.linspace(0.0, np.pi / 2.0, theta_steps)
    phi_grid = np.linspace(0.0, 2.0 * np.pi, phi_steps)
    theta_mesh, phi_mesh = np.meshgrid(theta_grid, phi_grid, indexing="ij")
    power_grid = beamformer.compute_beam_pattern(theta_mesh, phi_mesh)
    return {
        "theta": theta_grid.tolist(),
        "phi": phi_grid.tolist(),
        "power": power_grid.tolist(),
    }


def _unwrap_env(env: Any) -> Any:
    raw = env
    while hasattr(raw, "env"):
        raw = raw.env
    return raw


# ---------------------------------------------------------------------------
# Environment & Model Factory
# ---------------------------------------------------------------------------

class HeuristicModelWrapper:
    def __init__(self, fn):
        self.fn = fn
        self.state = {}

    def predict(self, obs, env, deterministic=True):
        action = self.fn(env, obs, self.state)
        return action, None

def load_experiment(project_root: str, experiment_id: str, config_path: str, checkpoint_path: str):
    """Factory to load either a single-target config or a multi-target scenario."""
    is_multi = config_path.startswith("multi_")
    env = None
    model = None
    algo_label = "Unknown"

    if is_multi:
        # Multi-target mode
        parts = config_path.split("_")
        n_targets = int(parts[-1]) if len(parts) > 1 and parts[-1].isdigit() else 8
        env = make_scheduling_env(n_targets=n_targets)

        if checkpoint_path == "round-robin":
            model = HeuristicModelWrapper(sched_round_robin)
            algo_label = "Round-Robin"
        elif checkpoint_path == "oracle":
            model = HeuristicModelWrapper(sched_oracle)
            algo_label = "Oracle Upper Bound"
        else:
            checkpoint_abs = os.path.join(project_root, checkpoint_path)
            model = PPO.load(checkpoint_abs, device="cpu", custom_objects={"SetAttentionPolicy": SetAttentionPolicy})
            algo_label = "Set-Attention"
            
            # Wrap predict to match signature
            class PPOWrapper:
                def __init__(self, ppo_model):
                    self.ppo = ppo_model
                def predict(self, obs, env, deterministic=True):
                    a, _ = self.ppo.predict(obs, deterministic=deterministic)
                    return int(a), None
            model = PPOWrapper(model)
    else:
        # Single-target mode
        config_abs = os.path.join(project_root, config_path)
        checkpoint_abs = os.path.join(project_root, checkpoint_path)
        with open(config_abs) as f:
            config = yaml.safe_load(f)
            
        ant = config["antenna"]
        env_cfg = config["environment"]
        env_kwargs = dict(
            n_rows=ant["n_rows"],
            n_cols=ant["n_cols"],
            frequency_hz=ant["frequency_hz"],
            element_spacing=ant["element_spacing"],
            target_config=config.get("target"),
            reward_config=env_cfg.get("reward"),
            success_config=env_cfg.get("success"),
            dt=env_cfg["dt"],
            episode_length=env_cfg["episode_length"],
            action_mode=env_cfg.get("action_mode", "parametric"),
            parametric_type=env_cfg.get("parametric_type", "incremental"),
            max_angular_step_deg=env_cfg.get("max_angular_step_deg", 2.0),
            elevation_max_deg=env_cfg.get("elevation_max_deg", 60.0),
            azimuth_max_deg=env_cfg.get("azimuth_max_deg", 60.0),
            rng_seed=42,
        )
        env = BeamTrackingEnv(**env_kwargs)
        frame_stack = config.get("training", {}).get("frame_stack", 0)
        if frame_stack and frame_stack > 1:
            from gymnasium.wrappers import FrameStackObservation
            env = FrameStackObservation(env, frame_stack)

        algo_raw = config.get("training", {}).get("algorithm", "SAC").upper()
        if algo_raw in ("MASKEDSAC", "MASKED_SAC", "SAC"):
            model = SAC.load(checkpoint_abs, device="cpu")
            algo_label = "Masked SAC" if "MASKED" in algo_raw else "SAC"
        elif algo_raw == "DQN":
            model = DQN.load(checkpoint_abs, device="cpu")
            algo_label = "DQN"
            
        # Wrap predict
        class SB3Wrapper:
            def __init__(self, sb3_model):
                self.sb3 = sb3_model
            def predict(self, obs, env, deterministic=True):
                return self.sb3.predict(obs, deterministic=deterministic)
        model = SB3Wrapper(model)

    return env, model, algo_label, is_multi

# ---------------------------------------------------------------------------
# State Packaging
# ---------------------------------------------------------------------------

def package_single_state(env: Any, step: int, ep: int, algo: str, rwd: float, b_pat: dict, traj: list) -> dict:
    raw = _unwrap_env(env)
    t_th, t_ph = raw.target.get_angular_position()
    pos = raw.target.get_position()
    b_th, b_ph = raw.beam_theta_cmd, raw.beam_phi_cmd
    weights = raw.beamformer.get_current_weights()
    phases = np.angle(weights).reshape(raw.n_rows, raw.n_cols).tolist()

    return {
        "type": "state_update",
        "mode": "single",
        "step": step, "episode": ep, "algorithm": algo,
        "metrics": {"gain": float(raw.last_gain), "error_deg": float(np.degrees(raw.last_error)), "reward": float(rwd)},
        "phases": phases,
        "beam_angles": [float(b_th), float(b_ph)],
        "target_angles": [float(t_th), float(t_ph)],
        "target": {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]), "trajectory": traj[-100:]},
        "beam_pattern": b_pat,
    }

def package_multi_state(env: Any, step: int, ep: int, algo: str, rwd: float, b_pat: dict, trajs: list, info: dict, illuminated_idx: int, override_positions: list = None) -> dict:
    raw = _unwrap_env(env)
    weights = raw.beamformer.get_current_weights()
    phases = np.angle(weights).reshape(raw.array.n_rows, raw.array.n_cols).tolist()
    
    # Beam direction (it's pointed at the EKF estimate of illuminated target)
    eu, ev = raw.ekf[illuminated_idx].uv
    rho = min(np.hypot(eu, ev), 0.999)
    b_th, b_ph = np.arcsin(rho), np.arctan2(ev, eu)

    targets_data = []
    for i, t in enumerate(raw.targets):
        pos = override_positions[i] if override_positions else t.get_position()
        
        # Calculate theta/phi from pos
        r = np.linalg.norm(pos)
        th = np.arccos(pos[2] / r) if r > 0 else 0
        ph = np.arctan2(pos[1], pos[0])
        
        t_err = np.degrees(raw._track_err(i))
        targets_data.append({
            "id": i,
            "x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2]),
            "theta": float(th), "phi": float(ph),
            "trajectory": trajs[i][-100:],
            "error_deg": float(t_err),
            "illuminated": (i == illuminated_idx),
            "lost": bool(raw.lost[i])
        })

    return {
        "type": "state_update",
        "mode": "multi",
        "step": step, "episode": ep, "algorithm": algo,
        "metrics": {"in_track_frac": float(info.get("in_track_frac", 0.0)), "mean_error_deg": float(info.get("mean_error_deg", 0.0)), "reward": float(rwd)},
        "phases": phases,
        "beam_angles": [float(b_th), float(b_ph)],
        "targets": targets_data,
        "beam_pattern": b_pat,
    }


# ---------------------------------------------------------------------------
# Experiment runner (async)
# ---------------------------------------------------------------------------

@dataclass
class ExperimentState:
    running: bool = False
    paused: bool = False
    reset_requested: bool = False
    env: Any = None
    model: Any = None
    algorithm_label: str = "SAC"
    is_multi: bool = False
    episode: int = 0
    step: int = 0
    stream_every_n: int = 2
    frame_delay: float = 0.03


experiment = ExperimentState()
connected_clients: set = set()


async def broadcast(message: dict) -> None:
    if not connected_clients: return
    payload = json.dumps(message)
    await asyncio.gather(*(client.send(payload) for client in connected_clients), return_exceptions=True)

async def broadcast_status(msg: str) -> None:
    await broadcast({"type": "status", "message": msg})

async def broadcast_error(msg: str) -> None:
    await broadcast({"type": "error", "message": msg})


async def run_simulation() -> None:
    global experiment
    env = experiment.env
    model = experiment.model
    is_multi = experiment.is_multi
    raw_env = _unwrap_env(env)
    
    while experiment.running:
        experiment.episode += 1
        experiment.step = 0
        obs, info = env.reset()
        
        beam_pattern = compute_beam_pattern(raw_env.beamformer)

        if is_multi:
            trajs = [[] for _ in range(raw_env.n)]
            for i, t in enumerate(raw_env.targets):
                p = t.get_position()
                trajs[i].append([float(p[0]), float(p[1]), float(p[2])])
        else:
            trajs = []
            p = raw_env.target.get_position()
            trajs.append([float(p[0]), float(p[1]), float(p[2])])

        await broadcast_status(f"Episode {experiment.episode} started.")

        done = False
        illuminated_idx = 0
        while not done and experiment.running:
            while experiment.paused and experiment.running:
                await asyncio.sleep(0.1)

            if not experiment.running: break
            if experiment.reset_requested:
                experiment.reset_requested = False
                break

            if is_multi:
                # Capture old positions
                old_pos = [t.get_position().copy() for t in raw_env.targets]

            action, _ = model.predict(obs, env=raw_env, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            experiment.step += 1

            if experiment.step % 50 == 0:
                beam_pattern = compute_beam_pattern(raw_env.beamformer)

            if is_multi:
                illuminated_idx = int(action)
                new_pos = [t.get_position().copy() for t in raw_env.targets]
                
                # Interpolate 6 frames for smooth visualization
                steps_interp = 6
                for frame in range(1, steps_interp + 1):
                    if not experiment.running: break
                    alpha = frame / steps_interp
                    
                    interp_positions = []
                    for i in range(raw_env.n):
                        p = old_pos[i] * (1 - alpha) + new_pos[i] * alpha
                        interp_positions.append(p)
                        if frame == steps_interp:
                            trajs[i].append([float(p[0]), float(p[1]), float(p[2])])
                            
                    state = package_multi_state(
                        env, experiment.step, experiment.episode, experiment.algorithm_label, 
                        float(reward), beam_pattern, trajs, info, illuminated_idx, override_positions=interp_positions
                    )
                    await broadcast(state)
                    await asyncio.sleep(0.015)
            else:
                p = raw_env.target.get_position()
                trajs[0].append([float(p[0]), float(p[1]), float(p[2])])

                if experiment.step % experiment.stream_every_n == 0:
                    state = package_single_state(env, experiment.step, experiment.episode, experiment.algorithm_label, float(reward), beam_pattern, trajs[0])
                    await broadcast(state)
                    await asyncio.sleep(experiment.frame_delay)

    experiment.running = False
    await broadcast_status("Simulation stopped.")


async def handle_client(websocket: Any) -> None:
    global experiment
    connected_clients.add(websocket)
    try:
        async for raw_message in websocket:
            msg = json.loads(raw_message)
            msg_type = msg.get("type", "")

            if msg_type == "start_experiment":
                cfg = msg.get("config", "")
                chk = msg.get("checkpoint", "")
                exp_id = msg.get("experiment_id", "experiment")
                
                experiment.running = False
                await asyncio.sleep(0.1)
                
                try:
                    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    env, model, label, is_multi = load_experiment(project_root, exp_id, cfg, chk)
                    
                    experiment.env = env
                    experiment.model = model
                    experiment.algorithm_label = label
                    experiment.is_multi = is_multi
                    experiment.episode = 0
                    experiment.paused = False
                    experiment.reset_requested = False
                    experiment.running = True
                    
                    await broadcast_status(f"Started '{exp_id}' ({label})")
                    asyncio.create_task(run_simulation())
                except Exception as exc:
                    logger.exception("Failed to start")
                    await websocket.send(json.dumps({"type": "error", "message": str(exc)}))
                    
            elif msg_type == "pause":
                experiment.paused = True
            elif msg_type == "resume":
                experiment.paused = False
            elif msg_type == "reset":
                experiment.reset_requested = True
    finally:
        connected_clients.discard(websocket)

def start_http_server(directory: str, port: int = 8080):
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=directory)
    httpd = http.server.ThreadingHTTPServer(("0.0.0.0", port), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd

async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--fps", type=float, default=30.0)
    args = p.parse_args()
    experiment.frame_delay = 1.0 / max(1.0, args.fps)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    start_http_server(os.path.join(root, "dashboard"), 8080)
    print("Dashboard at http://localhost:8080 | WS at 8765")
    async with websockets.serve(handle_client, "0.0.0.0", 8765):
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
