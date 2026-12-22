"""Evaluate a C PPO model, preserving summary JSON and optionally saving episode CSV.

Example:
  python evaluate_c_ppo.py --model output/ppo_runs/example/model.zip \
      --level 0 --episodes 5 --seed-start 300000 \
      --episodes-csv output/evaluation/example_episodes.csv \
      --scenario S1 --method flywire --train-seed 51
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO
from Ortak.ortam_v3 import ParkingEnv
from experiment_metadata import environment_metadata
from ppo_policy import FlyActorCriticPolicy  # noqa: F401 -- checkpoint loading


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seed-start", type=int, default=100000)
    p.add_argument("--episodes-csv", type=Path, default=None)
    p.add_argument("--scenario", default=None, help="S1, S2, S3 or S5 variant")
    p.add_argument("--method", default="c_ppo")
    p.add_argument("--train-seed", type=int, default=None)
    p.add_argument("--graph-seed", type=int, default=None)
    p.add_argument("--obs-noise-std", type=float, default=0.0)
    p.add_argument("--pos-noise-std", type=float, default=0.0)
    args = p.parse_args()

    if args.episodes < 1:
        p.error("--episodes must be >= 1")
    if args.seed_start < 0:
        p.error("--seed-start must be >= 0")
    if args.obs_noise_std < 0 or args.pos_noise_std < 0:
        p.error("Noise standard deviations must be nonnegative")
    if not args.model.is_file():
        p.error(f"Model checkpoint not found: {args.model}")

    meta = environment_metadata()
    model = PPO.load(str(args.model), device="cpu")
    env = ParkingEnv(
        level=args.level, reward_variant="shaped",
        obs_noise_std=args.obs_noise_std, pos_noise_std=args.pos_noise_std,
    )
    episodes = []
    try:
        if env.observation_space.shape != (22,) or env.action_space.shape != (2,):
            raise ValueError("Expected Box observation (22,) and action (2,)")
        for episode in range(args.episodes):
            seed = args.seed_start + episode
            obs, _ = env.reset(seed=seed)
            done = False
            reward_sum = 0.0
            last_info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, last_info = env.step(action)
                reward_sum += float(reward)
                done = terminated or truncated
            episodes.append({
                "method": args.method,
                "graph_seed": args.graph_seed,
                "train_seed": args.train_seed,
                "scenario": args.scenario or f"L{args.level}",
                "level": args.level,
                "episode_seed": seed,
                "success": int(bool(last_info.get("is_success", False))),
                "collision": int(bool(last_info.get("collision", False))),
                "timeout": int(bool(last_info.get("timeout", False))),
                "steps": int(last_info.get("steps", 0)),
                "dist_err_m": float(last_info.get("dist_err", float("nan"))),
                "angle_err_deg": float(np.rad2deg(last_info.get("angle_err", float("nan")))),
                "n_maneuvers": int(last_info.get("n_maneuvers", 0)),
                "return": reward_sum,
                "obs_noise_std": args.obs_noise_std,
                "pos_noise_std": args.pos_noise_std,
                "reward_version": meta["reward_version"],
                "env_version": meta["env_version"],
                "environment_sha256": meta["environment_sha256"],
                "git_commit": meta["git_commit"],
            })
    finally:
        env.close()

    if args.episodes_csv is not None:
        args.episodes_csv.parent.mkdir(parents=True, exist_ok=True)
        if args.episodes_csv.exists():
            p.error(f"Episode output already exists: {args.episodes_csv}")
        with args.episodes_csv.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(episodes[0]))
            writer.writeheader()
            writer.writerows(episodes)

    summary = {
        "level": args.level,
        "episodes": args.episodes,
        "success_rate": float(np.mean([r["success"] for r in episodes])),
        "collision_rate": float(np.mean([r["collision"] for r in episodes])),
        "timeout_rate": float(np.mean([r["timeout"] for r in episodes])),
        "mean_final_dist_m": float(np.mean([r["dist_err_m"] for r in episodes])),
        "mean_final_angle_deg": float(np.mean([r["angle_err_deg"] for r in episodes])),
        "mean_return": float(np.mean([r["return"] for r in episodes])),
        "mean_steps": float(np.mean([r["steps"] for r in episodes])),
        "reward_version": meta["reward_version"],
        "env_version": meta["env_version"],
        "environment_sha256": meta["environment_sha256"],
        "git_commit": meta["git_commit"],
    }
    print(json.dumps(summary, indent=2))
    if args.episodes_csv is not None:
        print(f"Episode CSV saved: {args.episodes_csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
