"""Evaluate C13 SAC+HER models on paired DIAGNOSTIC seeds; never touch final test.

Examples (repo root):
  python "C Konektom RL/evaluate_c_sac_her.py" \
    --run-name c13_flywire_smoke_s61 --seed-start 901000 --episodes 3

  python "C Konektom RL/evaluate_c_sac_her.py" \
    --run-name c13_random_smoke_s61 --seed-start 901000 --episodes 3

  python "C Konektom RL/evaluate_c_sac_her.py" \
    --run-name c13_mlp_smoke_s61 --seed-start 901000 --episodes 3

SAC+HER uses goal_env=True, goal_reward=sparse, goal_speed=False.
Returns here are NOT directly comparable with the earlier C11 PPO shaped reward.
C13 scientific validation/test checkpoint selection will use a separate locked protocol.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import SAC
from Ortak.ortam_v3 import ParkingEnv
from experiment_metadata import environment_metadata, graph_sha256
from sac_her_policy import ConnectomeSACPolicy, GoalRelExtractor  # noqa: F401


RUN_ROOT = ROOT / "output" / "sac_her_runs"
EVAL_ROOT = ROOT / "output" / "c13_diagnostics"
SCENARIOS = {"S1": 0, "S2": 1, "S3": 4}
FIELDNAMES = (
    "actor", "run_name", "checkpoint", "train_seed", "scenario", "level", "episode_seed",
    "success", "collision", "timeout", "steps", "duration_seconds",
    "dist_err_m", "angle_err_deg", "final_speed_m_s", "n_maneuvers",
    "return", "reward_variant", "goal_reward", "reward_version",
    "env_version", "environment_sha256", "model_sha256",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for part in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", required=True)
    p.add_argument("--checkpoint", choices=("final", "50000", "100000"), default="final",
                   help="Evaluate saved 50k/100k checkpoint or final model (default)")
    p.add_argument("--scenario", choices=SCENARIOS, default="S1")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed-start", type=int, default=901000)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    if args.run_name in {".", ".."} or "/" in args.run_name or "\\" in args.run_name:
        p.error("--run-name must be one directory name")
    if not 1 <= args.episodes <= 50:
        p.error("Diagnostic episode count must be between 1 and 50")
    if not 901000 <= args.seed_start or args.seed_start + args.episodes > 1_000_000:
        p.error("Diagnostic seeds must stay inside 901000..999999")

    run = RUN_ROOT / args.run_name
    config_path = run / "config.json"
    model_path = (run / "model.zip" if args.checkpoint == "final"
                  else run / "checkpoints" / f"model_{args.checkpoint}_steps.zip")
    if not config_path.is_file() or not model_path.is_file():
        p.error(f"Model/config missing for {args.run_name!r}; train first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("method") != "C SAC+HER" or config.get("actor") not in ("graph", "mlp"):
        raise RuntimeError("Model does not belong to C13 SAC+HER")
    if int(config.get("actual_timesteps", 0)) < 1:
        raise RuntimeError("Model has no training timesteps")
    if args.checkpoint != "final" and int(args.checkpoint) > int(config["actual_timesteps"]):
        raise RuntimeError("Requested checkpoint is beyond completed training steps")
    if config.get("goal_env") is not True or config.get("goal_reward") != "sparse":
        raise RuntimeError("Unexpected goal environment/reward in training config")

    meta = environment_metadata()
    saved = config["environment_metadata"]
    if (
        saved.get("environment_sha256") != meta["environment_sha256"]
        or saved.get("reward_version") != meta["reward_version"]
        or saved.get("env_version") != meta["env_version"]
    ):
        raise RuntimeError("Environment/reward sources changed since training; refusing evaluation")
    for source, expected_hash in config.get("source_sha256", {}).items():
        source_path = ROOT.parent / source
        if not source_path.is_file() or graph_sha256(source_path) != expected_hash:
            raise RuntimeError(f"C13 training source changed since run: {source_path}")
    if config["actor"] == "graph":
        graph_path = Path(config["graph_path"])
        if not graph_path.is_file() or graph_sha256(graph_path) != config["graph_sha256"]:
            raise RuntimeError("C13 graph missing or changed since training")

    checkpoint_tag = "" if args.checkpoint == "final" else f"_ckpt{args.checkpoint}"
    tag = f"{args.run_name}{checkpoint_tag}_{args.scenario}_seed{args.seed_start}_n{args.episodes}"
    csv_path = EVAL_ROOT / f"{tag}_episodes.csv"
    json_path = EVAL_ROOT / f"{tag}_summary.json"
    if csv_path.exists() or json_path.exists():
        p.error(f"Output already exists: {csv_path} / {json_path} (will not overwrite)")

    level = SCENARIOS[args.scenario]
    env = ParkingEnv(
        level=level, reward_variant="shaped",
        goal_env=True, goal_reward="sparse", goal_speed=False,
        obs_steer=False,
    )
    rows = []
    try:
        model = SAC.load(str(model_path), env=env, device=args.device)
        if set(env.observation_space.spaces) != {
            "observation", "achieved_goal", "desired_goal"
        } or env.observation_space["observation"].shape != (19,):
            raise RuntimeError("Unexpected SAC+HER observation dictionary")
        for offset in range(args.episodes):
            seed = args.seed_start + offset
            obs, _ = env.reset(seed=seed)
            done = False
            total_reward = 0.0
            info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(action)
                total_reward += float(reward)
                done = bool(terminated or truncated)
            steps = int(info["steps"])
            rows.append({
                "actor": config["actor"],
                "run_name": args.run_name,
                "checkpoint": args.checkpoint,
                "train_seed": int(config["seed"]),
                "scenario": args.scenario,
                "level": level,
                "episode_seed": seed,
                "success": int(info["is_success"]),
                "collision": int(info["collision"]),
                "timeout": int(info["timeout"]),
                "steps": steps,
                "duration_seconds": steps * float(env.veh.p.dt),
                "dist_err_m": float(info["dist_err"]),
                "angle_err_deg": float(np.rad2deg(info["angle_err"])),
                "final_speed_m_s": float(info["speed"]),
                "n_maneuvers": int(info["n_maneuvers"]),
                "return": total_reward,
                "reward_variant": "goal_env sparse",
                "goal_reward": "sparse",
                "reward_version": meta["reward_version"],
                "env_version": meta["env_version"],
                "environment_sha256": meta["environment_sha256"],
                "model_sha256": sha256_file(model_path),
            })
    finally:
        env.close()

    summary = {
        "purpose": "C13 technical/behavior diagnostic only; NOT validation or final test",
        "run_name": args.run_name,
        "checkpoint": args.checkpoint,
        "checkpoint_steps": int(args.checkpoint) if args.checkpoint != "final" else int(config["actual_timesteps"]),
        "actor": config["actor"],
        "smoke_model": bool(config.get("smoke_test")),
        "train_seed": config["seed"],
        "train_timesteps": config["actual_timesteps"],
        "scenario": args.scenario,
        "episodes": len(rows),
        "seed_start": args.seed_start,
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "collision_rate": float(np.mean([r["collision"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_final_dist_m": float(np.mean([r["dist_err_m"] for r in rows])),
        "mean_final_angle_deg": float(np.mean([r["angle_err_deg"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "model_sha256": rows[0]["model_sha256"],
        "environment_sha256": meta["environment_sha256"],
        "reward_version": meta["reward_version"],
        "env_version": meta["env_version"],
        "note": "Sparse SAC reward differs from earlier C11 shaped PPO reward.",
    }
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    with json_path.open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Episode CSV: {csv_path}")
    print(f"Summary JSON: {json_path}")


if __name__ == "__main__":
    main()
