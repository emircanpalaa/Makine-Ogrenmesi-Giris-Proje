"""C11 behavioral diagnostics for frozen PPO checkpoints (no training changes).

The diagnostic episodes deliberately use a separate seed range (900200+),
NOT C11 validation (300000+), B validation (200000+) or final test (400000+).

From repository root:
  python "C Konektom RL/c11_diagnose_behavior.py" --steps 300000 --episodes 10

Compares paired diagnostic episodes across FlyWire and random g101.
Saves per-episode metrics, per-step traces and a summary JSON. Does not
change PPO, environment sources, checkpoint selection, or C11 manifest.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO
from Ortak.ortam_v3 import ParkingEnv
from Ortak.ortam_v3.parking_env import ANG_TOL, POS_TOL, SPEED_TOL
from c11_experiment_runner import check_manifest, jobs, protocol, run_dir
from experiment_metadata import environment_metadata
from ppo_policy import FlyActorCriticPolicy  # noqa: F401: checkpoint loader

OUT = ROOT / "output" / "c11_v1" / "diagnostics"


def store_csv_new(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def store_json_new(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write("\n")


def inspect_job(job: dict, steps: int, seeds: list[int], deterministic: bool):
    run = run_dir(job, smoke=False)
    conf_path = run / "config.json"
    if not conf_path.is_file():
        raise FileNotFoundError(f"Missing completed training: {conf_path}")
    conf = json.loads(conf_path.read_text(encoding="utf-8"))
    planned, _ = protocol()
    if (conf.get("c11_protocol_sha256") != planned["fingerprint_sha256"]
        or conf.get("c11_job") != job["id"]
        or conf.get("environment_metadata", {}).get("environment_sha256")
           != planned["fingerprint"]["environment_sha256"]):
        raise RuntimeError(f"Checkpoint provenance mismatch for {job['id']}")
    model_path = run / "checkpoints" / f"model_{steps}_steps.zip"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {model_path}")
    model = PPO.load(str(model_path), device="cpu")
    model.set_random_seed(123456)  # stochastic action sampling remains reproducible

    env = ParkingEnv(level=0, reward_variant="shaped")
    rows = []
    trace = []
    first_actions = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            dist0, ang0 = env._goal_errors()
            actions = []
            speeds = []
            distances = [float(dist0)]
            angle_errors = [float(abs(ang0))]
            near_position = 0
            near_pos_and_angle = 0
            near_pos_angle_speed = 0
            stationary = 0
            return_sum = 0.0
            done = False
            final_info = {}
            while not done:
                action, _ = model.predict(obs, deterministic=deterministic)
                action = np.asarray(action, dtype=np.float32).reshape(-1)
                if not np.isfinite(action).all():
                    raise ValueError(f"Nonfinite action: {job['id']} seed {seed}")
                if not actions:
                    first_actions.append(action.copy())
                obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                final_info = info
                distance = float(info["dist_err"])
                angle = float(info["angle_err"])
                speed = float(info["speed"])
                actions.append(action.copy())
                speeds.append(speed)
                distances.append(distance)
                angle_errors.append(angle)
                near_position += int(distance < POS_TOL)
                near_pos_and_angle += int(distance < POS_TOL and angle < ANG_TOL)
                near_pos_angle_speed += int(
                    distance < POS_TOL and angle < ANG_TOL and speed < SPEED_TOL
                )
                stationary += int(speed < 0.05)
                return_sum += float(reward)
                trace.append({
                    "job": job["id"], "mode": "deterministic" if deterministic else "stochastic",
                    "episode_seed": seed, "step": len(actions),
                    "steer": float(action[0]), "throttle": float(action[1]),
                    "speed_m_s": speed,
                    "distance_m": distance, "angle_deg": math.degrees(angle),
                    "x": float(env.veh.x), "y": float(env.veh.y),
                    "yaw_rad": float(env.veh.yaw),
                    "reward": float(reward),
                })
            a = np.stack(actions)
            v = np.asarray(speeds)
            rows.append({
                "job": job["id"], "mode": "deterministic" if deterministic else "stochastic",
                "train_seed": job["train_seed"], "graph_seed": job["graph_seed"],
                "checkpoint_steps": steps, "episode_seed": seed,
                "success": int(bool(final_info.get("is_success", False))),
                "timeout": int(bool(final_info.get("timeout", False))),
                "collision": int(bool(final_info.get("collision", False))),
                "steps": len(actions), "return": return_sum,
                "start_distance_m": float(dist0),
                "min_distance_m": float(min(distances)),
                "final_distance_m": float(distances[-1]),
                "final_angle_deg": math.degrees(angle_errors[-1]),
                "final_speed_m_s": float(v[-1]),
                "mean_abs_speed_m_s": float(np.mean(v)),
                "max_abs_speed_m_s": float(np.max(v)),
                "mean_steer": float(a[:, 0].mean()),
                "std_steer": float(a[:, 0].std()),
                "mean_throttle": float(a[:, 1].mean()),
                "std_throttle": float(a[:, 1].std()),
                "frac_near_zero_throttle": float(np.mean(np.abs(a[:, 1]) < 0.05)),
                "frac_reverse_throttle": float(np.mean(a[:, 1] < -0.05)),
                "frac_saturated_steer": float(np.mean(np.abs(a[:, 0]) > 0.95)),
                "frac_nearly_stopped": float(stationary / len(actions)),
                "steps_inside_position_tolerance": near_position,
                "steps_inside_position_and_angle": near_pos_and_angle,
                "steps_inside_all_success_thresholds": near_pos_angle_speed,
            })
    finally:
        env.close()
    first = np.stack(first_actions)
    actor = model.policy.mlp_extractor.policy_net
    return rows, trace, {
        "job": job["id"],
        "mode": "deterministic" if deterministic else "stochastic",
        "episodes": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "timeout_rate": float(np.mean([r["timeout"] for r in rows])),
        "mean_initial_action": first.mean(axis=0).tolist(),
        "std_initial_action_across_seeds": first.std(axis=0).tolist(),
        "mean_abs_speed_m_s": float(np.mean([r["mean_abs_speed_m_s"] for r in rows])),
        "mean_min_distance_m": float(np.mean([r["min_distance_m"] for r in rows])),
        "mean_steps_inside_position_tolerance": float(np.mean([
            r["steps_inside_position_tolerance"] for r in rows
        ])),
        "mean_steps_inside_position_and_angle": float(np.mean([
            r["steps_inside_position_and_angle"] for r in rows
        ])),
        "mean_steer": float(np.mean([r["mean_steer"] for r in rows])),
        "mean_throttle": float(np.mean([r["mean_throttle"] for r in rows])),
        "mean_std_steer_per_episode": float(np.mean([r["std_steer"] for r in rows])),
        "mean_std_throttle_per_episode": float(np.mean([r["std_throttle"] for r in rows])),
        "mean_fraction_nearly_stopped": float(np.mean([r["frac_nearly_stopped"] for r in rows])),
        "motor_readout_gain": actor.log_readout_gain.detach().exp().cpu().numpy().tolist(),
        "motor_readout_bias": actor.readout_bias.detach().cpu().numpy().tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=(100000, 200000, 300000), default=300000)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=900200)
    parser.add_argument("--stochastic", action="store_true", help="Sample actions instead of deterministic means")
    args = parser.parse_args()
    if not (1 <= args.episodes <= 50):
        parser.error("--episodes must be between 1 and 50 for bounded diagnostic cost")
    if args.seed_start < 900200 or args.seed_start + args.episodes > 999999:
        parser.error("Diagnostic seeds must remain in 900200..999998")
    planned, _ = protocol()
    manifest = check_manifest(planned)
    meta = environment_metadata()
    if manifest["fingerprint"]["environment_sha256"] != meta["environment_sha256"]:
        raise RuntimeError("Environment fingerprint mismatch")
    selected = [j for j in jobs() if j["id"] in {"flywire_s51", "random_g101_s51"}]
    all_rows, all_trace, report = [], [], []
    for job in selected:
        rows, trace, summary = inspect_job(
            job, args.steps, list(range(args.seed_start, args.seed_start + args.episodes)),
            deterministic=not args.stochastic,
        )
        all_rows.extend(rows)
        all_trace.extend(trace)
        report.append(summary)
        print(
            f"{job['id']}: success={summary['success_rate']:.0%}, "
            f"timeout={summary['timeout_rate']:.0%}, "
            f"mean speed={summary['mean_abs_speed_m_s']:.3f}m/s, "
            f"min dist={summary['mean_min_distance_m']:.3f}m, "
            f"mean throttle={summary['mean_throttle']:+.3f}",
            flush=True,
        )
    mode = "stochastic" if args.stochastic else "deterministic"
    tag = f"ckpt{args.steps}_{mode}_s{args.seed_start}_n{args.episodes}"
    paths = [
        OUT / f"{tag}_episodes.csv",
        OUT / f"{tag}_steps.csv",
        OUT / f"{tag}_summary.json",
    ]
    if any(p.exists() for p in paths):
        raise RuntimeError("Diagnostic output already exists; not overwriting: " +
                           ", ".join(str(p) for p in paths if p.exists()))
    store_csv_new(paths[0], all_rows)
    store_csv_new(paths[1], all_trace)
    store_json_new(paths[2], {
        "protocol_sha256": manifest["fingerprint_sha256"],
        "environment_sha256": meta["environment_sha256"],
        "seed_start": args.seed_start,
        "episodes_per_model": args.episodes,
        "checkpoint_steps": args.steps,
        "mode": mode,
        "models": report,
    })
    print("Per-episode metrics:", paths[0])
    print("Step-by-step trajectories:", paths[1])
    print("Action / movement summary:", paths[2])


if __name__ == "__main__":
    main()
