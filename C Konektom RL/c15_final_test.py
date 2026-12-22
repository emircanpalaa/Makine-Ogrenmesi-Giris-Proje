"""C15 FlyWire curriculum: one-time, independent A/B-aligned final test.

Run from the repository root once the 300k C15 run is completed.
This file NEVER trains, selects, or changes a model. The checkpoint
was already chosen using separate C15 validation seeds 600000..600009.

Preflight (no test seeds are opened):
    python "C Konektom RL/c15_final_test.py" --preflight

One-time final evaluation of selected best_model.zip:
    python "C Konektom RL/c15_final_test.py"

Protocol: seed range 100000..100199, each S1=0, S2=1 and S3=4;
600 deterministic episodes total. Matches team A/B final test seeds.

Do not run repeated final tests to pick a different checkpoint or tune
hyperparameters. No Random C15 trained baseline exists. Only one
FlyWire training seed was used, so this is an exploratory final
evaluation, not a statistically replicated topology comparison.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "src"))
from Ortak.ortam_v3 import ParkingEnv  # noqa: E402
from experiment_metadata import environment_metadata, graph_sha256  # noqa: E402
from sac_her_policy import ConnectomeSACPolicy, GoalRelExtractor  # noqa: F401, E402

RUN_ROOT = ROOT / "output" / "sac_her_runs"
TEST_ROOT = ROOT / "output" / "c15_final_test"
FINAL_SEED_START = 100000
EPISODES = 200
SCENARIOS = (("S1", 0), ("S2", 1), ("S3", 4))
CSV_FIELDS = (
    "method", "run_name", "checkpoint", "selected_step", "train_seed",
    "scenario", "level", "episode_seed", "success", "collision", "timeout",
    "steps", "duration_seconds", "dist_err_m", "angle_err_deg",
    "final_speed_m_s", "n_maneuvers", "return",
    "goal_reward", "reward_version", "env_version",
    "environment_sha256", "model_sha256",
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def preflight(run_name: str) -> dict:
    if not run_name or run_name in {".", ".."} or "/" in run_name or "\\" in run_name:
        raise ValueError("run-name must be one safe directory name")
    directory = RUN_ROOT / run_name
    config_path = directory / "config.json"
    selection_path = directory / "best_model_meta.json"
    model_path = directory / "best_model.zip"
    validation_path = directory / "validation_curve.csv"
    for path in (config_path, selection_path, model_path, validation_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required completed C15 artifact not found: {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if config.get("method") != "C SAC+HER" or config.get("actor") != "graph":
        raise ValueError("Not a C SAC+HER graph actor")
    if config.get("experiment") != "C15 curriculum":
        raise ValueError("Expected the C15 curriculum experiment")
    if config.get("smoke_test") or int(config.get("actual_timesteps", 0)) != 300000:
        raise ValueError("Only the completed 300k C15 non-smoke run is accepted")
    if config.get("goal_env") is not True or config.get("goal_reward") != "sparse":
        raise ValueError("Unexpected goal environment or reward")
    if int(config.get("seed", -1)) != 61:
        raise ValueError("Expected FlyWire training seed 61")
    if [tuple(x) for x in config.get("stages", [])] != [(0, 0), (60000, 1), (180000, 4)]:
        raise ValueError("Unexpected training stages")
    if selection.get("validation_seeds") != [600000, 600009]:
        raise ValueError("C15 model selection must use its isolated 10-seed validation set")
    selected_step = int(selection["steps"])
    if selected_step not in range(50000, 300001, 50000):
        raise ValueError("Unexpected selected checkpoint step")

    metadata = environment_metadata()
    saved_metadata = config.get("environment_metadata", {})
    for key in ("environment_sha256", "env_version", "reward_version"):
        if metadata[key] != saved_metadata.get(key):
            raise RuntimeError(f"Environment/reward changed since C15 training: {key}")
    for source, digest in config.get("source_sha256", {}).items():
        path = REPO / source
        if not path.is_file() or graph_sha256(path) != digest:
            raise RuntimeError(f"Training source changed; do not test: {path}")
    graph_path = Path(config["graph_path"])
    if not graph_path.is_file() or graph_sha256(graph_path) != config["graph_sha256"]:
        raise RuntimeError("FlyWire graph missing or modified since training")

    # Check that selected metadata really refers to a validated step,
    # and that the reported mean-success agrees with the saved curve.
    with validation_path.open(newline="", encoding="utf-8") as f:
        curve = list(csv.DictReader(f))
    at_step = [r for r in curve if int(r["train_steps"]) == selected_step]
    if [r["scenario"] for r in at_step] != ["S1", "S2", "S3"]:
        raise ValueError("Missing S1/S2/S3 validation rows at selected checkpoint")
    mean_success = float(np.mean([float(r["success_rate"]) for r in at_step]))
    if not np.isclose(mean_success, float(selection["mean_success"]), atol=1e-9):
        raise ValueError("Selection metadata disagrees with validation curve")
    return {
        "run": directory, "config": config, "selection": selection,
        "model_path": model_path, "model_sha256": sha256(model_path),
        "metadata": metadata, "mean_validation_success": mean_success,
    }


def evaluate(source: dict, output: Path, device: str) -> None:
    start_time = time.monotonic()
    config, selection = source["config"], source["selection"]
    run_name = source["run"].name
    all_rows = []
    report = {
        "purpose": "C15 one-time independent final test (not model selection)",
        "method": "C FlyWire SAC+HER curriculum",
        "run_name": run_name, "checkpoint": "best_model",
        "selected_step": selection["steps"],
        "train_seed": config["seed"],
        "train_timesteps": config["actual_timesteps"],
        "selection_validation_seeds": selection["validation_seeds"],
        "selection_validation_mean_success": selection["mean_success"],
        "test_seed_start": FINAL_SEED_START,
        "test_seed_end": FINAL_SEED_START + EPISODES - 1,
        "episodes_per_scenario": EPISODES,
        "scenario_levels": dict(SCENARIOS),
        "reward": "goal_env=True, sparse HER reward (not B's PPO shaped reward)",
        "environment_metadata": source["metadata"],
        "model_sha256": source["model_sha256"],
        "metrics": {},
        "limitations": (
            "One FlyWire training seed, no C15 Random baseline. "
            "Not an equal-training-budget comparison to B (1.5M SAC+HER). "
            "A has access to more complete environment information."
        ),
    }
    output.mkdir(parents=True, exist_ok=False)
    rows_path = output / "episode_results.csv"
    summary_path = output / "final_summary.json"
    with rows_path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for scenario, level in SCENARIOS:
            env = ParkingEnv(
                level=level, reward_variant="shaped",
                goal_env=True, goal_reward="sparse",
                goal_speed=False, obs_steer=False,
            )
            scen_rows = []
            try:
                model = SAC.load(str(source["model_path"]), env=env, device=device)
                for index, episode_seed in enumerate(
                    range(FINAL_SEED_START, FINAL_SEED_START + EPISODES), start=1
                ):
                    obs, _ = env.reset(seed=episode_seed)
                    done, ep_return = False, 0.0
                    while not done:
                        action, _ = model.predict(obs, deterministic=True)
                        obs, reward, terminated, truncated, info = env.step(action)
                        ep_return += float(reward)
                        done = bool(terminated or truncated)
                    steps = int(info["steps"])
                    row = {
                        "method": "C FlyWire SAC+HER", "run_name": run_name,
                        "checkpoint": "best_model", "selected_step": selection["steps"],
                        "train_seed": config["seed"], "scenario": scenario,
                        "level": level, "episode_seed": episode_seed,
                        "success": int(info["is_success"]),
                        "collision": int(info["collision"]),
                        "timeout": int(info["timeout"]),
                        "steps": steps,
                        "duration_seconds": steps * float(env.veh.p.dt),
                        "dist_err_m": float(info["dist_err"]),
                        "angle_err_deg": float(np.rad2deg(info["angle_err"])),
                        "final_speed_m_s": float(info["speed"]),
                        "n_maneuvers": int(info["n_maneuvers"]),
                        "return": ep_return, "goal_reward": "sparse",
                        "reward_version": source["metadata"]["reward_version"],
                        "env_version": source["metadata"]["env_version"],
                        "environment_sha256": source["metadata"]["environment_sha256"],
                        "model_sha256": source["model_sha256"],
                    }
                    scen_rows.append(row)
                    writer.writerow(row)
                    if index % 50 == 0 or index == EPISODES:
                        f.flush()
                        print(f"[C15 final] {scenario} {index}/{EPISODES}; "
                              f"elapsed={(time.monotonic()-start_time)/60:.1f} min",
                              flush=True)
            finally:
                env.close()
            all_rows.extend(scen_rows)
            metrics = {
                "episodes": EPISODES,
                "success_rate": float(np.mean([r["success"] for r in scen_rows])),
                "collision_rate": float(np.mean([r["collision"] for r in scen_rows])),
                "timeout_rate": float(np.mean([r["timeout"] for r in scen_rows])),
                "mean_steps": float(np.mean([r["steps"] for r in scen_rows])),
                "mean_duration_seconds": float(np.mean([r["duration_seconds"] for r in scen_rows])),
                "mean_final_dist_cm": float(np.mean([r["dist_err_m"] for r in scen_rows]) * 100),
                "mean_final_angle_deg": float(np.mean([r["angle_err_deg"] for r in scen_rows])),
                "mean_maneuvers": float(np.mean([r["n_maneuvers"] for r in scen_rows])),
                "mean_return": float(np.mean([r["return"] for r in scen_rows])),
            }
            report["metrics"][scenario] = metrics
            # Partial output is labelled clearly; final_summary is written
            # only once all 600 episodes have finished.
            (output / "partial_metrics.json").write_text(
                json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8"
            )
            print(f"[C15 final] {scenario}: success={metrics['success_rate']:.1%}, "
                  f"collision={metrics['collision_rate']:.1%}, "
                  f"timeout={metrics['timeout_rate']:.1%}", flush=True)
    report["elapsed_minutes"] = (time.monotonic() - start_time) / 60
    summary_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8"
    )
    print(f"\nC15 final test complete: {summary_path}", flush=True)
    print(f"Episode-level CSV: {rows_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-name", default="c15_flywire_s61_pilot")
    p.add_argument("--device", default="cpu")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    source = preflight(args.run_name)
    print(f"Preflight OK: run={args.run_name}, "
          f"best_step={source['selection']['steps']}, "
          f"validation_mean={source['mean_validation_success']:.1%}")
    print(f"Model SHA256: {source['model_sha256']}")
    if args.preflight:
        print("No final-test seeds opened (preflight only).")
        return
    path = TEST_ROOT / f"{args.run_name}_best_seed100000_n200"
    if path.exists():
        p.error(f"Final-test output already exists. Refusing another test/overwrite: {path}")
    evaluate(source, path, device=args.device)


if __name__ == "__main__":
    main()
