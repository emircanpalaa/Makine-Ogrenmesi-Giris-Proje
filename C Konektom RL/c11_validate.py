"""C11 validation-only checkpoint evaluation and frozen model selection.

This script NEVER evaluates the independent final-test seeds.
From the repository root:
  python "C Konektom RL/c11_validate.py" status
  python "C Konektom RL/c11_validate.py" smoke-eval
  python "C Konektom RL/c11_validate.py" validate --only flywire_s51
  python "C Konektom RL/c11_validate.py" validate --all
  python "C Konektom RL/c11_validate.py" freeze

The validation protocol is locked to the C11 manifest: S1, 100 episodes,
seed 300000-300099. Freeze only after all 12 x 3 validations complete.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from c11_experiment_runner import (
    MANIFEST, OUTPUT, PROTOCOL_DIR, check_manifest, jobs, protocol, read_json,
    run_dir,
)

STEPS = (100_000, 200_000, 300_000)
VALIDATION_DIR = PROTOCOL_DIR / "validation"
SMOKE_DIR = PROTOCOL_DIR / "smoke_evaluation"
SELECTION_FILE = VALIDATION_DIR / "frozen_selection.json"
FIELDNAMES = (
    "job", "kind", "graph_seed", "train_seed", "checkpoint_steps",
    "success_rate", "collision_rate", "timeout_rate", "mean_final_dist_m",
    "mean_final_angle_deg", "mean_return", "mean_steps",
    "episodes", "seed_start", "reward_version", "env_version",
    "environment_sha256", "model_sha256", "evaluation_code_sha256", "protocol_sha256",
)


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def save_json_new(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create prevents overwriting selections/results.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def checkpoint_path(job: dict, *, smoke: bool, steps: int = 0) -> Path:
    run = run_dir(job, smoke=smoke)
    if smoke:
        return run / "model.zip"
    return run / "checkpoints" / f"model_{steps}_steps.zip"


def verify_training(job: dict, manifest: dict, *, smoke: bool) -> dict:
    path = run_dir(job, smoke=smoke) / "config.json"
    if not path.is_file():
        raise RuntimeError(f"No completed training config: {path}")
    conf = read_json(path)
    expected = manifest["fingerprint"]
    if (
        conf.get("c11_protocol_sha256") != manifest["fingerprint_sha256"]
        or conf.get("c11_job") != job["id"]
        or conf.get("graph_seed") != job["graph_seed"]
        or conf.get("train_seed") != job["train_seed"]
        or conf.get("c11_smoke_test") is not smoke
        or conf.get("seed") != job["train_seed"]
        or conf.get("graph_sha256") != digest(job["graph_path"])
        or conf.get("environment_metadata", {}).get("environment_sha256")
           != expected["environment_sha256"]
        or conf.get("environment_metadata", {}).get("reward_version")
           != expected["reward_version"]
        or conf.get("n_steps") != (128 if smoke else 512)
        or conf.get("requested_timesteps") != (512 if smoke else 300000)
        or int(conf.get("actual_timesteps", 0)) < (512 if smoke else 300000)
    ):
        raise RuntimeError(f"Training metadata doesn't match locked protocol: {path}")
    return conf


def paths_for(job: dict, *, smoke: bool, steps: int) -> tuple[Path, Path]:
    folder = SMOKE_DIR if smoke else VALIDATION_DIR
    tag = f"{job['id']}_{'smoke' if smoke else str(steps)}"
    return folder / f"{tag}_episodes.csv", folder / f"{tag}_summary.json"


def validate_one(
    job: dict, manifest: dict, *, smoke: bool, steps: int = 0,
) -> dict:
    verify_training(job, manifest, smoke=smoke)
    model = checkpoint_path(job, smoke=smoke, steps=steps)
    if not model.is_file():
        raise RuntimeError(f"Missing checkpoint: {model}")
    episodes_csv, summary_path = paths_for(job, smoke=smoke, steps=steps)
    model_hash = digest(model)
    evaluation_code_sha256 = digest(Path(__file__).resolve().parent / "evaluate_c_ppo.py")
    count = 3 if smoke else manifest["fingerprint"]["validation_episodes"]
    start = 900100 if smoke else manifest["fingerprint"]["validation_seed_start"]
    if not smoke and (start != 300000 or count != 100):
        raise RuntimeError("Unexpected validation seed range; stopping")

    if episodes_csv.exists() or summary_path.exists():
        if not (episodes_csv.is_file() and summary_path.is_file()):
            raise RuntimeError(f"Partial evaluation; inspect before retry: {episodes_csv}")
        old = read_json(summary_path)
        if (old.get("model_sha256") != model_hash
                or old.get("protocol_sha256") != manifest["fingerprint_sha256"]
                or old.get("seed_start") != start or old.get("episodes") != count
                or old.get("evaluation_code_sha256") != evaluation_code_sha256):
            raise RuntimeError(f"Existing result differs from current protocol: {summary_path}")
        with episodes_csv.open(newline="", encoding="utf-8") as stream:
            data = list(csv.DictReader(stream))
        if (len(data) != count or [int(r["episode_seed"]) for r in data]
                != list(range(start, start + count))):
            raise RuntimeError(f"Episode CSV damaged or incomplete: {episodes_csv}")
        print(f"SKIP verified evaluation: {summary_path.name}", flush=True)
        return old

    episodes_csv.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(Path(__file__).resolve().parent / "evaluate_c_ppo.py"),
        "--model", str(model), "--level", "0",
        "--episodes", str(count), "--seed-start", str(start),
        "--episodes-csv", str(episodes_csv), "--scenario", "S1",
        "--method", job["kind"], "--train-seed", str(job["train_seed"]),
    ]
    if job["graph_seed"] is not None:
        command += ["--graph-seed", str(job["graph_seed"])]
    print(f"START evaluation: {job['id']} {steps if not smoke else 'smoke'}", flush=True)
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Evaluation failed (exit {result.returncode}):\n{result.stdout}\n{result.stderr}"
        )
    try:
        index = result.stdout.index("{")
        summary = json.JSONDecoder().raw_decode(result.stdout[index:])[0]
    except (ValueError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not parse evaluation JSON:\n{result.stdout}") from exc
    if (summary.get("environment_sha256") != manifest["fingerprint"]["environment_sha256"]
            or summary.get("reward_version") != manifest["fingerprint"]["reward_version"]
            or summary.get("env_version") != manifest["fingerprint"]["env_version"]
            or summary.get("episodes") != count):
        raise RuntimeError("Environment or count mismatch during evaluation")
    with episodes_csv.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != count or [int(r["episode_seed"]) for r in rows] != list(range(start, start + count)):
        raise RuntimeError("Episode output has incorrect count or seeds")
    summary.update({
        "job": job["id"], "kind": job["kind"],
        "graph_seed": job["graph_seed"], "train_seed": job["train_seed"],
        "checkpoint_steps": 512 if smoke else steps,
        "seed_start": start,
        "model_sha256": model_hash,
        "evaluation_code_sha256": evaluation_code_sha256,
        "protocol_sha256": manifest["fingerprint_sha256"],
    })
    save_json_new(summary_path, summary)
    print(f"DONE evaluation: {job['id']} success={summary['success_rate']:.1%}", flush=True)
    return summary


def summaries() -> list[dict]:
    result = []
    for job in jobs():
        for step in STEPS:
            _, summary_path = paths_for(job, smoke=False, steps=step)
            if summary_path.is_file():
                result.append(read_json(summary_path))
    return result


def refresh_summary_csv(manifest: dict) -> None:
    data = summaries()
    if any(r["protocol_sha256"] != manifest["fingerprint_sha256"] for r in data):
        raise RuntimeError("Result protocol mismatch")
    target = VALIDATION_DIR / "checkpoint_summary.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in data:
            record = {k: row.get(k) for k in FIELDNAMES}
            writer.writerow(record)
    temporary.replace(target)
    print(f"Saved {len(data)}/36 validation summaries: {target}")


def freeze(manifest: dict) -> None:
    if SELECTION_FILE.exists():
        raise RuntimeError(f"Already frozen: {SELECTION_FILE} (will not overwrite)")
    choice = []
    for job in jobs():
        candidate = []
        for step in STEPS:
            ep_csv, summary_path = paths_for(job, smoke=False, steps=step)
            if not ep_csv.is_file() or not summary_path.is_file():
                raise RuntimeError(f"Validation incomplete for {job['id']} at {step} steps")
            row = validate_one(job, manifest, smoke=False, steps=step)
            candidate.append(row)
        # Predeclared ordering: success descending, collision ascending,
        # distance error ascending, then earlier checkpoint.
        selected = max(candidate, key=lambda x: (
            x["success_rate"], -x["collision_rate"],
            -x["mean_final_dist_m"], -x["checkpoint_steps"],
        ))
        choice.append({
            "job": job["id"], "kind": job["kind"],
            "graph_seed": job["graph_seed"], "train_seed": job["train_seed"],
            "selected_steps": selected["checkpoint_steps"],
            "validation_success_rate": selected["success_rate"],
            "validation_collision_rate": selected["collision_rate"],
            "validation_distance_m": selected["mean_final_dist_m"],
            "model_path": str(checkpoint_path(job, smoke=False,
                                              steps=selected["checkpoint_steps"])),
            "model_sha256": selected["model_sha256"],
        })
    output = {
        "protocol_sha256": manifest["fingerprint_sha256"],
        "selection_rule": "max success; min collision; min distance; earliest checkpoint",
        "validation_seed_start": 300000,
        "validation_episodes": 100,
        "selection": choice,
        "final_test_status": "NOT EVALUATED; team approval required",
    }
    save_json_new(SELECTION_FILE, output)
    print(f"FROZEN {len(choice)} checkpoint selections: {SELECTION_FILE}")


def show_status(manifest: dict) -> None:
    counts = defaultdict(int)
    for job in jobs():
        train = run_dir(job, smoke=False)
        ready = (train / "config.json").is_file() and (train / "model.zip").is_file()
        n = sum(paths_for(job, smoke=False, steps=s)[1].is_file() for s in STEPS)
        print(f"{job['id']:20s} trained={'yes' if ready else 'no ':3s} "
              f"validated={n}/3")
        counts["trained"] += int(ready)
        counts["validated"] += n
    print(f"Total: {counts['trained']}/12 trainings, "
          f"{counts['validated']}/36 checkpoint evaluations")
    print(f"Frozen selection: {'yes' if SELECTION_FILE.is_file() else 'no'}")
    print(f"Locked protocol: {manifest['fingerprint_sha256']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "smoke-eval", "validate", "freeze"))
    grp = parser.add_mutually_exclusive_group()
    grp.add_argument("--only", help="Specific C11 job identifier")
    grp.add_argument("--all", action="store_true", help="Validate all 12 completed training jobs")
    args = parser.parse_args()
    if args.action == "validate" and not (args.only or args.all):
        parser.error("Use validate --only JOB or validate --all")
    if args.action != "validate" and (args.only or args.all):
        parser.error("--only / --all is only valid with validate")
    planned, _ = protocol()
    manifest = check_manifest(planned)

    if args.action == "status":
        show_status(manifest)
    elif args.action == "smoke-eval":
        chosen = [job for job in jobs() if job["id"] in ("flywire_s51", "random_g101_s51")]
        for job in chosen:
            validate_one(job, manifest, smoke=True)
        print("PASS: FlyWire and Random smoke evaluation; not scientific evidence.")
    elif args.action == "validate":
        chosen = jobs() if args.all else [job for job in jobs() if job["id"] == args.only]
        if not chosen:
            parser.error(f"Unknown job: {args.only!r}")
        if SELECTION_FILE.exists():
            raise RuntimeError("Validation selections already frozen; no further validation runs")
        for job in chosen:
            for step in STEPS:
                validate_one(job, manifest, smoke=False, steps=step)
            refresh_summary_csv(manifest)
    else:
        freeze(manifest)


if __name__ == "__main__":
    main()
