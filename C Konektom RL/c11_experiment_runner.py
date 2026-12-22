"""C11 protocol-locked experiment runner: 3 FlyWire + 9 rewired-graph PPO runs.

From repository root:
  python "C Konektom RL/c11_experiment_runner.py" plan
  python "C Konektom RL/c11_experiment_runner.py" prepare
  python "C Konektom RL/c11_experiment_runner.py" smoke
  python "C Konektom RL/c11_experiment_runner.py" train --only flywire_s51
  python "C Konektom RL/c11_experiment_runner.py" train --all

IMPORTANT: 'train --all' executes 3.6 million environment steps and does not
evaluate or select models. The independent test set is NOT used here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from experiment_metadata import environment_metadata, graph_sha256
from make_random_control import randomize

GRAPH_SEEDS = (101, 102, 103)
TRAIN_SEEDS = (51, 52, 53)
TOTAL_STEPS = 300_000
CHECKPOINT_FREQ = 50_000
N_STEPS = 512
GRAPH_STEPS = 3

OUTPUT = ROOT / "output"
PROTOCOL_DIR = OUTPUT / "c11_v1"
MANIFEST = PROTOCOL_DIR / "manifest.json"
BASE_GRAPH = OUTPUT / "flywire_graph.json"
CODE_FILES = (
    "src/brain_model.py",
    "src/ppo_policy.py",
    "src/make_random_control.py",
    "src/experiment_metadata.py",
    "c8_train_checkpoints.py",
)


def canonical_sha(data: object) -> str:
    raw = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def random_graph_path(seed: int) -> Path:
    return OUTPUT / "random_controls" / f"graph_s{seed}.json"


def _edges_signature(edges: list[dict]) -> set[tuple[int, int]]:
    return {(edge["pre"], edge["post"]) for edge in edges}


def validate_graph(real: dict, random_graph: dict, graph_seed: int) -> None:
    reference, edges = real["edges"], random_graph["edges"]
    assert len(real["nodes"]) == 256 and len(reference) == 4043
    assert random_graph["nodes"] == real["nodes"], "Neurons changed"
    assert random_graph["selection"]["seed"] == graph_seed
    assert len(edges) == len(reference)
    orig, rewired = _edges_signature(reference), _edges_signature(edges)
    assert len(orig) == len(reference), "Original graph has duplicate directed edges"
    assert len(rewired) == len(edges), "Rewired graph has duplicate directed edges"
    assert all(a != b for a, b in rewired), "Self-loop found"
    assert orig != rewired, "Rewiring produced unchanged topology"
    for key in ("pre", "post"):
        assert Counter(e[key] for e in edges) == Counter(e[key] for e in reference), (
            f"{key}-degree vector changed"
        )
    # Edge sign and synapse strengths travel with their original outgoing node.
    assert Counter((e["pre"], e["sign"], e["synapses"]) for e in edges) == Counter(
        (e["pre"], e["sign"], e["synapses"]) for e in reference
    ), "Per-source signed synaptic strengths changed"


def jobs() -> list[dict]:
    result = [
        {"id": f"flywire_s{train_seed}", "kind": "flywire",
         "graph_seed": None, "train_seed": train_seed, "graph_path": BASE_GRAPH}
        for train_seed in TRAIN_SEEDS
    ]
    result += [
        {"id": f"random_g{graph_seed}_s{train_seed}", "kind": "random",
         "graph_seed": graph_seed, "train_seed": train_seed,
         "graph_path": random_graph_path(graph_seed)}
        for graph_seed in GRAPH_SEEDS for train_seed in TRAIN_SEEDS
    ]
    return result


def protocol() -> tuple[dict, dict[int, dict]]:
    meta = environment_metadata()
    if meta["reward_version"] != "v1" or meta["env_version"] != "v3-kunye10":
        raise RuntimeError(f"Unexpected C11 environment: {meta['reward_version']}/{meta['env_version']}")
    real = read_json(BASE_GRAPH)
    graphs = {}
    topology_sets = []
    for seed in GRAPH_SEEDS:
        candidate = randomize(real, seed=seed)
        validate_graph(real, candidate, seed)
        topology_sets.append(_edges_signature(candidate["edges"]))
        graphs[seed] = candidate
    if len({frozenset(t) for t in topology_sets}) != len(GRAPH_SEEDS):
        raise RuntimeError("Random graph topologies are not mutually distinct")
    fingerprint = {
        "protocol": "C11-v1-S1-300k",
        "env_version": meta["env_version"],
        "reward_version": meta["reward_version"],
        "reward_parameters": meta["reward_parameters"],
        "environment_sha256": meta["environment_sha256"],
        "source_sha256": {name: graph_sha256(ROOT / name) for name in CODE_FILES},
        "graph_sha256": {
            "flywire": graph_sha256(BASE_GRAPH),
            **{f"random_g{seed}": canonical_sha(graphs[seed]) for seed in GRAPH_SEEDS},
        },
        "graph_seeds": list(GRAPH_SEEDS),
        "train_seeds": list(TRAIN_SEEDS),
        "level": 0,
        "reward_variant": "shaped",
        "total_timesteps": TOTAL_STEPS,
        "checkpoint_freq": CHECKPOINT_FREQ,
        "n_steps": N_STEPS,
        "graph_steps": GRAPH_STEPS,
        "batch_size": 64,
        "n_epochs": 5,
        "learning_rate": 3e-4,
        "validation_seed_start": 300000,
        "validation_episodes": 100,
        "proposed_final_test_seed_start": 400000,
        "proposed_final_test_episodes": 200,
        "note": "Final test must be approved by team and remain unopened until validation selection.",
    }
    return {"fingerprint": fingerprint, "fingerprint_sha256": canonical_sha(fingerprint),
            "created_at_git_commit": meta["git_commit"]}, graphs


def check_manifest(proposed: dict) -> dict:
    if not MANIFEST.is_file():
        raise RuntimeError(f"Missing C11 manifest: {MANIFEST}. Run 'prepare' first.")
    existing = read_json(MANIFEST)
    if existing.get("fingerprint_sha256") != proposed["fingerprint_sha256"] or (
        existing.get("fingerprint") != proposed["fingerprint"]
    ):
        raise RuntimeError(
            "C11 protocol has changed (environment, graphs, algorithm, or settings). "
            "Stop: do not combine incompatible training runs."
        )
    for seed in GRAPH_SEEDS:
        path = random_graph_path(seed)
        if not path.is_file():
            raise RuntimeError(f"Missing prepared random graph: {path}")
        # Same seed is necessary, but also compare every edge/weight to the manifest.
        if canonical_sha(read_json(path)) != existing["fingerprint"]["graph_sha256"][f"random_g{seed}"]:
            raise RuntimeError(f"Random graph contents changed since preparation: {path}")
    return existing


def prepare(proposed: dict, random_graphs: dict[int, dict]) -> None:
    for seed, graph in random_graphs.items():
        path = random_graph_path(seed)
        if path.exists():
            if read_json(path) != graph:
                raise RuntimeError(f"Existing graph differs; refusing overwrite: {path}")
            print(f"PASS existing graph: {path}")
        else:
            save_json(path, graph)
            print(f"Created graph: {path}")
    if MANIFEST.exists():
        check_manifest(proposed)
        print(f"PASS existing locked manifest: {MANIFEST}")
    else:
        save_json(MANIFEST, proposed)
        print(f"Created locked manifest: {MANIFEST}")
    print("Protocol SHA-256:", proposed["fingerprint_sha256"])


def run_dir(job: dict, *, smoke: bool) -> Path:
    suffix = "smoke" if smoke else "300k"
    return OUTPUT / "ppo_runs" / f"c11_v1_{job['id']}_{suffix}"


def run_one(job: dict, manifest: dict, *, smoke: bool) -> None:
    out = run_dir(job, smoke=smoke)
    expected_steps = 512 if smoke else TOTAL_STEPS
    n_steps = 128 if smoke else N_STEPS
    ckpt_freq = 128 if smoke else CHECKPOINT_FREQ

    if out.exists() and any(out.iterdir()):
        model_path, config_path = out / "model.zip", out / "config.json"
        if not (model_path.is_file() and config_path.is_file()):
            raise RuntimeError(f"Incomplete run preserved for inspection: {out}")
        config = read_json(config_path)
        checks = {
            "c11_protocol_sha256": manifest["fingerprint_sha256"],
            "seed": job["train_seed"],
            "requested_timesteps": expected_steps,
            "n_steps": n_steps,
            "graph_sha256": graph_sha256(job["graph_path"]),
        }
        if any(config.get(k) != v for k, v in checks.items()):
            raise RuntimeError(f"Existing run does not match locked C11 protocol: {out}")
        if int(config.get("actual_timesteps", 0)) < expected_steps:
            raise RuntimeError(f"Existing run is shorter than requested: {out}")
        print(f"SKIP verified completed run: {out.name}", flush=True)
        return

    log = PROTOCOL_DIR / "logs" / f"{out.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-u", str(ROOT / "c8_train_checkpoints.py"),
        "--graph", str(job["graph_path"]), "--level", "0",
        "--timesteps", str(expected_steps), "--n-steps", str(n_steps),
        "--checkpoint-freq", str(ckpt_freq), "--seed", str(job["train_seed"]),
        "--graph-steps", str(GRAPH_STEPS), "--run-name", out.name,
    ]
    print(f"START {job['id']}: {expected_steps} steps; log={log}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        returncode = subprocess.call(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
    if returncode:
        raise RuntimeError(f"Training failed with exit {returncode}; inspect {log} (run retained)")
    config_path = out / "config.json"
    if not config_path.is_file() or not (out / "model.zip").is_file():
        raise RuntimeError(f"Training ended without model/config: {out}")
    config = read_json(config_path)
    if config.get("graph_sha256") != graph_sha256(job["graph_path"]):
        raise RuntimeError("Trained graph differs from expected graph")
    if config["environment_metadata"]["environment_sha256"] != manifest["fingerprint"]["environment_sha256"]:
        raise RuntimeError("Environment changed during training; refusing to mark run complete")
    config.update({
        "c11_protocol_sha256": manifest["fingerprint_sha256"],
        "c11_job": job["id"],
        "graph_seed": job["graph_seed"],
        "train_seed": job["train_seed"],
        "c11_smoke_test": smoke,
    })
    save_json(config_path, config)
    print(f"DONE {job['id']}; model={out / 'model.zip'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "smoke", "train"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--only", help="Job identifier, e.g. flywire_s51 or random_g101_s51")
    selection.add_argument("--all", action="store_true", help="Explicitly allow all 12 long runs")
    args = parser.parse_args()

    if args.action != "train" and (args.only or args.all):
        parser.error("--only and --all are only valid with 'train'")
    if args.action == "train" and not (args.only or args.all):
        parser.error("Long training requires --only JOB or --all")
    planned, generated = protocol()
    if args.action == "plan":
        print(f"C11 protocol: {planned['fingerprint_sha256']}")
        for job in jobs():
            print(f"{job['id']:22s} train_seed={job['train_seed']} graph={job['graph_path']}")
        print("Planned: 3 FlyWire + 9 Random = 12 x 300000 steps; no files modified.")
        return
    if args.action == "prepare":
        prepare(planned, generated)
        return

    manifest = check_manifest(planned)
    if args.action == "smoke":
        for name in ("flywire_s51", "random_g101_s51"):
            job = next(j for j in jobs() if j["id"] == name)
            run_one(job, manifest, smoke=True)
        print("PASS: C11 smoke runs complete; not performance evidence.")
        return

    subset = jobs() if args.all else [j for j in jobs() if j["id"] == args.only]
    if not subset:
        parser.error(f"Unknown job {args.only!r}. Run 'plan' to list identifiers.")
    for i, job in enumerate(subset, 1):
        print(f"=== C11 {i}/{len(subset)}: {job['id']} ===", flush=True)
        run_one(job, manifest, smoke=False)
    print("Requested training jobs completed. No validation/test was executed.")


if __name__ == "__main__":
    main()
