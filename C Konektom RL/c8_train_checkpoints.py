"""C8: fresh PPO training with periodic, comparable checkpoints.

Place in 'C Konektom RL/' alongside train_c_ppo.py. Uses the exact same
PPO hyperparameters, graph policy and unmodified Ortak/ortam_v3 ParkingEnv
as train_c_ppo.py. Starts a NEW run; this does not resume a checkpoint.

Example (from C Konektom RL):
  python c8_train_checkpoints.py --graph output/flywire_graph.json \
      --seed 43 --timesteps 300000 --run-name c8_flywire_s43_300k

Checkpoint paths:
  output/ppo_runs/<run-name>/checkpoints/model_50000_steps.zip
  output/ppo_runs/<run-name>/checkpoints/model_100000_steps.zip
  ...
Final model:
  output/ppo_runs/<run-name>/model.zip

Note: CheckpointCallback saves inside a PPO rollout; the final checkpoint
might differ slightly from the model saved after the last completed rollout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from Ortak.ortam_v3 import ParkingEnv
from ppo_policy import FlyActorCriticPolicy
from experiment_metadata import environment_metadata, graph_sha256


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--checkpoint-freq", type=int, default=50_000)
    p.add_argument("--n-steps", type=int, default=512)
    p.add_argument("--seed", type=int, default=43)
    p.add_argument("--graph-steps", type=int, default=3)
    p.add_argument("--run-name", required=True)
    args = p.parse_args()

    if args.timesteps <= 0 or args.checkpoint_freq <= 0 or args.n_steps <= 0:
        p.error("--timesteps, --checkpoint-freq and --n-steps must be > 0")
    if not args.graph.is_file():
        p.error(f"Graph JSON not found: {args.graph}")
    if '/' in args.run_name or '\\' in args.run_name or args.run_name in ('.', '..'):
        p.error("--run-name must be a single directory name")

    meta = environment_metadata()
    graph_hash = graph_sha256(args.graph)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    out = ROOT / "output" / "ppo_runs" / args.run_name
    if out.exists() and any(out.iterdir()):
        p.error(f"Run directory is not empty: {out}. Choose a unique --run-name")
    ckpt_dir = out / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = Monitor(ParkingEnv(level=args.level, reward_variant="shaped"))
    try:
        assert env.observation_space.shape == (22,), env.observation_space
        assert env.action_space.shape == (2,), env.action_space
        model = PPO(
            FlyActorCriticPolicy,
            env,
            policy_kwargs={"graph": graph, "graph_steps": args.graph_steps},
            device="cpu",
            seed=args.seed,
            verbose=1,
            learning_rate=3e-4,
            n_steps=args.n_steps,
            batch_size=64,
            n_epochs=5,
        )
        actor = model.policy.mlp_extractor.policy_net
        print(f"C8 actor: {actor.n} neurons, {actor.pre.numel()} edges")
        print(f"Seed={args.seed}; graph={args.graph}; checkpoints every {args.checkpoint_freq} env steps")
        cb = CheckpointCallback(
            save_freq=args.checkpoint_freq,
            save_path=str(ckpt_dir),
            name_prefix="model",
            verbose=1,
        )
        model.learn(total_timesteps=args.timesteps, callback=cb)
        model.save(str(out / "model"))
        config = {
            "method": "C connectome PPO + C5 trainable gain/bias",
            "graph_path": str(args.graph),
            "graph_source": graph.get("source"),
            "graph_neurons": len(graph["nodes"]),
            "graph_edges": len(graph["edges"]),
            "level": args.level,
            "requested_timesteps": args.timesteps,
            "actual_timesteps": model.num_timesteps,
            "checkpoint_frequency_steps": args.checkpoint_freq,
            "seed": args.seed,
            "n_steps": args.n_steps,
            "graph_steps": args.graph_steps,
            "learning_rate": 3e-4,
            "batch_size": 64,
            "n_epochs": 5,
            "reward_variant": "shaped",
            "training_type": "new run from scratch (NOT resume)",
            "environment_metadata": meta,
            "graph_sha256": graph_hash,
            "model_architecture": "FlyActorCriticPolicy (graph actor, separate MLP critic)",
            "obs_steer": False,
            "goal_env": False,
            "obs_noise_std": 0.0,
            "pos_noise_std": 0.0,
            "jerk_penalty": meta["reward_parameters"]["w_jerk"],
        }
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        print("Final model:", out / "model.zip")
        print("Periodic checkpoints:", ckpt_dir)
    finally:
        env.close()


if __name__ == "__main__":
    main()
