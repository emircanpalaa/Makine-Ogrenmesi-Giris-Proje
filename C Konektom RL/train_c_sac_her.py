"""Train a separate C13 SAC+HER model, with FlyWire/Random graph or MLP actor.

The B method's SAME GoalRelExtractor, SAC hyperparameters, twin Q-critic and
goal-relabeling settings are used. Training stage 1 is S1 only; curriculum and
fair full-scale comparisons are subsequent work.

Run from repository root, C virtual environment enabled:

  python "C Konektom RL/train_c_sac_her.py" --smoke \
    --actor graph --graph "C Konektom RL/output/flywire_graph.json" \
    --seed 61 --run-name c13_flywire_smoke_s61

  python "C Konektom RL/train_c_sac_her.py" --actor graph \
    --graph "C Konektom RL/output/flywire_graph.json" \
    --timesteps 1000000 --seed 61 --run-name c13_flywire_s61_1m

No independent test or automatic validation is run here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from Ortak.ortam_v3 import ParkingEnv
from experiment_metadata import environment_metadata, graph_sha256
from sac_her_policy import ConnectomeSACPolicy, GoalRelExtractor

CODE_PATHS = (
    ROOT / "src" / "sac_her_policy.py",
    ROOT / "train_c_sac_her.py",
    ROOT.parent / "B SAC HER PPO" / "her_features.py",
)
OUT_ROOT = ROOT / "output" / "sac_her_runs"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", choices=("graph", "mlp"), required=True)
    p.add_argument("--graph", type=Path, default=None)
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--level", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--graph-steps", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--n-sampled-goal", type=int, default=4)
    p.add_argument("--learning-starts", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--buffer-size", type=int, default=1_000_000)
    p.add_argument("--checkpoint-freq", type=int, default=100_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true",
                   help="352 steps, 320 learning starts, 32 gradient updates; not performance evidence")
    args = p.parse_args()

    if args.actor == "graph":
        if args.graph is None or not args.graph.is_file():
            p.error("--actor graph requires an existing --graph JSON path")
    elif args.graph is not None:
        p.error("--actor mlp cannot use --graph")
    if args.run_name in (".", "..") or "/" in args.run_name or "\\" in args.run_name:
        p.error("--run-name must be a single safe directory name")
    if args.graph_steps < 1 or args.lr <= 0 or args.n_sampled_goal < 1:
        p.error("--graph-steps, --lr and --n-sampled-goal must be positive")
    if args.level != 0:
        p.error("C13 first-stage S1 training only: use --level 0")
    if args.smoke and args.timesteps is not None:
        p.error("--smoke sets its own --timesteps; do not combine")
    if not args.smoke and args.timesteps is None:
        p.error("Explicit --timesteps is required for a full experiment")

    steps = 352 if args.smoke else args.timesteps
    learning_starts = 320 if args.smoke else args.learning_starts
    batch_size = 32 if args.smoke else args.batch_size
    buffer_size = 5000 if args.smoke else args.buffer_size
    checkpoint_freq = 0 if args.smoke else args.checkpoint_freq
    if (steps < 1 or learning_starts < 1 or batch_size < 1
            or buffer_size <= 300 or checkpoint_freq < 0
            or not args.smoke and learning_starts < 300):
        p.error("Invalid training steps/buffer or learning_starts (<300 is unsafe for HER)")
    if not args.smoke and checkpoint_freq == 0:
        p.error("--checkpoint-freq must be >0 for full training")

    metadata = environment_metadata()
    graph = None
    graph_hash = None
    if args.actor == "graph":
        graph = json.loads(args.graph.read_text(encoding="utf-8"))
        if len(graph["nodes"]) != 256 or len(graph["edges"]) != 4043:
            p.error("Graph must use the approved 256-node, 4043-edge C architecture")
        graph_hash = graph_sha256(args.graph)

    out = OUT_ROOT / args.run_name
    if out.exists():
        p.error(f"Run directory exists, refusing overwrite: {out}")
    out.mkdir(parents=True, exist_ok=False)

    def make_env():
        return ParkingEnv(
            level=0,
            reward_variant="shaped",
            goal_env=True,
            goal_reward="sparse",
            goal_speed=False,
            obs_steer=False,
        )

    env = make_vec_env(make_env, n_envs=1, seed=args.seed)
    try:
        expected = {"observation", "achieved_goal", "desired_goal"}
        if set(env.observation_space.spaces) != expected:
            raise RuntimeError(f"Unexpected HER dictionary keys: {env.observation_space}")
        if env.observation_space["observation"].shape != (19,):
            raise RuntimeError("Expected 19D raw goal-based observation")
        if env.action_space.shape != (2,):
            raise RuntimeError("Expected two continuous actions")
        kwargs = dict(
            net_arch=[256, 256],
            features_extractor_class=GoalRelExtractor,
            share_features_extractor=False,
        )
        if args.actor == "graph":
            policy = ConnectomeSACPolicy
            kwargs.update(graph=graph, graph_steps=args.graph_steps)
        else:
            policy = "MultiInputPolicy"
        model = SAC(
            policy, env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(
                n_sampled_goal=args.n_sampled_goal,
                goal_selection_strategy="future",
            ),
            learning_starts=learning_starts,
            batch_size=batch_size,
            buffer_size=buffer_size,
            gamma=0.98,
            tau=0.02,
            learning_rate=args.lr,
            train_freq=1,
            gradient_steps=1,
            policy_kwargs=kwargs,
            seed=args.seed,
            device=args.device,
            verbose=1,
        )
        callbacks = None
        if checkpoint_freq:
            checkpoints = out / "checkpoints"
            checkpoints.mkdir(parents=True, exist_ok=True)
            callbacks = CheckpointCallback(
                save_freq=checkpoint_freq,
                save_path=str(checkpoints),
                name_prefix="model",
            )
        print(
            f"C13 SAC+HER actor={args.actor} seed={args.seed} "
            f"steps={steps} learning_starts={learning_starts} "
            f"HER future goals={args.n_sampled_goal} "
            f"environment={metadata['env_version']} reward={metadata['reward_version']}",
            flush=True,
        )
        model.learn(total_timesteps=steps, callback=callbacks)
        if args.smoke and getattr(model, "_n_updates", 0) == 0:
            raise RuntimeError("Smoke training did not perform any SAC gradient update")
        model.save(str(out / "model"))
        config = {
            "method": "C SAC+HER",
            "actor": args.actor,
            "graph_path": str(args.graph) if args.graph else None,
            "graph_sha256": graph_hash,
            "graph_nodes": len(graph["nodes"]) if graph is not None else None,
            "graph_edges": len(graph["edges"]) if graph is not None else None,
            "graph_steps": args.graph_steps if graph is not None else None,
            "seed": args.seed,
            "level": 0,
            "requested_timesteps": steps,
            "actual_timesteps": model.num_timesteps,
            "gradient_updates": getattr(model, "_n_updates", None),
            "learning_starts": learning_starts,
            "learning_rate": args.lr,
            "batch_size": batch_size,
            "buffer_size": buffer_size,
            "gamma": 0.98,
            "tau": 0.02,
            "train_freq": 1,
            "gradient_steps": 1,
            "n_sampled_goal": args.n_sampled_goal,
            "goal_selection_strategy": "future",
            "goal_reward": "sparse",
            "goal_speed": False,
            "obs_steer": False,
            "goal_env": True,
            "num_envs": 1,
            "network_architecture": "GoalRelExtractor + 2 x [256,256] critics",
            "model_architecture": (
                "SACMotorGraph Gaussian means + linear log_std"
                if args.actor == "graph" else "B-matched SAC MLP actor"
            ),
            "environment_metadata": metadata,
            "source_sha256": {str(path.relative_to(ROOT.parent)): graph_sha256(path)
                              for path in CODE_PATHS},
            "smoke_test": args.smoke,
            "note": "No validation or independent final test performed.",
        }
        (out / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Model: {out / 'model.zip'}")
        print(f"Config: {out / 'config.json'}")
        print(f"Gradient updates: {getattr(model, '_n_updates', 'unknown')}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
