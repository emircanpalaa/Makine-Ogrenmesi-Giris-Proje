"""C15: S1 -> S2 -> S3 curriculum for C's FlyWire/Random SAC+HER actor.

This is a NEW training run from scratch. C11/C13 models, sources, rewards,
HER goal definitions, and training artifacts are never modified.

Repository root, C virtual environment active:

  python "C Konektom RL/c15_train_curriculum.py" --smoke \
    --graph "C Konektom RL/output/flywire_graph.json" \
    --run-name c15_flywire_smoke_s61

  python "C Konektom RL/c15_train_curriculum.py" \
    --graph "C Konektom RL/output/flywire_graph.json" \
    --run-name c15_flywire_s61_pilot --seed 61 \
    --timesteps 300000 --stages "0:0,60000:1,180000:4" \
    --checkpoint-freq 50000 --eval-freq 50000 --eval-episodes 10

This pilot is NOT a B-matched full-scale experiment and has NO final test.
The full B-matched stage schedule is "0:0,150000:1,500000:4"
with 1500000 total steps (not automatically started).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env

from Ortak.ortam_v3 import ParkingEnv
from experiment_metadata import environment_metadata, graph_sha256
from sac_her_policy import ConnectomeSACPolicy, GoalRelExtractor

OUT_ROOT = ROOT / "output" / "sac_her_runs"
EVAL_LEVELS = (("S1", 0), ("S2", 1), ("S3", 4))
# C15 validation only. Never use C10/C11/B validation, diagnostics or final test.
EVAL_SEED_START = 600000
CODE_FILES = (
    ROOT / "c15_train_curriculum.py",
    ROOT / "src" / "sac_her_policy.py",
    ROOT / "src" / "ppo_policy.py",
    REPO / "B SAC HER PPO" / "her_features.py",
)


def parse_stages(raw: str, total_steps: int) -> list[tuple[int, int]]:
    try:
        parts = [part.strip() for part in raw.split(",")]
        stages = [tuple(int(v) for v in part.split(":")) for part in parts]
    except (ValueError, TypeError) as exc:
        raise ValueError("Stages format: 0:0,150000:1,500000:4") from exc
    if not stages or any(len(x) != 2 for x in stages):
        raise ValueError("Every stage needs a start step and level")
    if stages[0] != (0, 0):
        raise ValueError("First stage must be 0:0 (S1)")
    if any(t < 0 or t >= total_steps for t, _ in stages):
        raise ValueError("Stage start times must be inside training budget")
    if any(stages[i][0] >= stages[i + 1][0] for i in range(len(stages)-1)):
        raise ValueError("Stage start times must be strictly increasing")
    if [lv for _, lv in stages] != [0, 1, 4]:
        raise ValueError("C15 needs all three ordered stages: 0 -> 1 -> 4")
    return stages


class CurriculumStageCallback(BaseCallback):
    """Match method B: 60% episodes at current level, 40% prior levels.

    Changes apply at the NEXT env.reset() after the stage boundary. For
    reproducibility, record both the planned boundary and actual call step.
    """

    def __init__(self, stages: list[tuple[int, int]], out: Path) -> None:
        super().__init__()
        self.stages = stages
        self.out = out
        self.active = -1
        self.transitions: list[dict] = []

    def _advance(self) -> None:
        idx = max(i for i, (start, _) in enumerate(self.stages)
                  if self.num_timesteps >= start)
        if idx == self.active:
            return
        self.active = idx
        start, level = self.stages[idx]
        self.training_env.env_method("set_level_mix", level, p_current=0.6)
        item = {"actual_step": self.num_timesteps, "stage_start": start,
                "level": level, "current_level_probability": 0.6}
        self.transitions.append(item)
        (self.out / "stage_transitions.json").write_text(
            json.dumps(self.transitions, indent=2) + "\n", encoding="utf-8"
        )
        print(f"[C15 stage] step={self.num_timesteps} -> level={level}; "
              f"current=60%, earlier=40% (next episode)", flush=True)

    def _on_training_start(self) -> None:
        self._advance()

    def _on_step(self) -> bool:
        self._advance()
        return True


class CurriculumValidationCallback(BaseCallback):
    """Paired seed validation, distinct from all held-out final test ranges."""

    def __init__(self, out: Path, freq: int, episodes: int) -> None:
        super().__init__()
        self.out = out
        self.freq = freq
        self.episodes = episodes
        self.next_eval = freq
        self.best_rank: tuple | None = None
        self.headers = (
            "train_steps", "scenario", "level", "episodes", "seed_start",
            "success_rate", "collision_rate", "timeout_rate",
            "mean_dist_m", "mean_steps",
        )
        self.curve = out / "validation_curve.csv"
        with self.curve.open("x", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(self.headers)

    def _assess(self) -> None:
        import numpy as np

        all_rows = []
        for scenario, level in EVAL_LEVELS:
            env = ParkingEnv(
                level=level, reward_variant="shaped", goal_env=True,
                goal_reward="sparse", goal_speed=False, obs_steer=False,
            )
            try:
                outcomes = []
                for seed in range(EVAL_SEED_START, EVAL_SEED_START + self.episodes):
                    obs, _ = env.reset(seed=seed)
                    done = False
                    while not done:
                        action, _ = self.model.predict(obs, deterministic=True)
                        obs, reward, terminated, truncated, info = env.step(action)
                        done = bool(terminated or truncated)
                    outcomes.append(info)
            finally:
                env.close()
            success = float(np.mean([bool(i["is_success"]) for i in outcomes]))
            collision = float(np.mean([bool(i["collision"]) for i in outcomes]))
            timeout = float(np.mean([bool(i["timeout"]) for i in outcomes]))
            dist = float(np.mean([float(i["dist_err"]) for i in outcomes]))
            steps = float(np.mean([int(i["steps"]) for i in outcomes]))
            all_rows.append((self.num_timesteps, scenario, level, self.episodes,
                             EVAL_SEED_START, success, collision, timeout, dist, steps))
        with self.curve.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows(all_rows)

        # Best selection is across S1/S2/S3 (same as method B), tie break
        # is safety, distance, and then EARLIER step, all predetermined.
        mean_success = float(np.mean([x[5] for x in all_rows]))
        mean_collision = float(np.mean([x[6] for x in all_rows]))
        mean_dist = float(np.mean([x[8] for x in all_rows]))
        rank = (mean_success, -mean_collision, -mean_dist,
                -self.num_timesteps)
        print(f"[C15 val] step={self.num_timesteps} "
              f"S1/S2/S3={[round(x[5], 3) for x in all_rows]}, "
              f"mean_success={mean_success:.3f}, "
              f"mean_collision={mean_collision:.3f}", flush=True)
        if self.best_rank is None or rank > self.best_rank:
            self.best_rank = rank
            self.model.save(str(self.out / "best_model"))
            payload = {
                "purpose": "C15 model selection by C15 validation; NOT final test",
                "steps": self.num_timesteps,
                "mean_success": mean_success,
                "mean_collision": mean_collision,
                "mean_dist_m": mean_dist,
                "selection_order": [
                    "max mean success", "min mean collision",
                    "min mean distance", "earlier checkpoint"
                ],
                "validation_seeds": [EVAL_SEED_START,
                                     EVAL_SEED_START + self.episodes - 1],
                "episodes_per_level": self.episodes,
            }
            (self.out / "best_model_meta.json").write_text(
                json.dumps(payload, indent=2) + "\n", encoding="utf-8"
            )

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.freq
            self._assess()
        return True


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--run-name", required=True)
    p.add_argument("--seed", type=int, default=61)
    p.add_argument("--timesteps", type=int, default=None)
    p.add_argument("--stages", default="0:0,150000:1,500000:4")
    p.add_argument("--checkpoint-freq", type=int, default=100000)
    p.add_argument("--eval-freq", type=int, default=100000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--device", default="cpu")
    p.add_argument("--save-replay-buffer", action="store_true",
                   help="Checkpoint replay buffer too; can use substantial disk.")
    p.add_argument("--smoke", action="store_true",
                   help="352-step structural/stage check only, not performance")
    args = p.parse_args()

    if not args.graph.is_file():
        p.error(f"Missing graph: {args.graph}")
    if (args.run_name in {".", ".."} or "/" in args.run_name
            or "\\" in args.run_name or not args.run_name.strip()):
        p.error("Use a safe, non-empty --run-name")
    if args.smoke and args.timesteps is not None:
        p.error("--smoke cannot be combined with --timesteps")
    if not args.smoke and (args.timesteps is None or args.timesteps < 10000):
        p.error("Pass --timesteps >= 10000 or use --smoke")

    total = 352 if args.smoke else args.timesteps
    stages_raw = "0:0,120:1,240:4" if args.smoke else args.stages
    try:
        stages = parse_stages(stages_raw, total)
    except ValueError as exc:
        p.error(str(exc))
    if not 1 <= args.eval_episodes <= 50:
        p.error("--eval-episodes must be between 1 and 50")
    eval_episodes = 2 if args.smoke else args.eval_episodes
    eval_freq = 176 if args.smoke else args.eval_freq
    ckpt_freq = 176 if args.smoke else args.checkpoint_freq
    if min(eval_freq, ckpt_freq) <= 0:
        p.error("Checkpoint and validation frequencies must be positive")

    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    if len(graph["nodes"]) != 256 or len(graph["edges"]) != 4043:
        p.error("Expected 256 nodes and 4043 directed edges")
    metadata = environment_metadata()
    graph_digest = graph_sha256(args.graph)
    run = OUT_ROOT / args.run_name
    if run.exists():
        p.error(f"Run directory already exists (no overwrites): {run}")
    run.mkdir(parents=True)
    source_hashes = {str(path.relative_to(REPO)): graph_sha256(path)
                     for path in CODE_FILES}
    protocol = {
        "method": "C SAC+HER",
        "actor": "graph",
        "experiment": "C15 staged curriculum",
        "graph_path": str(args.graph.resolve()),
        "graph_sha256": graph_digest,
        "seed": args.seed,
        "stages": [{"start": a, "level": b} for a, b in stages],
        "stage_mix_current_probability": 0.6,
        "total_timesteps": total,
        "checkpoint_freq": ckpt_freq,
        "eval_freq": eval_freq,
        "eval_episodes_per_level": eval_episodes,
        "eval_seed_start": EVAL_SEED_START,
        "env_metadata": metadata,
        "source_sha256": source_hashes,
        "hyperparameters": {
            "learning_rate": 3e-4, "gamma": 0.98, "tau": 0.02,
            "batch_size": 32 if args.smoke else 256,
            "buffer_size": 5000 if args.smoke else 1000000,
            "learning_starts": 320 if args.smoke else 2000,
            "n_sampled_goal": 4, "goal_selection_strategy": "future",
            "train_freq": 1, "gradient_steps": 1, "graph_steps": 3,
            "goal_env": True, "goal_reward": "sparse", "goal_speed": False,
            "obs_steer": False, "reward_variant": "shaped (ignored in goal mode)",
        },
        "smoke_test": args.smoke,
        "save_replay_buffer_checkpoints": args.save_replay_buffer,
        "purpose": "C15 exploratory curriculum; final test not opened",
    }
    (run / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (run / "checkpoints").mkdir()

    def make_env() -> ParkingEnv:
        return ParkingEnv(
            level=0, reward_variant="shaped", goal_env=True,
            goal_reward="sparse", goal_speed=False, obs_steer=False,
        )

    env = make_vec_env(make_env, n_envs=1, seed=args.seed)
    started = time.monotonic()
    try:
        model = SAC(
            ConnectomeSACPolicy, env,
            replay_buffer_class=HerReplayBuffer,
            replay_buffer_kwargs=dict(
                n_sampled_goal=4, goal_selection_strategy="future",
            ),
            learning_starts=320 if args.smoke else 2000,
            batch_size=32 if args.smoke else 256,
            buffer_size=5000 if args.smoke else 1000000,
            gamma=0.98, tau=0.02, learning_rate=3e-4,
            train_freq=1, gradient_steps=1,
            policy_kwargs=dict(
                graph=graph, graph_steps=3, net_arch=[256, 256],
                features_extractor_class=GoalRelExtractor,
                share_features_extractor=False,
            ),
            seed=args.seed, device=args.device, verbose=1,
        )
        callbacks = CallbackList([
            CurriculumStageCallback(stages, run),
            CurriculumValidationCallback(run, eval_freq, eval_episodes),
            CheckpointCallback(
                save_freq=ckpt_freq, save_path=str(run / "checkpoints"),
                name_prefix="model",
                save_replay_buffer=args.save_replay_buffer,
            ),
        ])
        print(f"C15 start: seed={args.seed} total_steps={total} "
              f"stages={stages} source={metadata['env_version']}/{metadata['reward_version']}",
              flush=True)
        model.learn(total_timesteps=total, callback=callbacks)
        if args.smoke and getattr(model, "_n_updates", 0) <= 0:
            raise RuntimeError("C15 smoke finished without any SAC updates")
        model.save(str(run / "model"))
        config = dict(
            method="C SAC+HER", actor="graph", experiment="C15 curriculum",
            graph_path=str(args.graph.resolve()), graph_sha256=graph_digest,
            goal_env=True, goal_reward="sparse",
            actual_timesteps=model.num_timesteps, train_timesteps=model.num_timesteps,
            requested_timesteps=total, seed=args.seed,
            smoke_test=args.smoke, stages=stages,
            gradient_updates=getattr(model, "_n_updates", None),
            environment_metadata=metadata,
            source_sha256=source_hashes,
        )
        (run / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"C15 done: {run / 'model.zip'}; "
              f"updates={getattr(model, '_n_updates', None)}; "
              f"elapsed_minutes={(time.monotonic()-started)/60:.2f}", flush=True)
        print(f"Validation curve: {run / 'validation_curve.csv'}")
        print(f"Best model: {run / 'best_model.zip'}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
