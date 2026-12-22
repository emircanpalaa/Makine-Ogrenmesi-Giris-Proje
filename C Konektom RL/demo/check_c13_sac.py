"""C13 policy structural tests; do not run any parking training.

From repository root:
  python "C Konektom RL/demo/check_c13_sac.py"

Verify HER goal dictionary, identical B feature extractor, FlyWire/Random
graph means, SAC Gaussian log_std, trainable synapse gradients, model save/load,
and standard MLP comparator.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT / "src"))

from stable_baselines3 import SAC, HerReplayBuffer
from Ortak.ortam_v3 import ParkingEnv
from sac_her_policy import ConnectomeSACPolicy, GoalRelExtractor, SACMotorGraph


def make_model(env, *, graph=None):
    kwargs = {
        "net_arch": [256, 256],
        "features_extractor_class": GoalRelExtractor,
        "share_features_extractor": False,
    }
    if graph is not None:
        kwargs.update(graph=graph, graph_steps=3)
    return SAC(
        ConnectomeSACPolicy if graph is not None else "MultiInputPolicy",
        env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        learning_starts=320,
        batch_size=32,
        buffer_size=5000,
        gamma=0.98,
        tau=0.02,
        learning_rate=3e-4,
        train_freq=1,
        gradient_steps=1,
        policy_kwargs=kwargs,
        seed=61,
        device="cpu",
        verbose=0,
    )


def run_check(name: str, graph_path: Path | None) -> None:
    env = ParkingEnv(level=0, goal_env=True, goal_reward="sparse", goal_speed=False)
    try:
        obs, _ = env.reset(seed=900700)
        assert set(obs) == {"observation", "achieved_goal", "desired_goal"}
        assert obs["observation"].shape == (19,)
        graph = None
        if graph_path is not None:
            graph = json.loads(graph_path.read_text(encoding="utf-8"))
        model = make_model(env, graph=graph)
        actor = model.policy.actor
        assert isinstance(actor.features_extractor, GoalRelExtractor)
        if graph is not None:
            assert isinstance(actor.mu, SACMotorGraph)
            assert actor.mu.n == 256 and actor.mu.pre.numel() == 4043
            assert actor.mu.sensory_mask.sum().item() == 246
            assert actor.mu.input_layer.in_features == 33
            assert "raw_magnitude" in dict(actor.mu.named_parameters())
            saved_sign = actor.mu.sign.clone()
            saved_pre = actor.mu.pre.clone()
            saved_post = actor.mu.post.clone()
        assert actor.log_std.out_features == 2
        batch = {k: torch.as_tensor(v, dtype=torch.float32).unsqueeze(0)
                 for k, v in obs.items()}
        latent, log_std, _ = actor.get_action_dist_params(batch)
        actions, logp = actor.action_log_prob(batch)
        assert latent.shape == log_std.shape == actions.shape == (1, 2)
        assert logp.shape == (1,)
        assert torch.isfinite(latent).all() and torch.isfinite(log_std).all()
        assert torch.isfinite(actions).all() and torch.isfinite(logp).all()
        loss = latent.square().sum() + logp.square().mean()
        model.policy.actor.optimizer.zero_grad()
        loss.backward()
        if graph is not None:
            edge_grad = actor.mu.raw_magnitude.grad
            assert edge_grad is not None and torch.isfinite(edge_grad).all()
            assert edge_grad.abs().sum() > 0, "Synaptic magnitudes are not trainable"
            assert actor.mu.input_layer.weight.grad is not None
            assert actor.mu.input_layer.weight.grad.abs().sum() > 0
            assert torch.equal(actor.mu.sign, saved_sign)
            assert torch.equal(actor.mu.pre, saved_pre)
            assert torch.equal(actor.mu.post, saved_post)
            assert actor.mu.motor_readout(torch.zeros((1, 256))).shape == (1, 2)
        assert actor.log_std.weight.grad is not None
        assert torch.isfinite(actor.log_std.weight.grad).all()

        pred, _ = model.predict(obs, deterministic=True)
        assert np.asarray(pred).shape == (2,)
        assert np.isfinite(pred).all()
        assert np.max(np.abs(pred)) <= 1

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model"
            model.save(path)
            loaded = SAC.load(str(path) + ".zip", env=env, device="cpu")
            new_pred, _ = loaded.predict(obs, deterministic=True)
            assert np.allclose(pred, new_pred, atol=1e-6)
        print(
            f"PASS {name}: HER dictionary, 33D B features, SAC 2D Gaussian, "
            f"gradients, actor/critic, checkpoint reload",
            flush=True,
        )
    finally:
        env.close()


if __name__ == "__main__":
    run_check("FlyWire SAC+HER", ROOT / "output" / "flywire_graph.json")
    run_check("Random SAC+HER", ROOT / "output" / "flywire_random_control.json")
    run_check("MLP SAC+HER comparator", None)
    print("PASS: C13 policy structural checks finished; no learning outcome implied.")
