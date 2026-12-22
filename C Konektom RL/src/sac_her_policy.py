"""SAC+HER actor with a fixed FlyWire graph topology and biological motor readout.

B's GoalRelExtractor and SAC critic architecture are reused unchanged.
Only the SAC actor's Gaussian *mean* is replaced with a graph motor circuit.
The Gaussian log_std is a separate learned exploration head.

SB3 SAC itself applies the final tanh squash to sampled actions; unlike
the PPO policy, the graph must return UNSQUASHED Gaussian means.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn
from stable_baselines3.sac.policies import Actor, SACPolicy

REPO_ROOT = Path(__file__).resolve().parents[2]
B_FEATURES = REPO_ROOT / "B SAC HER PPO"
if not B_FEATURES.is_dir():
    raise FileNotFoundError(f"Shared B features not found: {B_FEATURES}")
sys.path.insert(0, str(B_FEATURES))
from her_features import GoalRelExtractor  # noqa: E402 - exact B extractor, not a copy

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ppo_policy import MotorInputMaskedGraph  # noqa: E402


class SACMotorGraph(MotorInputMaskedGraph):
    """Use the same motor nodes as C-PPO, without its final tanh.

    SB3's SquashedDiagGaussianDistribution squashes the action exactly once.
    The graph encoder injects observations only into non-motor neurons.
    Synapse signs and the sparse edge list stay fixed; magnitudes learn.
    """

    def motor_readout(self, state: torch.Tensor) -> torch.Tensor:
        steering = (
            state[:, self.right_ix].mean(dim=1)
            - state[:, self.left_ix].mean(dim=1)
        )
        throttle = (
            state[:, self.forward_ix].mean(dim=1)
            - state[:, self.reverse_ix].mean(dim=1)
        )
        delta = torch.stack([steering, throttle], dim=1)
        return (
            delta * self.readout_scale * self.log_readout_gain.exp()
            + self.readout_bias
        )


class ConnectomeSACActor(Actor):
    """SB3 Gaussian SAC Actor with a sparse-graph mean head."""

    def __init__(
        self, *args, graph: dict, graph_steps: int = 3, **kwargs
    ) -> None:
        if kwargs.get("use_sde", False):
            raise ValueError("C13 graph actor does not support use_sde=True")
        # The MLP is not allowed to bypass the motor-circuit action mean.
        kwargs["net_arch"] = []
        super().__init__(*args, **kwargs)
        if self.action_space.shape != (2,):
            raise ValueError("C13 motor circuit requires exactly 2 continuous actions")
        self.latent_pi = nn.Identity()
        self.mu = SACMotorGraph(
            graph=graph, observation_dim=self.features_dim, steps=graph_steps
        )
        # SAC's exploration head stays separate from the control mean; its
        # output is clamped by SB3's Actor.get_action_dist_params().
        self.log_std = nn.Linear(self.features_dim, 2)


class ConnectomeSACPolicy(SACPolicy):
    """SB3 SAC policy with graph actor and B-matched standard twin-Q critic."""

    def __init__(
        self, *args, graph: dict, graph_steps: int = 3, **kwargs
    ) -> None:
        self.connectome_graph = graph
        self.connectome_steps = graph_steps
        if graph_steps < 1:
            raise ValueError("graph_steps must be >= 1")
        kwargs.setdefault("features_extractor_class", GoalRelExtractor)
        kwargs.setdefault("net_arch", [256, 256])
        kwargs.setdefault("share_features_extractor", False)
        super().__init__(*args, **kwargs)

    def make_actor(self, features_extractor=None) -> ConnectomeSACActor:
        actor_kwargs = self._update_features_extractor(
            self.actor_kwargs, features_extractor
        )
        return ConnectomeSACActor(
            **actor_kwargs, graph=self.connectome_graph,
            graph_steps=self.connectome_steps,
        ).to(self.device)

    def _get_constructor_parameters(self) -> dict:
        data = super()._get_constructor_parameters()
        data.update(
            graph=self.connectome_graph,
            graph_steps=self.connectome_steps,
        )
        return data
