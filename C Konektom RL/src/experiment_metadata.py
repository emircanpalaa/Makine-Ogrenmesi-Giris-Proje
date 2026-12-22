"""Version and environment fingerprints for reproducible C-method experiments.

The shared YAML is owned by the team. This module only reads it.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
from importlib import metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
YAML_PATH = REPO_ROOT / "Ortak" / "ortak_ayarlar.yaml"
ENV_DIR = REPO_ROOT / "Ortak" / "ortam_v3"
ENV_FILES = ("parking_env.py", "rewards.py", "curriculum.py", "vehicle.py", "scene.py")


def _yaml_scalar(text: str, name: str) -> str:
    found = re.search(r"(?m)^\s*" + re.escape(name) + r":\s*([^\s#]+)", text)
    if not found:
        raise ValueError(f"Required key {name!r} missing from {YAML_PATH}")
    return found.group(1).strip("'\"")


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (FileNotFoundError, OSError, subprocess.CalledProcessError):
        return "unknown"


def _package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "unknown"


def environment_metadata(*, check_reward: bool = True) -> dict:
    """Return the actual environment fingerprint and shared team configuration.

    Record both Git SHA and a SHA-256 of the environment sources: a working tree
    can contain code changes that are not yet committed.
    """
    from Ortak.ortam_v3 import rewards

    text = YAML_PATH.read_text(encoding="utf-8")
    reward_version = _yaml_scalar(text, "reward_version")
    env_version = _yaml_scalar(text, "env_version")
    expected = {
        "r_success": float(_yaml_scalar(text, "r_success")),
        "r_collision": float(_yaml_scalar(text, "r_collision")),
        "r_time": float(_yaml_scalar(text, "r_time")),
        "w_jerk": float(_yaml_scalar(text, "w_jerk")),
    }
    actual = {
        "r_success": float(rewards.R_SUCCESS),
        "r_collision": float(rewards.R_COLLISION),
        "r_time": float(rewards.R_TIME),
        "w_jerk": float(rewards.W_JERK),
    }
    if check_reward and (expected != actual or rewards.REWARD_VERSION != reward_version):
        raise RuntimeError(
            f"Team YAML / running reward code mismatch: yaml={expected}, "
            f"code={actual}, versions={reward_version}/{rewards.REWARD_VERSION}"
        )

    digest = hashlib.sha256()
    for name in ENV_FILES:
        path = ENV_DIR / name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")

    return {
        "env_version": env_version,
        "reward_version": str(rewards.REWARD_VERSION),
        "reward_parameters": actual,
        "environment_sha256": digest.hexdigest(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
        "python_version": sys.version.split()[0],
        "sb3_version": _package_version("stable-baselines3"),
        "gymnasium_version": _package_version("gymnasium"),
        "torch_version": _package_version("torch"),
    }


def graph_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
