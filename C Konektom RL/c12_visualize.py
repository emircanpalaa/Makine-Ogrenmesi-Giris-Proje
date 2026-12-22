"""Render a trained C11 FlyWire/Random PPO checkpoint to an MP4 video.

Uses the EXISTING shared ParkingEnv scene and does not modify training,
C11 protocol, model weights, validation selection, or independent test seeds.

From repository root (C virtualenv active):
  python "C Konektom RL/c12_visualize.py" \
    --job flywire_s53 --steps 200000 --scenario S1 --seed 900500

For MP4 support:
  python -m pip install 'imageio[ffmpeg]'

This is DEMO ONLY. Diagnostic/demo seeds must be 900500..999999;
do not use C11 validation seeds (300000+) or final test seeds (400000+).
"""
from __future__ import annotations

import argparse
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
from c11_experiment_runner import check_manifest, jobs, protocol, run_dir
from c11_validate import digest, verify_training
from experiment_metadata import environment_metadata
from ppo_policy import FlyActorCriticPolicy  # noqa: F401 - required to load PPO checkpoint

VIDEO_ROOT = ROOT / "output" / "c12_videos"
SCENARIO_LEVEL = {"S1": 0, "S2": 1, "S3": 4, "S5-S2": 1, "S5-S3": 4}


def annotate(rgb: np.ndarray, *, job: str, scenario: str, seed: int,
             step: int, info: dict, finished: bool) -> np.ndarray:
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), "RGB")
    w, h = image.size
    result = Image.new("RGB", (w, h + 64), (19, 24, 32))
    result.paste(image, (0, 64))
    draw = ImageDraw.Draw(result)
    font = ImageFont.load_default()
    heading = f"C-PPO: {job}   {scenario}   seed={seed}   step={step}"
    distance = info.get("dist_err")
    angle = info.get("angle_err")
    speed = info.get("speed", 0.0)
    state = ("PARK SUCCESS" if info.get("is_success") else
             "COLLISION" if info.get("collision") else
             "TIMEOUT" if info.get("timeout") else "running")
    status = (
        f"dist={float(distance):.2f}m   angle={math.degrees(float(angle)):.1f}deg"
        f"   speed={float(speed):.2f}m/s   {state}"
        if distance is not None and angle is not None else f"status={state}"
    )
    draw.text((12, 8), heading, font=font, fill=(255, 255, 255))
    draw.text((12, 35), status, font=font,
              fill=(98, 221, 155) if finished and info.get("is_success") else
                   (255, 191, 124) if finished else (214, 225, 240))
    return np.asarray(result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="e.g. flywire_s53, random_g103_s53")
    parser.add_argument("--steps", type=int, required=True,
                        choices=(100000, 200000, 300000))
    parser.add_argument("--scenario", choices=SCENARIO_LEVEL, default="S1")
    parser.add_argument("--seed", type=int, default=900500)
    parser.add_argument("--obs-noise-std", type=float, default=0.0)
    parser.add_argument("--pos-noise-std", type=float, default=0.0)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if not 900500 <= args.seed <= 999999:
        parser.error("Demo seed must be 900500..999999 (separate from validation/test)")
    if args.fps < 1 or args.fps > 60:
        parser.error("--fps must be between 1 and 60")
    if args.obs_noise_std < 0 or args.pos_noise_std < 0:
        parser.error("Noise standard deviation cannot be negative")
    is_s5 = args.scenario.startswith("S5")
    if is_s5 and args.obs_noise_std == 0 and args.pos_noise_std == 0:
        parser.error("S5 requires --obs-noise-std and/or --pos-noise-std > 0")
    if not is_s5 and (args.obs_noise_std != 0 or args.pos_noise_std != 0):
        parser.error("Noise settings are reserved for S5 scenarios")

    selected = next((j for j in jobs() if j["id"] == args.job), None)
    if selected is None:
        parser.error(f"Unknown --job: {args.job!r}")
    planned, _ = protocol()
    manifest = check_manifest(planned)
    verify_training(selected, manifest, smoke=False)
    model_path = run_dir(selected, smoke=False) / "checkpoints" / f"model_{args.steps}_steps.zip"
    if not model_path.is_file():
        parser.error(f"Missing checkpoint: {model_path}")

    output = args.output or VIDEO_ROOT / (
        f"{args.job}_{args.steps}_{args.scenario}_seed{args.seed}.mp4"
    )
    summary_path = output.with_suffix(".json")
    if output.exists() or summary_path.exists():
        parser.error(f"Output already exists, will not overwrite: {output} / {summary_path}")

    try:
        import imageio.v2 as imageio
        import imageio_ffmpeg  # noqa: F401 - required imageio MP4 backend
        from PIL import Image  # noqa: F401
    except ImportError as exc:
        parser.error("MP4 dependencies unavailable. Run: python -m pip install 'imageio[ffmpeg]'")

    metadata = environment_metadata()
    if metadata["environment_sha256"] != manifest["fingerprint"]["environment_sha256"]:
        raise RuntimeError("Environment source changed since C11 training")

    model = PPO.load(str(model_path), device="cpu")
    env = ParkingEnv(
        level=SCENARIO_LEVEL[args.scenario],
        reward_variant="shaped",
        render_mode="rgb_array",
        render_size=(640, 480),
        obs_noise_std=args.obs_noise_std,
        pos_noise_std=args.pos_noise_std,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    total_return = 0.0
    final_info: dict = {}
    frames = 0
    try:
        obs, _ = env.reset(seed=args.seed)
        initial_distance, initial_angle = env._goal_errors()
        initial = {"dist_err": initial_distance, "angle_err": abs(initial_angle), "speed": 0.0}
        with imageio.get_writer(str(output), fps=args.fps, codec="libx264",
                                macro_block_size=16) as writer:
            writer.append_data(annotate(env.render(), job=args.job,
                                        scenario=args.scenario, seed=args.seed,
                                        step=0, info=initial, finished=False))
            frames += 1
            while True:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, final_info = env.step(action)
                total_return += float(reward)
                done = bool(terminated or truncated)
                writer.append_data(annotate(env.render(), job=args.job,
                                            scenario=args.scenario, seed=args.seed,
                                            step=env.steps, info=final_info, finished=done))
                frames += 1
                if done:
                    break
            # Keep final scene on screen briefly.
            last = annotate(env.render(), job=args.job, scenario=args.scenario,
                            seed=args.seed, step=env.steps,
                            info=final_info, finished=True)
            for _ in range(args.fps):
                writer.append_data(last)
                frames += 1
    finally:
        env.close()

    result = {
        "purpose": "illustrative C-method video, not an independent final test",
        "job": args.job,
        "checkpoint_steps": args.steps,
        "model_sha256": digest(model_path),
        "protocol_sha256": manifest["fingerprint_sha256"],
        "environment_sha256": metadata["environment_sha256"],
        "reward_version": metadata["reward_version"],
        "env_version": metadata["env_version"],
        "scenario": args.scenario,
        "level": SCENARIO_LEVEL[args.scenario],
        "demo_seed": args.seed,
        "obs_noise_std": args.obs_noise_std,
        "pos_noise_std": args.pos_noise_std,
        "success": bool(final_info.get("is_success", False)),
        "collision": bool(final_info.get("collision", False)),
        "timeout": bool(final_info.get("timeout", False)),
        "steps": int(final_info.get("steps", 0)),
        "final_distance_m": float(final_info.get("dist_err", float("nan"))),
        "final_angle_deg": math.degrees(float(final_info.get("angle_err", float("nan")))),
        "return": total_return,
        "fps": args.fps,
        "frames": frames,
        "video": str(output),
    }
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"Saved video: {output}")
    print(f"Saved metadata: {summary_path}")
    print(f"Result: success={result['success']}, collision={result['collision']}, "
          f"timeout={result['timeout']}, steps={result['steps']}, "
          f"distance={result['final_distance_m']:.3f}m")


if __name__ == "__main__":
    main()
