"""C16: Gercek C11 PPO, C13 SAC+HER ve C15 curriculum checkpointlerinden video.

YENI EGITIM YAPMAZ. Yalnizca mevcut modelleri deterministik calistirir.
Demo tohumlari 930000..939999: C11/C13/C15 validation ve final
test tohumlarindan ayridir. Tohum taramasi model secmek icin degil,
sadece basari/carpisma/zaman-asimi davranisini GOSTERMEK icindir.
Bu videolar basari ORANI olcumu degildir.

Repo kokunden (C sanal ortami aktif):
    python "C Konektom RL/c16_training_videos.py" --preset ppo
    python "C Konektom RL/c16_training_videos.py" --preset sac
    python "C Konektom RL/c16_training_videos.py" --preset curriculum
    python "C Konektom RL/c16_training_videos.py" --preset errors
    python "C Konektom RL/c16_training_videos.py" --preset all

Gerekli: python -m pip install "imageio[ffmpeg]" pillow

Ana fikir: ayni baslangic seed'i, farkli egitim checkpointleri; hizli
basari iddiasi DEGIL, gercek tekil bolumlerin yan yana gosterimi.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(ROOT / "src"))

from Ortak.ortam_v3 import ParkingEnv  # noqa: E402
from c11_experiment_runner import check_manifest, jobs, protocol, run_dir  # noqa: E402
from c11_validate import verify_training  # noqa: E402
from experiment_metadata import environment_metadata, graph_sha256  # noqa: E402
from ppo_policy import FlyActorCriticPolicy  # noqa: F401, E402
from sac_her_policy import ConnectomeSACPolicy, GoalRelExtractor  # noqa: F401, E402

OUT_ROOT = ROOT / "output" / "c16_videos"
RUN_ROOT = ROOT / "output" / "sac_her_runs"
SCENARIOS = {"S1": 0, "S2": 1, "S3": 4}
PRESETS = ("ppo", "sac", "curriculum", "errors", "ppo_random", "all")


@dataclass(frozen=True)
class Spec:
    label: str
    family: str  # "PPO" or "SAC"
    path: Path
    checkpoint: str
    run_name: str
    kind: str  # "c11", "c13", "c15"


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_run_source(config: dict, kind: str) -> None:
    meta = environment_metadata()
    expected = config.get("environment_metadata") or {}
    for key in ("environment_sha256", "env_version", "reward_version"):
        if meta.get(key) != expected.get(key):
            raise RuntimeError(f"{kind} environment fingerprint changed: {key}")
    for relative, expected_sha in config.get("source_sha256", {}).items():
        source = REPO / relative
        if not source.is_file() or graph_sha256(source) != expected_sha:
            raise RuntimeError(f"{kind} source changed: {source}")
    graph_path = Path(config["graph_path"])
    if not graph_path.is_file() or graph_sha256(graph_path) != config["graph_sha256"]:
        raise RuntimeError(f"{kind} graph missing or changed: {graph_path}")


def ppo_spec(job_id: str, steps: int) -> Spec:
    job = next((j for j in jobs() if j["id"] == job_id), None)
    if job is None:
        raise ValueError(f"Unknown C11 PPO job: {job_id}")
    planned, _ = protocol()
    manifest = check_manifest(planned)
    verify_training(job, manifest, smoke=False)
    path = run_dir(job, smoke=False) / "checkpoints" / f"model_{steps}_steps.zip"
    return Spec(f"PPO {job_id} {steps//1000}k", "PPO", path,
                f"{steps//1000}k", job_id, "c11")


def sac_spec(run_name: str, steps: int) -> Spec:
    folder = RUN_ROOT / run_name
    config_path = folder / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    kind = "c15" if config.get("experiment") == "C15 curriculum" else "c13"
    if config.get("method") != "C SAC+HER" or config.get("actor") != "graph":
        raise RuntimeError(f"Not a C SAC+HER graph run: {folder}")
    if config.get("smoke_test"):
        raise RuntimeError(f"Smoke run cannot be used for report video: {folder}")
    verify_run_source(config, kind)
    path = folder / "checkpoints" / f"model_{steps}_steps.zip"
    return Spec(f"{kind.upper()} FlyWire {steps//1000}k", "SAC", path,
                f"{steps//1000}k", run_name, kind)


def load_all(specs: list[Spec]):
    models = []
    for spec in specs:
        if not spec.path.is_file():
            raise FileNotFoundError(
                f"Missing saved checkpoint: {spec.path}\n"
                "Training is NOT started automatically.")
        if spec.family == "SAC":
            # SB3, HerReplayBuffer ile kaydedilen SAC modelini yuklerken
            # replay buffer'i kurabilmek icin goal-conditioned env ister.
            # Bu ortam SADECE model yukleme icin kullanilir; sonrasinda
            # model.predict() kapanmis ortama ihtiyac duymaz.
            load_env = new_env(spec, "S1", False)
            try:
                model = SAC.load(str(spec.path), env=load_env, device="cpu")
            finally:
                load_env.close()
        else:
            model = PPO.load(str(spec.path), device="cpu")
        models.append(model)
        print(f"[model] {spec.label}: {spec.path}", flush=True)
    return models


def new_env(spec: Spec, scenario: str, render: bool) -> ParkingEnv:
    return ParkingEnv(
        level=SCENARIOS[scenario], reward_variant="shaped",
        goal_env=(spec.family == "SAC"),
        goal_reward="sparse", goal_speed=False, obs_steer=False,
        render_mode="rgb_array" if render else None,
        render_size=(512, 384),
    )


def status(info: dict) -> str:
    if info.get("is_success"):
        return "PARK"
    if info.get("collision"):
        return "CARPISMA"
    if info.get("timeout"):
        return "ZAMAN ASIMI"
    return "DEVAM"


def rollout_one(env: ParkingEnv, model, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    info = {}
    total = 0.0
    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        if terminated or truncated:
            break
    return {
        "status": status(info),
        "steps": int(info["steps"]),
        "distance_m": float(info["dist_err"]),
        "angle_deg": math.degrees(float(info["angle_err"])),
        "return": total,
        "success": bool(info["is_success"]),
        "collision": bool(info["collision"]),
        "timeout": bool(info["timeout"]),
    }


def scan_seed(specs: list[Spec], models, scenario: str,
              start: int, count: int, aim: str) -> tuple[int, list[dict], bool]:
    envs = [new_env(s, scenario, False) for s in specs]
    fallback = None
    try:
        for seed in range(start, start + count):
            results = [rollout_one(env, model, seed)
                       for env, model in zip(envs, models)]
            if fallback is None:
                fallback = (seed, results)
            statuses = [r["status"] for r in results]
            if aim == "improve" and statuses[0] != "PARK" and statuses[-1] == "PARK":
                return seed, results, True
            if aim == "sac":
                if (all(v == "PARK" for v in statuses)
                        and (results[-1]["distance_m"] + 0.03 < results[0]["distance_m"]
                             or results[-1]["steps"] + 3 < results[0]["steps"])):
                    return seed, results, True
            if aim == "different" and len(set(statuses)) > 1:
                return seed, results, True
            if aim in ("CARPISMA", "ZAMAN ASIMI") and statuses[-1] == aim:
                return seed, results, True
        if fallback is None:
            raise RuntimeError("No video seed scanned")
        return fallback[0], fallback[1], False
    finally:
        for env in envs:
            env.close()


def open_font(size: int):
    from PIL import ImageFont

    paths = (
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    )
    for candidate in paths:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_pair(specs: list[Spec], models, scenario: str, seed: int,
                destination: Path, fps: int) -> list[dict]:
    import imageio.v2 as imageio
    import imageio_ffmpeg  # noqa: F401
    from PIL import Image, ImageDraw

    envs = [new_env(s, scenario, True) for s in specs]
    obs = [env.reset(seed=seed)[0] for env in envs]
    done = [False] * len(envs)
    last = [{} for _ in envs]
    total_returns = [0.0] * len(envs)
    font = open_font(17)
    title_font = open_font(20)
    width = 512 * len(specs)
    height = 480
    count = 0

    def frame_image(step: int):
        board = Image.new("RGB", (width, height), (18, 28, 44))
        draw = ImageDraw.Draw(board)
        for col, (spec, env) in enumerate(zip(specs, envs)):
            x = col * 512
            board.paste(Image.fromarray(np.asarray(env.render(), dtype=np.uint8)),
                        (x, 64))
            draw.text((x + 12, 10), spec.label, fill=(255, 255, 255), font=title_font)
            label = status(last[col]) if done[col] else "DEVAM"
            color = ((115, 245, 169) if label == "PARK" else
                     (255, 147, 128) if label == "CARPISMA" else
                     (255, 212, 128) if label == "ZAMAN ASIMI" else
                     (208, 225, 248))
            draw.text((x + 12, 39),
                      f"{scenario}  seed={seed}  {label}", fill=color, font=font)
            info = last[col]
            distance = info.get("dist_err")
            extra = (f"mesafe {float(distance):.2f} m | "
                     f"aci {math.degrees(float(info['angle_err'])):.1f}° | "
                     f"adim {int(info['steps'])}"
                     if distance is not None else "Baslangic")
            draw.text((x + 12, 450), extra, fill=(229, 236, 247), font=font)
            if col:
                draw.line((x, 0, x, 480), fill=(150, 172, 199), width=2)
        return np.asarray(board)

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.with_suffix(".json").exists():
        raise FileExistsError(f"Existing video/metadata; no overwrite: {destination}")
    try:
        with imageio.get_writer(str(destination), fps=fps, codec="libx264",
                                quality=7, macro_block_size=16) as writer:
            writer.append_data(frame_image(0))
            count += 1
            for step in range(1, 601):
                for i, (env, model) in enumerate(zip(envs, models)):
                    if done[i]:
                        continue
                    action, _ = model.predict(obs[i], deterministic=True)
                    obs[i], reward, terminated, truncated, last[i] = env.step(action)
                    total_returns[i] += float(reward)
                    done[i] = bool(terminated or truncated)
                writer.append_data(frame_image(step))
                count += 1
                if all(done):
                    break
            for _ in range(fps + 2):
                writer.append_data(frame_image(count))
                count += 1
    finally:
        for env in envs:
            env.close()
    results = [{
        "label": spec.label,
        "kind": spec.kind,
        "family": spec.family,
        "run_name": spec.run_name,
        "checkpoint": spec.checkpoint,
        "model_sha256": hash_file(spec.path),
        "status": status(info),
        "steps": int(info["steps"]),
        "distance_m": float(info["dist_err"]),
        "angle_deg": math.degrees(float(info["angle_err"])),
        "return": total_returns[i],
    } for i, (spec, info) in enumerate(zip(specs, last))]
    data = {
        "purpose": "illustrative model behavior; NOT validation or independent final test",
        "scenario": scenario, "demo_seed": seed, "fps": fps,
        "frames": count, "video": str(destination),
        "description": "Same parking scenario and seed; distinct fixed checkpoints",
        "results": results,
    }
    destination.with_suffix(".json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[video] {destination} | " +
          " | ".join(f"{r['checkpoint']}: {r['status']}" for r in results),
          flush=True)
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preset", required=True, choices=PRESETS)
    ap.add_argument("--seed-start", type=int, default=930100)
    ap.add_argument("--scan-limit", type=int, default=30)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--output-dir", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    if args.seed_start < 930000 or args.seed_start + args.scan_limit > 940000:
        ap.error("Use demo seed range 930000..939999")
    if not 1 <= args.scan_limit <= 100 or not 1 <= args.fps <= 30:
        ap.error("scan-limit 1..100; fps 1..30")
    try:
        import imageio_ffmpeg  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError:
        ap.error('Please run: python -m pip install "imageio[ffmpeg]" pillow')

    tasks = []
    if args.preset in ("ppo", "all"):
        tasks.append(("01_ppo_100k_200k_300k_S1", "S1",
                      [ppo_spec("flywire_s53", n) for n in (100000, 200000, 300000)],
                      "improve"))
    if args.preset in ("sac", "all"):
        tasks.append(("02_sac_her_50k_100k_S1", "S1",
                      [sac_spec("c13_pilot_flywire_s61_100k", n)
                       for n in (50000, 100000)], "sac"))
    if args.preset in ("curriculum", "all"):
        tasks.append(("03_curriculum_50k_150k_300k_S3", "S3",
                      [sac_spec("c15_flywire_s61_pilot", n)
                       for n in (50000, 150000, 300000)], "improve"))
    if args.preset in ("errors", "all"):
        tasks.extend([
            ("04_c15_S2_zaman_asimi", "S2",
             [sac_spec("c15_flywire_s61_pilot", 300000)], "ZAMAN ASIMI"),
            ("05_c15_S3_carpisma", "S3",
             [sac_spec("c15_flywire_s61_pilot", 300000)], "CARPISMA"),
        ])
    if args.preset in ("ppo_random", "all"):
        tasks.append(("06_ppo_flywire_random_S1", "S1",
                      [ppo_spec("flywire_s53", 200000),
                       ppo_spec("random_g103_s53", 200000)], "different"))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / f"manifest_{args.preset}.csv"
    if manifest_path.exists():
        ap.error(f"Output manifest already exists (no overwrite): {manifest_path}")
    all_rows = []
    for name, scenario, specs, aim in tasks:
        destination = args.output_dir / f"{name}.mp4"
        if destination.exists() or destination.with_suffix(".json").exists():
            raise FileExistsError(f"Existing output; preserving: {destination}")
        models = load_all(specs)
        seed, scanned, target_found = scan_seed(
            specs, models, scenario, args.seed_start, args.scan_limit, aim)
        print(f"[sample] {name}: demo_seed={seed}; "
              f"desired_pattern_found={target_found}; "
              + " | ".join(f"{r['status']} {r['distance_m']:.2f}m"
                           for r in scanned), flush=True)
        rendered = render_pair(specs, models, scenario, seed, destination, args.fps)
        for record in rendered:
            all_rows.append({
                "video": destination.name, "scenario": scenario,
                "seed": seed, "desired_pattern_found": target_found,
                **record,
            })
    if all_rows:
        with manifest_path.open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        print(f"Saved demo manifest: {manifest_path}")
        print("IMPORTANT: Videos are selected examples, not estimates of success rate.")


if __name__ == "__main__":
    main()
