"""A, B ve C yontemlerini AYNI senaryo/seed'lerde calistirip yan yana tek videoya yazar.

Egitim reposunun kokunden (B'nin env/ ve her_features.py dosyalarinin oldugu yer) calistirin.
Ortak repo (A ve C kodlari) --repo ile verilir. Olmayan yontemin paneli atlanir.

Ornek (3 yontem):
  python yanyana_video.py --repo C:\\...\\Makine-Ogrenmesi-Giris-Proje --b-algo sac --b-model runs\\k_sac_s0\\best_model.zip ^
      --c-model C:\\...\\c_model.zip --levels 0,1,4 --episodes 3 --out karsilastirma.mp4
Sadece A + B:   --c-model vermeyin.   Sadece A:  hicbir model vermeyin.

Her panelde ust bantta yontem adi, mesafe ve hiz; bolum bitince panel son karede durur, alt banda sonuc yazilir.
Tum paneller ayni seviye + ayni test seed'iyle baslar; en uzun bolum bitene kadar video surer."""
import argparse
import os
import sys
import zipfile
from pathlib import Path

import imageio
import numpy as np
from PIL import Image, ImageDraw

GREEN, RED, AMBER = (0, 150, 80), (200, 40, 40), (200, 140, 0)


def add_paths(repo):
    sys.path.insert(0, os.getcwd())   # B'nin env/ ve her_features.py dosyalari egitim reposunun kokunde
    repo = Path(repo)
    for p in (repo, repo / "A Yöntemi", repo / "C Konektom RL" / "src"):
        sys.path.insert(0, str(p))


def band(frame, top, bottom=None, color=(0, 0, 0)):
    im = Image.fromarray(frame)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    d.text((8, 5), top, fill=(255, 255, 255))
    if bottom:
        d.rectangle([0, im.height - 26, im.width, im.height], fill=color)
        d.text((8, im.height - 20), bottom, fill=(255, 255, 255))
    return np.array(im)


def sonuc(info):
    if info["is_success"]:
        return "BASARILI PARK", GREEN
    if info["collision"]:
        return "CARPISMA", RED
    return "ZAMAN ASIMI", AMBER


def rollout(env, predict, seed, name):
    """Bir bolum oynar, bantli kareleri ve sonucu dondurur."""
    obs, _ = env.reset(seed=seed)
    frames, done, info = [], False, {}
    while not done:
        act = predict(obs)
        obs, _, te, tr, info = env.step(act)
        done = te or tr
        frames.append(band(env.render(), f"{name}   t={info['steps']}   dist={info['dist_err']:.1f} m   v={info['speed']:.1f} m/s"))
    txt, col = sonuc(info)
    last = band(frames[-1], f"{name}   {info['steps']} adim", f"{txt}   (son mesafe {info['dist_err']:.2f} m)", col)
    return frames, last, txt


def build_players(a, levels):
    """Her yontem icin {seviye: (env, predict)} sozlugu olusturur."""
    players = []
    # --- A
    from sinek_surucu.classic.agent import ClassicAgent
    from Ortak.ortam_v3 import ParkingEnv as SharedEnv
    pa = {}
    for lv in levels:
        e = SharedEnv(level=lv, reward_variant="shaped", render_mode="rgb_array")
        ag = ClassicAgent(e)
        pa[lv] = (e, (lambda ag: lambda o: ag.predict(o, deterministic=True)[0])(ag))
    players.append(("A: Reeds-Shepp + Stanley/PID", pa))
    # --- B
    if a.b_model:
        from stable_baselines3 import SAC, PPO
        from stable_baselines3.common.env_util import make_vec_env
        from env.parking_env import ParkingEnv as TrainEnv
        goal = a.b_algo == "sac"
        if goal:
            m = SAC.load(a.b_model, env=make_vec_env(lambda: TrainEnv(level=0, goal_env=True), n_envs=1), device="cpu")
        else:
            m = PPO.load(a.b_model, device="cpu")
        pb = {lv: (TrainEnv(level=lv, goal_env=goal, render_mode="rgb_array"),
                   (lambda m: lambda o: m.predict(o, deterministic=True)[0])(m)) for lv in levels}
        players.append((f"B: {a.b_algo.upper()}" + ("+HER" if goal else ""), pb))
    # --- C  (SAC+HER veya PPO; model dosyasindan otomatik anlasilir)
    if a.c_model:
        from Ortak.ortam_v3 import ParkingEnv as SharedEnv
        with zipfile.ZipFile(a.c_model) as z:
            c_sac = "actor.optimizer.pth" in z.namelist()
        kw = dict(reward_variant="shaped")
        if c_sac:
            from stable_baselines3 import SAC
            from sac_her_policy import ConnectomeSACPolicy  # noqa: F401  (checkpoint acmak icin gerekli)
            kw.update(goal_env=True, goal_reward="sparse", goal_speed=False, obs_steer=False)
            m = SAC.load(a.c_model, env=SharedEnv(level=0, **kw), device="cpu")
        else:
            from stable_baselines3 import PPO
            from ppo_policy import FlyActorCriticPolicy  # noqa: F401
            m = PPO.load(a.c_model, device="cpu")
        pc = {lv: (SharedEnv(level=lv, render_mode="rgb_array", **kw),
                   (lambda m: lambda o: m.predict(o, deterministic=True)[0])(m)) for lv in levels}
        players.append(("C: FlyWire " + ("SAC+HER" if c_sac else "PPO"), pc))
    return players


def tile(panels, title, scale):
    h = min(p.shape[0] for p in panels)
    outs = []
    for p in panels:
        im = Image.fromarray(p)
        w = int(im.width * h / im.height)
        outs.append(np.array(im.resize((int(w * scale), int(h * scale)))))
    pad = np.full((outs[0].shape[0], 6, 3), 255, np.uint8)
    row = outs[0]
    for o in outs[1:]:
        row = np.concatenate([row, pad, o], axis=1)
    head = Image.new("RGB", (row.shape[1], 26), (20, 40, 75))
    ImageDraw.Draw(head).text((10, 7), title, fill=(255, 255, 255))
    out = np.concatenate([np.array(head), row], axis=0)
    H, W = out.shape[:2]
    return out[: H - H % 2, : W - W % 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="Makine-Ogrenmesi-Giris-Proje klasoru (A ve C kodlari)")
    ap.add_argument("--b-algo", default="sac", choices=["sac", "ppo"])
    ap.add_argument("--b-model", help="B modeli (.zip)")
    ap.add_argument("--c-model", help="C modeli (.zip, SAC+HER veya PPO)")
    ap.add_argument("--levels", default="0,1,4")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--first-seed", type=int, default=100000)
    ap.add_argument("--scale", type=float, default=0.75, help="panel olcegi (genislik buyukse kucultun)")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    add_paths(a.repo)
    levels = [int(x) for x in a.levels.split(",")]
    players = build_players(a, levels)

    video, ozet = [], []
    for lv in levels:
        for i in range(a.episodes):
            sd = a.first_seed + i
            runs = []
            for name, d in players:
                env, pred = d[lv]
                runs.append(rollout(env, pred, sd, name) + (name,))
            n = max(len(r[0]) for r in runs)
            for t in range(n):
                panels = [r[0][t] if t < len(r[0]) else r[1] for r in runs]
                video.append(tile(panels, f"Seviye {lv}   seed {sd}", a.scale))
            video += [tile([r[1] for r in runs], f"Seviye {lv}   seed {sd}", a.scale)] * (a.fps)
            ozet.append((lv, sd, [(r[3], r[2]) for r in runs]))
            print(f"seviye {lv} seed {sd}: " + " | ".join(f"{nm.split(':')[0]}={s}" for nm, s in [(r[3], r[2]) for r in runs]), flush=True)
    for _, d in players:
        for e, _ in d.values():
            e.close()
    imageio.mimsave(a.out, video, fps=a.fps, macro_block_size=1)
    print("video ->", a.out)


if __name__ == "__main__":
    main()
