"""Build report-ready C13 pilot plots from the four paired S1 checkpoint diagnostics.

This is a descriptive, SINGLE TRAINING SEED pilot; figures are not final tests.
First run evaluate_c_sac_her.py with --checkpoint 50000 and 100000 for
both FlyWire and Random g101, with identical --seed-start and --episodes.

Example (repo root):
  python "C Konektom RL/c13_plot_pilot.py" --seed-start 901200 --episodes 20
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "output" / "c13_diagnostics"
RUNS = {
    "FlyWire": "c13_pilot_flywire_s61_100k",
    "Random g101": "c13_pilot_random_g101_s61_100k",
}
STEPS = (50000, 100000)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed-start", type=int, default=901200)
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--scenario", choices=("S1", "S2", "S3"), default="S1")
    args = p.parse_args()
    if not 901000 <= args.seed_start <= 999999 or not 1 <= args.episodes <= 50:
        p.error("Only up to 50 diagnostic episodes with seeds 901000..999999")
    if args.seed_start + args.episodes > 1_000_000:
        p.error("Diagnostic seeds exceed allowed range")

    rows = []
    all_hashes = set()
    for topology, run in RUNS.items():
        for step in STEPS:
            name = (
                f"{run}_ckpt{step}_{args.scenario}_seed{args.seed_start}"
                f"_n{args.episodes}_summary.json"
            )
            path = SOURCE / name
            if not path.is_file():
                p.error(f"Missing evaluation summary: {path}\n"
                        f"Run evaluate_c_sac_her.py --run-name {run} "
                        f"--checkpoint {step} --scenario {args.scenario} "
                        f"--seed-start {args.seed_start} --episodes {args.episodes}")
            data = json.loads(path.read_text(encoding="utf-8"))
            if (
                data.get("purpose") != "C13 technical/behavior diagnostic only; NOT validation or final test"
                or data.get("smoke_model") is not False
                or data.get("run_name") != run
                or data.get("checkpoint") != str(step)
                or data.get("checkpoint_steps") != step
                or data.get("train_seed") != 61
                or data.get("episodes") != args.episodes
                or data.get("seed_start") != args.seed_start
                or data.get("scenario") != args.scenario
            ):
                raise RuntimeError(f"Inconsistent experiment metadata: {path}")
            all_hashes.add(data["environment_sha256"])
            rows.append({
                "topology": topology,
                "checkpoint_steps": step,
                "episodes": args.episodes,
                "seed_start": args.seed_start,
                "scenario": args.scenario,
                "success_pct": round(100 * float(data["success_rate"]), 4),
                "collision_pct": round(100 * float(data["collision_rate"]), 4),
                "timeout_pct": round(100 * float(data["timeout_rate"]), 4),
                "mean_steps": float(data["mean_steps"]),
                "mean_final_dist_m": float(data["mean_final_dist_m"]),
                "mean_final_angle_deg": float(data["mean_final_angle_deg"]),
                "mean_return": float(data["mean_return"]),
                "model_sha256": data["model_sha256"],
                "environment_sha256": data["environment_sha256"],
            })
    if len(all_hashes) != 1:
        raise RuntimeError("The four models were evaluated with different environments")

    out = SOURCE / f"pilot_{args.scenario}_seed{args.seed_start}_n{args.episodes}"
    if out.exists():
        p.error(f"Refusing to overwrite existing output: {out}")
    out.mkdir(parents=True)

    csv_path = out / "checkpoint_learning_summary.csv"
    with csv_path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for key, ylabel, filename, lim in (
        ("success_pct", "S1 success rate (%)" if args.scenario == "S1" else f"{args.scenario} success rate (%)",
         "checkpoint_success.png", (0, 105)),
        ("mean_final_dist_m", "Mean final position error (m)",
         "checkpoint_distance.png", None),
    ):
        fig, ax = plt.subplots(figsize=(8.4, 5.0))
        for topology in RUNS:
            subset = sorted((r for r in rows if r["topology"] == topology),
                            key=lambda x: x["checkpoint_steps"])
            ax.plot(
                [r["checkpoint_steps"] / 1000 for r in subset],
                [r[key] for r in subset],
                marker="o", linewidth=2, label=topology,
            )
            for r in subset:
                ax.annotate(
                    f'{r[key]:.1f}', (r["checkpoint_steps"] / 1000, r[key]),
                    xytext=(4, 7), textcoords="offset points", fontsize=9,
                )
        ax.set_xticks([50, 100], ["50k", "100k"])
        ax.set_xlabel("SAC+HER environment steps")
        ax.set_ylabel(ylabel)
        if lim is not None:
            ax.set_ylim(*lim)
        ax.grid(alpha=0.25)
        ax.legend()
        ax.set_title(f"C13 diagnostic pilot — {args.scenario}, training seed 61 (n={args.episodes} episodes)")
        fig.text(
            0.5, 0.01,
            "Single training seed; fixed diagnostic seeds. NOT independent final test.",
            ha="center", fontsize=9,
        )
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(out / filename, dpi=170)
        plt.close(fig)

    print(f"CSV: {csv_path}")
    print(f"Success plot: {out / 'checkpoint_success.png'}")
    print(f"Distance plot: {out / 'checkpoint_distance.png'}")
    for r in rows:
        print(f"{r['topology']} {r['checkpoint_steps']//1000}k "
              f"success={r['success_pct']:.1f}% "
              f"collision={r['collision_pct']:.1f}% "
              f"mean_dist={r['mean_final_dist_m']:.3f}m "
              f"mean_steps={r['mean_steps']:.1f}")
    print("Warning: one train seed and one Random graph; no topology advantage established.")


if __name__ == "__main__":
    main()
