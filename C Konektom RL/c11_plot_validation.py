"""Plot C11 validation learning curves, grouped by graph topology.

Only validation summaries are read. The final-test data is never accessed.
Run from repository root:
  python "C Konektom RL/c11_plot_validation.py"

Requires all 36 checkpoint evaluations (12 runs x 3 checkpoints).
Outputs an aggregate CSV and PNG under output/c11_v1/validation/.
"""
from __future__ import annotations

import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from c11_experiment_runner import PROTOCOL_DIR, check_manifest, jobs, protocol
from c11_validate import STEPS, paths_for, read_json

VALIDATION_DIR = PROTOCOL_DIR / "validation"


def main():
    planned, _ = protocol()
    manifest = check_manifest(planned)
    grouped = defaultdict(list)
    for job in jobs():
        label = "FlyWire" if job["kind"] == "flywire" else f"Random g{job['graph_seed']}"
        for steps in STEPS:
            episodes_path, summary_path = paths_for(job, smoke=False, steps=steps)
            if not summary_path.is_file() or not episodes_path.is_file():
                raise RuntimeError(
                    f"Missing validation {job['id']} at {steps} steps. "
                    "Run c11_validate.py validate --all first."
                )
            row = read_json(summary_path)
            if (row["protocol_sha256"] != manifest["fingerprint_sha256"]
                    or row["checkpoint_steps"] != steps
                    or row["job"] != job["id"]
                    or row["episodes"] != 100
                    or row["seed_start"] != 300000):
                raise RuntimeError(f"Invalid validation summary: {summary_path}")
            grouped[(label, steps)].append(float(row["success_rate"]))

    records = []
    for label in ("FlyWire", "Random g101", "Random g102", "Random g103"):
        for steps in STEPS:
            values = grouped[(label, steps)]
            if len(values) != 3:
                raise RuntimeError(f"Expected three RL seeds for {label}, steps={steps}")
            records.append({
                "topology": label,
                "checkpoint_steps": steps,
                "n_train_seeds": len(values),
                "mean_success_rate": statistics.mean(values),
                "std_success_rate": statistics.stdev(values),
                "min_success_rate": min(values),
                "max_success_rate": max(values),
                "protocol_sha256": manifest["fingerprint_sha256"],
            })

    csv_path = VALIDATION_DIR / "topology_learning_curves.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    fig, ax = plt.subplots(figsize=(9, 5))
    for label in ("FlyWire", "Random g101", "Random g102", "Random g103"):
        selected = [r for r in records if r["topology"] == label]
        x = [r["checkpoint_steps"] / 1000 for r in selected]
        mean = [100 * r["mean_success_rate"] for r in selected]
        sd = [100 * r["std_success_rate"] for r in selected]
        line, = ax.plot(x, mean, marker="o", label=f"{label} (n=3 train seeds)")
        color = line.get_color()
        ax.fill_between(
            x, [max(0, a - b) for a, b in zip(mean, sd)],
            [min(100, a + b) for a, b in zip(mean, sd)],
            alpha=0.15, color=color,
        )
    ax.set_xlabel("PPO environment steps (thousands)")
    ax.set_ylabel("S1 validation success (%)")
    ax.set_title("C11: topology-specific learning curves (validation only)")
    ax.set_xticks([100, 200, 300])
    ax.set_ylim(0, 100)
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    png_path = VALIDATION_DIR / "topology_learning_curves.png"
    fig.savefig(png_path, dpi=180)
    plt.close(fig)
    print(f"Saved aggregate CSV: {csv_path}")
    print(f"Saved learning-curve figure: {png_path}")
    print("Note: Random graph seeds and PPO training seeds are separate sources of variation.")


if __name__ == "__main__":
    main()
