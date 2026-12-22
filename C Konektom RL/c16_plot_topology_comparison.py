"""FlyWire ile derece-korunarak yeniden bağlanan Random g103'ü gerçek JSON'dan çiz.

Bu bir SIMULASYON/EGITIM DEĞİLDİR. İki ağın gerçek kayıtlarından 28
aynı nöron seçer; ilgili bağlantıları iki panelde gösterir. Görünen
28 nöronun alt grafındaki derece ve bağlantı sayısının aynı olacağı
iddia edilmez; korunma özelliği TAM 256 nöronluk ağ için geçerlidir.

Çalıştırma (repo kökü, C ortamı açık):
    python "C Konektom RL/c16_plot_topology_comparison.py"

Çıktı:
    C Konektom RL/output/c16_videos/gercek_flywire_random_g103_topoloji.png
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
REAL = ROOT / "output" / "flywire_graph.json"
RANDOM = ROOT / "output" / "random_controls" / "graph_s103.json"
DEFAULT_OUTPUT = ROOT / "output" / "c16_videos" / "gercek_flywire_random_g103_topoloji.png"


def load_graph(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Graf dosyası bulunamadı: {path}")
    graph = json.loads(path.read_text(encoding="utf-8"))
    if len(graph["nodes"]) != 256 or len(graph["edges"]) != 4043:
        raise ValueError(f"Beklenen 256 nöron / 4043 kenar değil: {path}")
    return graph


def verify_pair(real: dict, random: dict) -> tuple[int, int]:
    if real["nodes"] != random["nodes"]:
        raise ValueError("Nöron listeleri farklı")
    for key in ("pre", "post"):
        if Counter(e[key] for e in real["edges"]) != Counter(e[key] for e in random["edges"]):
            raise ValueError(f"Nöronların {key} dereceleri korunmamış")
    # Yeniden bağlanan bir kenarın sinaps işareti ve gücü kaynak nöronla kalır.
    fields = lambda g: Counter(
        (e["pre"], e["sign"], e["synapses"]) for e in g["edges"]
    )
    if fields(real) != fields(random):
        raise ValueError("Kaynak-bazlı sinaps işaret/güç dağılımı korunmamış")
    a = {(e["pre"], e["post"]) for e in real["edges"]}
    b = {(e["pre"], e["post"]) for e in random["edges"]}
    if len(a) != 4043 or len(b) != 4043:
        raise ValueError("Çoklu kenar veya çift kayıt bulundu")
    if a == b:
        raise ValueError("Random kontrol, gerçek graf ile aynı")
    return len(a & b), len(a - b)


def subset(real: dict, random: dict, n: int = 28) -> list[int]:
    n_nodes = len(real["nodes"])
    degree = np.zeros(n_nodes)
    for edge in real["edges"]:
        degree[int(edge["pre"])] += 1
        degree[int(edge["post"])] += 1
    chosen = set(np.argsort(-degree)[:6].tolist())

    edges_a = [(int(e["pre"]), int(e["post"])) for e in real["edges"]]
    edges_b = [(int(e["pre"]), int(e["post"])) for e in random["edges"]]
    # Greedy: both diagrams show enough real connectivity.
    while len(chosen) < n:
        best = None
        best_score = float("-inf")
        for candidate in range(n_nodes):
            if candidate in chosen:
                continue
            inc_a = sum(
                int((u == candidate and v in chosen) or
                    (v == candidate and u in chosen))
                for u, v in edges_a
            )
            inc_b = sum(
                int((u == candidate and v in chosen) or
                    (v == candidate and u in chosen))
                for u, v in edges_b
            )
            motor = 1 if real["nodes"][candidate].get("role", "other") != "other" else 0
            score = inc_a + inc_b + 0.5 * min(inc_a, inc_b) + 0.015 * degree[candidate] + motor * 1.0
            if score > best_score:
                best_score, best = score, candidate
        assert best is not None
        chosen.add(best)
    return sorted(chosen, key=lambda i: -degree[i])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--nodes", type=int, default=28)
    args = parser.parse_args()
    if not 16 <= args.nodes <= 36:
        parser.error("--nodes 16..36 arasında olmalı")
    real, random = load_graph(REAL), load_graph(RANDOM)
    shared, changed = verify_pair(real, random)
    picked = subset(real, random, n=args.nodes)
    picked_set = set(picked)

    # Both graphs use exactly the SAME locations for the SAME selected neurons.
    golden = (1 + np.sqrt(5)) / 2
    positions = {}
    for i, node_id in enumerate(picked):
        angle = (2 * np.pi * i / golden + 0.22)
        radius = 0.15 + 0.82 * np.sqrt((i + 0.5) / len(picked))
        positions[node_id] = (radius * np.cos(angle), radius * np.sin(angle))
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 7.4), facecolor="#FFFFFF")
    plt.rcParams["font.family"] = "DejaVu Sans"

    def draw(ax, graph: dict, title: str, caption: str, panel_color: str) -> int:
        ax.set_facecolor("#F5F9FD")
        ax.set_aspect("equal")
        ax.set_xlim(-1.16, 1.16)
        ax.set_ylim(-1.15, 1.18)
        ax.axis("off")
        ax.set_title(title, fontsize=17, fontweight="bold", color=panel_color, pad=20)
        subedges = [
            e for e in graph["edges"]
            if int(e["pre"]) in picked_set and int(e["post"]) in picked_set
        ]
        for edge in subedges:
            u, v = int(edge["pre"]), int(edge["post"])
            x1, y1 = positions[u]
            x2, y2 = positions[v]
            # Pull ends back from nodes, avoid occluding arrowheads.
            dx, dy = x2 - x1, y2 - y1
            norm = max(float(np.hypot(dx, dy)), 1e-6)
            shrink = 0.045
            a = (x1 + shrink * dx / norm, y1 + shrink * dy / norm)
            b = (x2 - shrink * dx / norm, y2 - shrink * dy / norm)
            color = "#2B83BA" if edge.get("sign", 1) > 0 else "#D16A54"
            weight = min(1.8, 0.45 + np.log1p(float(edge.get("synapses", 1))) / 5)
            ax.add_patch(FancyArrowPatch(
                a, b, arrowstyle="-|>", mutation_scale=5.5,
                lw=weight, alpha=0.31, color=color, zorder=1,
                connectionstyle="arc3,rad=0.055"
            ))
        is_motor = np.array([
            graph["nodes"][u].get("role", "other") != "other" for u in picked
        ])
        x = np.array([positions[u][0] for u in picked])
        y = np.array([positions[u][1] for u in picked])
        ax.scatter(x[~is_motor], y[~is_motor], s=87, c="#5AA6CC",
                   edgecolors="white", linewidths=0.9, zorder=3)
        ax.scatter(x[is_motor], y[is_motor], s=130, c="#E5A13B",
                   edgecolors="#FFFFFF", linewidths=1.1, zorder=4)
        ax.text(0, -1.15, f"{caption}  •  Görünen bağlantı: {len(subedges)}",
                va="bottom", ha="center", fontsize=10.7, color="#354D63")
        return len(subedges)

    ea = draw(axes[0], real, "FlyWire • gerçek biyolojik topoloji",
              f"{len(picked)} aynı nöron", "#174A70")
    eb = draw(axes[1], random, "Random g103 • yeniden bağlanmış topoloji",
              f"{len(picked)} aynı nöron", "#8D5D23")
    fig.suptitle("AYNI NÖRONLAR, FARKLI BAĞLANTI DÜZENİ",
                 fontsize=23, fontweight="bold", color="#173452", y=0.984)
    fig.text(0.5, 0.917,
             f"TAM AĞ: 256 nöron · 4.043 yönlü bağlantı · "
             f"Her nöronun giriş/çıkış derecesi korunur · {changed} yönlü bağlantı farklı",
             ha="center", color="#41566B", fontsize=12)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#5AA6CC",
               markersize=9, label="Diğer nöron"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#E5A13B",
               markersize=9, label="Motor devre nöronu"),
        Line2D([0], [0], color="#2B83BA", lw=2, label="Uyarıcı bağlantı"),
        Line2D([0], [0], color="#D16A54", lw=2, label="Baskılayıcı bağlantı"),
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center",
               bbox_to_anchor=(0.5, 0.103), frameon=False, fontsize=11)
    fig.text(0.5, 0.045,
             "Gerçek proje JSON'larından seçilmiş alt küme. "
             "Gösterilen 28 nöronun kendi iç bağlantı sayısı farklı olabilir; "
             "derece korunumu tam ağ içindir.",
             ha="center", color="#5E7080", fontsize=10)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.875, bottom=0.17, wspace=0.12)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(f"Mevcut görsel üzerine yazılmıyor: {args.output}")
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)
    print("Görsel:", args.output)
    print(f"Gerçek ağ: 256 nöron, 4043 bağlantı. Random g103 aynı derece dizisine sahip.")
    print(f"Her iki ağdaki ortak yönlü kenar: {shared}; farklı yönlü kenar: {changed}.")
    print(f"Seçilen {len(picked)} nöronun kendi içindeki kenarlar: FlyWire={ea}, Random={eb}.")


if __name__ == "__main__":
    main()
