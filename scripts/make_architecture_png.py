"""Render a simple architecture diagram to docs/architecture.png."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "architecture.png"


def box(ax, xy, w, h, text, fc="#E8F1F8"):
    x, y = xy
    patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.05", linewidth=1.2, edgecolor="#1F3A5F", facecolor=fc)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8, color="#102A43")


def arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=12, linewidth=1.2, color="#334E68"))


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("Predictive Maintenance Architecture", fontsize=14, pad=12)

    box(ax, (0.3, 5.2), 2.2, 1.0, "NASA C-MAPSS\nCSV")
    box(ax, (0.3, 3.8), 2.2, 1.0, "Web scrape\nenrichment", fc="#F0F4F8")
    box(ax, (3.0, 5.2), 2.4, 1.0, "ETL\nraw→clean→features")
    box(ax, (3.0, 3.6), 2.4, 1.2, "PostgreSQL\nlayers + offline FS")
    box(ax, (5.9, 5.2), 2.3, 1.0, "Train / HPO\nnotebooks+src")
    box(ax, (5.9, 3.6), 2.3, 1.2, "Model artifacts\njoblib + versions")
    box(ax, (8.7, 5.0), 2.8, 1.2, "FastAPI\n/predict /health")
    box(ax, (8.7, 3.4), 2.8, 1.2, "Monitoring\nlatency & counts", fc="#F0F4F8")
    box(ax, (3.0, 1.5), 2.4, 1.2, "Kafka\nproducer/consumer")
    box(ax, (5.9, 1.5), 2.3, 1.2, "Redis\nonline FS")

    arrow(ax, (2.5, 5.7), (3.0, 5.7))
    arrow(ax, (4.2, 5.2), (4.2, 4.8))
    arrow(ax, (5.4, 4.2), (5.9, 4.2))
    arrow(ax, (5.4, 5.7), (5.9, 5.7))
    arrow(ax, (8.2, 5.6), (8.7, 5.6))
    arrow(ax, (7.05, 3.6), (7.05, 2.7))
    arrow(ax, (7.05, 2.7), (8.7, 4.0))
    arrow(ax, (5.4, 2.1), (5.9, 2.1))
    arrow(ax, (8.2, 2.1), (9.5, 3.4))
    arrow(ax, (10.1, 5.0), (10.1, 4.6))
    arrow(ax, (1.4, 3.8), (3.0, 4.0))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
