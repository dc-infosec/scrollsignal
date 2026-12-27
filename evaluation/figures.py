"""Redraw the comparison and all nine panels using the frozen study outputs."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from scrollsignal.sources import verified

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    "w041": "0139   w041   •   development",
    "w044": "0139   w044",
    "2": "0841   segment 2",
    "3": "0841   segment 3",
    "4": "0841   segment 4",
    "0": "0500P2   •   fragment",
    "w058": "1447   w058",
    "w060": "1447   w060",
    "extra-2": "0841   segment 2   •   new tiles",
    "extra-3": "0841   segment 3   •   new tiles",
    "extra-4": "0841   segment 4   •   new tiles",
}

INK = "#162d32"
MUTED = "#4e686a"
RULE = "#d7e2e2"
PAPER = "#fbfcfa"
SEA = "#006e69"
RUST = "#9f411e"


def layers(path, digest, reader):
    with np.load(io.BytesIO(verified(path, digest)), allow_pickle=False) as z:
        data = [z[f"{reader}_straight"], z[f"{reader}_curved"], z["target"]]
    for j, layer in enumerate(data):
        if (
            layer.shape != (200, 525)
            or (j < 2 and not np.isfinite(layer).all())
            or np.nanmin(layer) < 0
            or np.nanmax(layer) > 1
        ):
            raise ValueError("Unexpected panel values")
    return data


def forest(plt, out):
    data = json.loads((ROOT / "docs/metrics.json").read_text())
    assert set(data) == set(CASES)
    fig = plt.figure(figsize=(11.8, 7.55), facecolor=PAPER)
    fig.text(
        0.04, 0.934, "What changes when the sampling planes bend?", size=20, weight="bold", color=INK
    )
    fig.text(
        0.04,
        0.887,
        "Curved minus straight AUC on the same labelled points. Bars span the 2.5th to 97.5th percentiles of paired cube resamples.",
        size=10,
        color=MUTED,
    )
    ax = fig.add_axes([0.39, 0.126, 0.443, 0.682], facecolor=PAPER)
    ax.set(
        xlim=(-0.128, 0.254),
        ylim=(-0.4, 12.78),
        yticks=[],
        xticks=[-0.10, -0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25],
    )
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=9, colors=MUTED, pad=5)
    ax.xaxis.set_major_formatter(lambda x, pos: f"{x:+.2f}" if x else "0")
    ax.axvline(0, color=MUTED, lw=1.15, zorder=0)

    def label(x, y, s, **kwargs):
        defaults = {"size": 10.2, "color": INK, "va": "center"}
        ax.text(x, y, s, transform=ax.get_yaxis_transform(), **(defaults | kwargs))

    for h, text in ((12.45, "A    •    LOSO 0139, seed 43"), (5.5, "B    •    Reader V3")):
        label(-0.79, h, text, weight="bold", size=11.2, color=SEA)
        label(1.11, h, "Δ AUC", weight="bold", ha="right", size=9, color=MUTED)
        label(1.286, h, "Cubes", weight="bold", ha="right", size=9, color=MUTED)
    for i, (name, value) in enumerate(CASES.items()):
        y = 11.54 - i - (1 if i >= 6 else 0)
        item = data[name]
        change = item["difference"]
        lo, hi = item["interval"]
        color = SEA if change >= 0 else RUST
        ax.axhline(y - 0.47, xmin=-0.79, xmax=1.29, lw=0.58, color=RULE, zorder=-1, clip_on=False)
        ax.plot([lo, hi], [y, y], color=color, lw=1.85, marker="|", ms=6)
        ax.plot(change, y, "o", ms=7.9, mec=PAPER, mew=1.1, mfc=color)
        label(-0.79, y, value)
        label(1.11, y, f"{change:+.3f}", color=color, weight="bold", ha="right")
        label(1.286, y, str(item["blocks"]), ha="right")
    fig.text(
        0.04,
        0.035,
        "Each row is a separate comparison. Nearby cubes may be correlated. The plot assesses ink ranking, not legibility.",
        color=MUTED,
        size=9.8,
    )
    fig.savefig(out / "comparison.png", dpi=155, facecolor=PAPER)
    plt.close(fig)


def atlas(plt, folder, out, reader, names):
    table = json.loads((ROOT / "evaluation/panels.json").read_text())
    cmap = plt.get_cmap("Greys").with_extremes(bad="#8cb5c5")
    height = 1.58 + len(names) * 2.16
    fig = plt.figure(figsize=(14.1, height), facecolor=PAPER)
    title = "Reader V3" if reader == "v3" else "LOSO 0139, seed 43"
    fig.text(
        0.024,
        1 - 0.38 / height,
        title + "    /    Local projections on known surfaces",
        size=17.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.024,
        1 - 0.66 / height,
        "Seven samples per pixel, from −3 to +3 voxels. Fixed 0–1 scale. Darker means more predicted or annotated ink. Blue marks missing labels.",
        size=10.6,
        color=MUTED,
    )
    for j, s in enumerate(("Straight sampling", "Curved sampling", "Reference labels")):
        fig.text(0.024 + j * 0.32, 1 - 0.995 / height, s, weight="bold", size=11, color=SEA)
    for i, tag in enumerate(names):
        start = 1.28 + i * 2.16
        fig.text(0.024, 1 - start / height, CASES[tag].split("   •")[0], size=9.7, color=MUTED)
        data = layers(folder / f"panel-{tag}.npz", table[tag]["sha256"], reader)
        for j, z in enumerate(data):
            ax = fig.add_axes([0.024 + j * 0.32, 1 - (start + 1.75) / height, 0.31, 1.665 / height])
            ax.imshow(z, cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
            ax.set_axis_off()
    fig.text(
        0.024,
        0.22 / height,
        "The surface determines where to display completed 3D fields. It is never passed to the predictor. These panels differ from the cube samples in the AUC table.",
        size=10,
        color=MUTED,
    )
    fig.savefig(out / f"panels-{reader}.png", dpi=134, facecolor=PAPER)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=Path("references"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    args.out.mkdir(exist_ok=True, parents=True)
    forest(plt, args.out)
    atlas(plt, args.references, args.out, "v3", ["2", "3", "4"])
    atlas(plt, args.references, args.out, "loso", ["w041", "w044", "2", "3", "4", "0"])


if __name__ == "__main__":
    main()
