"""Build the results table from saved trajectories and put it in the README.

    python scripts/results_table.py

Scores results/XX.txt (stereo) and results/XX_ba.txt (with bundle adjustment) for every
sequence below. A missing run is shown as missing, not left out. It refuses to mix settings:
the config saved with each run must match the one in configs/. Writes results/final/results.md,
the path plots in results/final/, and the section of README.md between the results markers.
"""

import sys
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vo.dataset import load_ground_truth_poses, load_poses  # noqa: E402
from vo.metrics import segment_errors  # noqa: E402

DEVELOPMENT, FINAL = ("00", "04", "05", "07"), ("09", "10")
METHODS = (
    ("Stereo + PnP", "", "configs/stereo.yaml"),
    ("+ bundle adjustment", "_ba", "configs/stereo_ba.yaml"),
)
START, END = "<!-- results:start -->", "<!-- results:end -->"


def score(sequence: str, suffix: str, config: str) -> tuple[float, float] | None:
    """Mean segment error (translation %, rotation deg/100m), or None if there is no run."""
    estimate = Path("results") / f"{sequence}{suffix}.txt"
    if not estimate.exists():
        return None
    used = yaml.safe_load(estimate.with_suffix(".yaml").read_text())
    if used != yaml.safe_load(Path(config).read_text()):
        sys.exit(f"{estimate} was made with different settings from {config}: run it again")
    errors = segment_errors(load_poses(estimate), load_ground_truth_poses(sequence))
    return errors[:, 2].mean() * 100, np.degrees(errors[:, 3].mean()) * 100


def plot(sequence: str, out: Path) -> None:
    """Paths from above: ground truth and every method that has a run."""
    fig, ax = plt.subplots(figsize=(6, 6))
    tracks = [("ground truth", load_ground_truth_poses(sequence), "k")]
    for (label, suffix, _), colour in zip(METHODS, ("tab:orange", "tab:blue"), strict=True):
        path = Path("results") / f"{sequence}{suffix}.txt"
        if path.exists():
            tracks.append((label, load_poses(path), colour))
    for label, poses, colour in tracks:
        ax.plot(poses[:, 0, 3], poses[:, 2, 3], color=colour, lw=1.3, label=label)
    ax.plot(0, 0, "o", color="tab:green", ms=7, label="start")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x (m, right)")
    ax.set_ylabel("z (m, forward)")
    ax.set_title(f"KITTI sequence {sequence}, seen from above")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out, dpi=90, bbox_inches="tight")
    plt.close(fig)


def table() -> str:
    names = [name for name, _, _ in METHODS]
    heads = " | ".join(f"{name}: translation | rotation" for name in names)
    lines = [
        f"| Sequence | Used for | {heads} |",
        "|---|---|" + "---|---|" * len(METHODS),
    ]
    for sequence in DEVELOPMENT + FINAL:
        cells = []
        for _, suffix, config in METHODS:
            result = score(sequence, suffix, config)
            cells += [f"{result[0]:.2f} %", f"{result[1]:.3f}"] if result else ["not run", "-"]
        role = "development" if sequence in DEVELOPMENT else "**final test**"
        lines.append(f"| {sequence} | {role} | " + " | ".join(cells) + " |")
    configs = ", ".join(f"`{config}`" for _, _, config in METHODS)
    lines += [
        "",
        "KITTI segment error over 100-800 m; rotation in deg/100m; lower is better. No ground",
        f"truth is used to estimate the paths. The same settings for every sequence: {configs}.",
        "Made by `python scripts/results_table.py`.",
    ]
    return "\n".join(lines)


def main() -> None:
    text = table()
    out = Path("results/final")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(f"# Results\n\n{text}\n")
    for sequence in DEVELOPMENT + FINAL:
        plot(sequence, out / f"{sequence}.png")
    readme = Path("README.md")
    content = readme.read_text()
    if content.count(START) != 1 or content.count(END) != 1:
        sys.exit(f"README.md needs one {START} and one {END}")
    before, after = content.split(START)[0], content.split(END)[1]
    readme.write_text(f"{before}{START}\n{text}\n{END}{after}")
    print(text)


if __name__ == "__main__":
    main()
