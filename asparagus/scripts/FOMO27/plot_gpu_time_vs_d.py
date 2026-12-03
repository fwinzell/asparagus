"""Plot GPU hours per training iteration against feature dimension.

Pass the run folders created by ``train_qwen3_report.py``. Each folder must
contain ``training_cost.json`` and ``config.json``.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main_dir", type=Path, required=True, help="Main output directory containing run folders.")
    parser.add_argument("folders", nargs="+", type=Path, help="Run folders under the output main directory")
    parser.add_argument("--output", type=Path, default=Path("gpu_time_vs_feature_dim.png"))
    args = parser.parse_args()

    points = []
    for folder in args.folders:
        with (args.main_dir / folder / "training_cost.json").open(encoding="utf-8") as file:
            cost = json.load(file)
        with (folder / "config.json").open(encoding="utf-8") as file:
            config = json.load(file)

        feature_dim = config["arguments"]["feature_dim"]
        gpu_hours_per_iteration = cost["allocated_gpu_hours"] / cost["global_step"]
        points.append((feature_dim, gpu_hours_per_iteration, folder.name))

    points.sort(key=lambda point: point[0])
    feature_dims, gpu_hours, _ = zip(*points)

    fig, ax = plt.subplots()
    ax.plot(feature_dims, gpu_hours, marker="o")
    for feature_dim, time, label in points:
        ax.annotate(label, (feature_dim, time), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Feature dimension")
    ax.set_ylabel("Allocated GPU hours per iteration")
    ax.set_title("GPU time per iteration vs feature dimension")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"Saved plot to {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
