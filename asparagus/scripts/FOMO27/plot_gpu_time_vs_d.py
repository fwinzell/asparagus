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
    parser.add_argument("--output", type=Path, default=Path("gpu_time_vs_feature_dim.png"))
    parser.add_argument("--param", type=str, default="feature_dim", help="Parameter to plot on the x-axis (default: feature_dim).")
    parser.add_argument("--data_size", type=int, default=8000, help="Size of training dataset (default: 8000). Used to estimate total training hours.")
    args = parser.parse_args()

    points = {'h_per_iter': [], 'h_total': []}

    for folder in args.main_dir.iterdir():
        try:
            with (args.main_dir / folder / "training_cost.json").open(encoding="utf-8") as file:
                cost = json.load(file)
            with (args.main_dir / folder / "config.json").open(encoding="utf-8") as file:
                config = json.load(file)
        except (FileNotFoundError, json.JSONDecodeError):
            print(f"Skipping folder {folder.name}")
            continue

        param = config["arguments"][args.param]
        gpu_hours_per_iteration = cost["allocated_gpu_hours"] / cost["global_step"]
        estimated_10_epoch_hours = gpu_hours_per_iteration * (args.data_size / config["arguments"]["batch_size"]) * 10
        points['h_per_iter'].append((param, gpu_hours_per_iteration, folder.name))
        points['h_total'].append((param, estimated_10_epoch_hours, folder.name))

    points['h_per_iter'].sort(key=lambda point: point[0])
    params, gpu_hours, _ = zip(*points['h_per_iter'])

    points['h_total'].sort(key=lambda point: point[0])
    params_total, gpu_hours_total, _ = zip(*points['h_total'])

    fig, ax = plt.subplots(2,1, figsize=(8, 10))
    ax[0].plot(params, gpu_hours, marker="o")
    for param, time, label in points['h_per_iter']:
        ax[0].annotate(label, (param, time), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax[0].set_xlabel(args.param)
    ax[0].set_ylabel("Allocated GPU hours per iteration")
    ax[0].set_title("GPU time per iteration vs " + args.param)
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(params_total, gpu_hours_total, marker="o")
    for param, time, label in points['h_total']:
        ax[1].annotate(label, (param, time), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax[1].set_xlabel(args.param)
    ax[1].set_ylabel("Estimated GPU hours for 10 epochs")
    ax[1].set_title("Estimated GPU time for 10 epochs vs " + args.param)
    ax[1].grid(True, alpha=0.3) 

    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=200)
    print(f"Saved plot to {args.output}")
    plt.close(fig)


if __name__ == "__main__":
    main()
