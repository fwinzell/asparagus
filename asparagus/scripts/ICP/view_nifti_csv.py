#!/usr/bin/env python3
"""Browse NIfTI volumes from a CSV's nifti_path column without modifying them."""

import argparse
import csv
import sys
from pathlib import Path


def read_scans(csv_path):
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if "nifti_path" not in (reader.fieldnames or []):
            raise ValueError("The CSV must contain a 'nifti_path' column.")
        scans = []
        for row in reader:
            value = (row["nifti_path"] or "").strip()
            if not value:
                print(f"Skipping empty nifti_path on CSV line {reader.line_num}.", file=sys.stderr)
                continue
            modality = (row.get("modality") or "CT").strip().upper() or "CT"
            scans.append((csv_path.parent / Path(value).expanduser(), modality))
    return scans


def intensity_range(volume, modality, window):
    """Use a fixed HU window for CT, or a robust per-volume range otherwise."""
    if modality == "CT":
        return window

    import numpy as np

    finite = volume[np.isfinite(volume)]
    if not finite.size:
        raise ValueError("Volume contains no finite intensities.")
    low, high = np.percentile(finite, [1, 99])
    if low == high:
        low, high = float(finite.min()), float(finite.max())
    return float(low), float(high) if high > low else float(low) + 1


def display_scan(path, progress, slice_axis=None, window=(0, 80), *, modality="CT"):
    """Display one volume; return True to continue or False to quit."""
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    from matplotlib.widgets import Button, Slider

    image = nib.load(path)
    if image.ndim != 3 or min(image.shape) < 1:
        raise ValueError(f"Expected a nonempty 3D volume, got {image.shape}.")
    if slice_axis is None:
        slice_axis = image.header.get_dim_info()[2]
    if slice_axis is None:
        slice_axis = 2

    # Keep the original stored slice order. Only the displayed view is transposed.
    volume = image.get_fdata(dtype=np.float32, caching="unchanged")
    vmin, vmax = intensity_range(volume, modality, window)
    planes = np.moveaxis(volume, slice_axis, 0)
    count = len(planes)
    x_spacing, y_spacing = np.delete(nib.affines.voxel_sizes(image.affine), slice_axis)

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.subplots_adjust(bottom=0.19, top=0.86)
    fig.suptitle(f"Scan {progress} | {modality}\n{path.name}")
    ax.set_axis_off()
    view = ax.imshow(planes[0].T, cmap="gray", origin="lower", interpolation="nearest",
                     aspect=y_spacing / x_spacing, vmin=vmin, vmax=vmax)

    slider = None
    if count > 1:
        slider = Slider(fig.add_axes([0.17, 0.12, 0.68, 0.035]), "Slice", 0, count - 1,
                        valinit=0, valstep=1, valfmt="%d")

    def update(value):
        index = int(value)
        view.set_data(planes[index].T)
        ax.set_title(f"Slice {index} / {count - 1}  |  Stored axis {slice_axis}")
        fig.canvas.draw_idle()

    if slider is not None:
        slider.on_changed(update)
    update(0)

    advance = False

    def next_scan(_event):
        nonlocal advance
        advance = True
        plt.close(fig)

    def quit_viewer(_event):
        plt.close(fig)

    def step_slice(step):
        if slider is not None:
            slider.set_val(int(np.clip(int(slider.val) + step, 0, count - 1)))

    def on_key(event):
        if event.key in ("up", "right"):
            step_slice(1)
        elif event.key in ("down", "left"):
            step_slice(-1)
        elif event.key == "n":
            next_scan(event)
        elif event.key == "q":
            quit_viewer(event)

    next_button = Button(fig.add_axes([0.49, 0.035, 0.24, 0.055]), "Next scan (N)")
    quit_button = Button(fig.add_axes([0.76, 0.035, 0.19, 0.055]), "Quit (Q)")
    next_button.on_clicked(next_scan)
    quit_button.on_clicked(quit_viewer)
    fig.canvas.mpl_connect("key_press_event", on_key)
    fig.canvas.mpl_connect("scroll_event", lambda event: step_slice(1 if event.button == "up" else -1))

    try:
        plt.show(block=True)
    finally:
        plt.close(fig)
    return advance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV containing nifti_path and optionally modality (CT or MR)")
    parser.add_argument("--slice-axis", type=int, choices=(0, 1, 2),
                        help="Stored slice axis (default: NIfTI header slice axis, otherwise 2)")
    parser.add_argument("--window", nargs=2, type=float, default=(0, 80), metavar=("MIN", "MAX"),
                        help="CT display intensity range (default: 0 to 80 HU; ignored for MR)")
    args = parser.parse_args()
    if not args.window[0] < args.window[1]:
        parser.error("--window MIN must be less than MAX")

    try:
        scans = read_scans(args.csv.expanduser().resolve())
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    if not scans:
        parser.error("The CSV contains no NIfTI paths.")

    try:
        import matplotlib.pyplot as plt
        from nibabel.filebasedimages import ImageFileError
    except ImportError as error:
        parser.exit(1, f"{error}. Install dependencies with: python -m pip install nibabel matplotlib\n")
    if plt.get_backend().lower() == "agg":
        parser.exit(1, "Matplotlib has no interactive display. Run in a session with GUI support.\n")

    failed = False
    for index, (path, modality) in enumerate(scans, start=1):
        progress = f"{index}/{len(scans)}"
        print(f"[{progress}] {modality}: {path}", flush=True)
        try:
            if not display_scan(path, progress, args.slice_axis, args.window, modality=modality):
                break
        except (OSError, ValueError, EOFError, ImageFileError) as error:
            print(f"Skipping {path}: {error}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
