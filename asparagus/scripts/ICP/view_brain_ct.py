#!/usr/bin/env python3
"""View a brain CT and its merged TotalSegmentator masks side by side."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing the CT and TotalSegmentator/")
    args = parser.parse_args()

    try:
        import nibabel as nib
        scans = sorted(path for path in args.directory.glob("*.nii.gz") if path.is_file())
        for scan in scans:
            shape = nib.load(scan).shape
            if len(shape) == 3 and min(shape) > 1:
                print(f"Using {scan}.")
                display_ct(scan)
                return
    except ImportError as error:
        parser.exit(1, f"{error}. Install dependencies with: python3 -m pip install nibabel matplotlib\n")
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        parser.error(str(error))
    parser.error(f"No 3D CT found in {args.directory}.")


def display_ct(scan: Path, *, show_masks=True, slice_axis=None, review_title=None):
    """Display a CT and return the selected review action when applicable."""
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    from matplotlib.widgets import Button, Slider

    ct = nib.load(scan)
    if ct.ndim != 3 or min(ct.shape) < 2:
        raise ValueError(f"Expected a 3D CT with at least 2 voxels in each dimension, got shape {ct.shape}.")
    if slice_axis is None:
        ct = nib.as_closest_canonical(ct)
        slice_axis = 2
        canonical = True
    else:
        canonical = False

    masks = []
    if show_masks:
        root = scan.parent / "TotalSegmentator"
        scan_masks = root / scan.name
        mask_dir = scan_masks if scan_masks.is_dir() else root
        masks = sorted(path for path in mask_dir.glob("*.nii.gz") if path.is_file())
        for task in ("brain_structures", "ventricle_parts"):
            masks.extend(sorted((mask_dir / task).glob("*.nii.gz")))
        if not masks:
            print(f"No regional .nii.gz masks found in {root} for {scan.name}.")

    ct_data = ct.get_fdata(dtype=np.float32)
    labels = np.zeros(ct.shape, dtype=np.uint16)
    names = []
    overlap = False
    for path in masks:
        mask = nib.load(path)
        if canonical:
            mask = nib.as_closest_canonical(mask)
        if mask.shape != ct.shape or not np.allclose(mask.affine, ct.affine, rtol=0, atol=1e-3):
            raise ValueError(f"Mask grid does not match the CT: {path}")
        region = np.asarray(mask.dataobj) > 0
        if region.any():
            overlap |= bool(labels[region].any())
            names.append(path.name.removesuffix(".nii.gz").replace("_", " "))
            labels[region] = len(names)
    if masks and not names:
        print("All regional masks are empty.")
    if overlap:
        print("Overlapping voxels display the last loaded region. Ventricular subdivisions load last.")

    ct_data = np.moveaxis(ct_data, slice_axis, 2)
    labels = np.moveaxis(labels, slice_axis, 2)
    x_spacing, y_spacing = np.delete(nib.affines.voxel_sizes(ct.affine), slice_axis)
    slice_label = "Axial slice" if canonical else "Slice index"
    count = len(names)
    if count == 0:
        initial = int(np.count_nonzero(labels, axis=(0, 1)).argmax())
        fig, axes = plt.subplots(1, 1, figsize=(6, 6), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.03, right=0.77, bottom=0.15, wspace=0.04)
        fig.suptitle(scan.name)
        image_options = dict(origin="lower", interpolation="nearest", aspect=y_spacing / x_spacing)
        ct_views = [
            axes.imshow(ct_data[:, :, initial].T, cmap="gray", vmin=0, vmax=80, **image_options)
        ]
        axes.set_title("Original CT")
        axes.set_axis_off()
        
        if ct_data.shape[2] > 1:
            slider = Slider(fig.add_axes([0.16, 0.07, 0.53, 0.03]), slice_label, 0,
                            ct_data.shape[2] - 1, valinit=initial, valstep=1, valfmt="%d")

            def update(value):
                index = int(value)
                for view in ct_views:
                    view.set_data(ct_data[:, :, index].T)
                fig.canvas.draw_idle()

            slider.on_changed(update)
    else:
        colors = (
            plt.get_cmap("tab20").colors[:count]
            if count <= 20
            else plt.get_cmap("turbo")(np.linspace(0, 1, count))
        )
        initial = int(np.count_nonzero(labels, axis=(0, 1)).argmax())
        fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.03, right=0.77, bottom=0.15, wspace=0.04)
        fig.suptitle(scan.name)
        image_options = dict(origin="lower", interpolation="nearest", aspect=y_spacing / x_spacing)
        ct_views = [
            ax.imshow(ct_data[:, :, initial].T, cmap="gray", vmin=0, vmax=80, **image_options)
            for ax in axes
        ]
        overlay = axes[1].imshow(
            np.ma.masked_equal(labels[:, :, initial].T, 0),
            cmap=ListedColormap(colors), vmin=0.5, vmax=count + 0.5, alpha=0.55,
            **image_options,
        )
        axes[0].set_title("Original CT")
        axes[1].set_title("Merged regions")
        for ax in axes:
            ax.set_axis_off()
        fig.legend(
            handles=[Patch(color=color, label=name) for name, color in zip(names, colors)],
            loc="center right", fontsize=8, ncol=(count + 23) // 24,
        )

        if ct_data.shape[2] > 1:
            slider = Slider(fig.add_axes([0.16, 0.07, 0.53, 0.03]), slice_label, 0,
                            ct_data.shape[2] - 1, valinit=initial, valstep=1, valfmt="%d")

            def update(value):
                index = int(value)
                for view in ct_views:
                    view.set_data(ct_data[:, :, index].T)
                overlay.set_data(np.ma.masked_equal(labels[:, :, index].T, 0))
                fig.canvas.draw_idle()

            slider.on_changed(update)

    decision = None
    buttons = []
    if review_title is not None:
        fig.suptitle(f"{review_title}\n{scan.name}")
        fig.subplots_adjust(bottom=0.25)
        slider.ax.set_position([0.16, 0.15, 0.60, 0.03])
        confirm_delete = False

        def choose(status):
            def on_click(_event):
                nonlocal decision, confirm_delete
                if status == "excluded" and not confirm_delete:
                    confirm_delete = True
                    buttons[1].label.set_text("Confirm delete")
                    fig.canvas.draw_idle()
                    return
                decision = status
                plt.close(fig)
            return on_click

        for index, (label, status) in enumerate((
            ("Keep as is", "copied"),
            ("Delete scan", "excluded"),
            ("Trim first slice", "trimmed"),
        )):
            axes = fig.add_axes([0.05 + 0.31 * index, 0.04, 0.28, 0.07])
            button = Button(axes, label)
            button.on_clicked(choose(status))
            buttons.append(button)

    try:
        plt.show(block=True)
    finally:
        plt.close(fig)
    return decision


if __name__ == "__main__":
    main()
