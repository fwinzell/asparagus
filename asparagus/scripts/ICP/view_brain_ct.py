#!/usr/bin/env python3
"""View a brain CT and its merged TotalSegmentator masks side by side."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Folder containing the CT and TotalSegmentator/")
    args = parser.parse_args()

    try:
        import matplotlib.pyplot as plt
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Patch
        from matplotlib.widgets import Slider
        import nibabel as nib
        import numpy as np
    except ImportError as error:
        parser.exit(1, f"{error}. Install dependencies with: python3 -m pip install nibabel matplotlib\n")
                
    scans = sorted(path for path in args.directory.glob("*.nii.gz") if path.is_file())
    idx = 0
    if len(scans) != 1:
        print(f"Expected one CT .nii.gz in {args.directory}, found {len(scans)}.")
    for i,scan in enumerate(scans):
        ct = nib.as_closest_canonical(nib.load(scan))
        is_3d = ct.ndim >= 3 and all(s > 1 for s in ct.shape[:3])
        if is_3d:
            print(f"Using {scan}.")
            break
    scan = scans[i]

    if ct.ndim < 3 or any(s < 2 for s in ct.shape[:3]):
        parser.error(f"Expected a 3D CT with at least 2 voxels in each dimension, got shape {ct.shape}.")

    root = args.directory / "TotalSegmentator"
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
        mask = nib.as_closest_canonical(nib.load(path))
        if mask.shape != ct.shape or not np.allclose(mask.affine, ct.affine, rtol=0, atol=1e-3):
            parser.error(f"Mask grid does not match the CT: {path}")
        region = np.asarray(mask.dataobj) > 0
        if region.any():
            overlap |= bool(labels[region].any())
            names.append(path.name.removesuffix(".nii.gz").replace("_", " "))
            labels[region] = len(names)
    if not names:
        print("All regional masks are empty.")
    if overlap:
        print("Overlapping voxels display the last loaded region. Ventricular subdivisions load last.")

    count = len(names)
    if count == 0:
        initial = int(np.count_nonzero(labels, axis=(0, 1)).argmax())
        x_spacing, y_spacing = nib.affines.voxel_sizes(ct.affine)[:2]
        fig, axes = plt.subplots(1, 1, figsize=(6, 6), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.03, right=0.77, bottom=0.15, wspace=0.04)
        fig.suptitle(scan.name)
        image_options = dict(origin="lower", interpolation="nearest", aspect=y_spacing / x_spacing)
        ct_views = [
            axes.imshow(ct_data[:, :, initial].T, cmap="gray", vmin=0, vmax=80, **image_options)
        ]
        axes.set_title("Original CT")
        axes.set_axis_off()
        
        if ct.shape[2] > 1:
            slider = Slider(fig.add_axes([0.16, 0.07, 0.53, 0.03]), "Axial slice", 0,
                            ct.shape[2] - 1, valinit=initial, valstep=1, valfmt="%d")

            def update(value):
                index = int(value)
                for view in ct_views:
                    view.set_data(ct_data[:, :, index].T)

            slider.on_changed(update)
    else:
        colors = (
            plt.get_cmap("tab20").colors[:count]
            if count <= 20
            else plt.get_cmap("turbo")(np.linspace(0, 1, count))
        )
        initial = int(np.count_nonzero(labels, axis=(0, 1)).argmax())
        x_spacing, y_spacing = nib.affines.voxel_sizes(ct.affine)[:2]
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

        if ct.shape[2] > 1:
            slider = Slider(fig.add_axes([0.16, 0.07, 0.53, 0.03]), "Axial slice", 0,
                            ct.shape[2] - 1, valinit=initial, valstep=1, valfmt="%d")

            def update(value):
                index = int(value)
                for view in ct_views:
                    view.set_data(ct_data[:, :, index].T)
                overlay.set_data(np.ma.masked_equal(labels[:, :, index].T, 0))
                fig.canvas.draw_idle()

            slider.on_changed(update)

    plt.show()


if __name__ == "__main__":
    main()
