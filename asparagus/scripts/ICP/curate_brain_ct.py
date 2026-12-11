#!/usr/bin/env python3
"""Copy 3D CT NIfTIs and screen the first and last acquired slices for artifacts.

The heuristics expect CT intensities in HU. Clear graphic strokes and probable
screen captures can trigger a trim. Other endpoint discontinuities are flagged
in ct_curation.csv for review. Each copied scan keeps its relative input path.
"""

import argparse
import csv
import os
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def find_scans(root):
    for folder, directories, filenames in os.walk(root, onerror=raise_walk_error):
        directories[:] = sorted(name for name in directories if name.casefold() != "totalsegmentator")
        for name in sorted(filenames):
            if name.endswith((".nii", ".nii.gz")) and not name.startswith("._"):
                path = Path(folder) / name
                if path.is_file():
                    yield path


def raise_walk_error(error):
    raise error


def has_graphic_line(endpoint, neighbors):
    """Find a new, thin, flat stroke with sharp contrast on both sides."""
    import numpy as np

    contrast = 150
    new_pixels = np.all(np.abs(neighbors - endpoint) >= contrast, axis=0)
    for image, new in ((endpoint, new_pixels), (endpoint.T, new_pixels.T)):
        minimum_run = max(32, int(np.ceil(image.shape[1] * 0.20)))
        for width in range(1, 4):
            if image.shape[0] <= width + 1:
                break
            stroke = image[1:-width]
            before = image[: -width - 1]
            after = image[width + 1 :]
            bright = (stroke - before >= contrast) & (stroke - after >= contrast)
            dark = (before - stroke >= contrast) & (after - stroke >= contrast)
            candidate = new[1:-width] & (bright | dark)
            for offset in range(1, width):
                stop = offset + stroke.shape[0] + 1
                candidate &= new[offset + 1 : stop] & (image[offset + 1 : stop] == stroke)

            # Start a new run whenever the stroke value changes along the row.
            edges = candidate[:, 1:] & candidate[:, :-1] & (stroke[:, 1:] == stroke[:, :-1])
            transitions = np.diff(edges, axis=1, prepend=False, append=False)
            boundaries = np.nonzero(transitions)[1]
            if np.any(boundaries[1::2] - boundaries[::2] + 1 >= minimum_run):
                return True
    return False


def assess_endpoint(endpoint, neighbors):
    """Return a reason and whether the endpoint meets an automatic trim rule."""
    import numpy as np

    if has_graphic_line(endpoint, neighbors):
        return "long high-contrast graphic stroke absent from adjacent slices", True

    # Compare in a fixed HU window so a few very bright voxels cannot drive this score.
    windowed = np.clip(np.concatenate((endpoint[None], neighbors)), -200, 300)
    differences = np.abs(np.diff(windowed, axis=0)).mean(axis=(1, 2))
    edge_difference = differences[0]
    if edge_difference < max(30, 3 * differences[1:].max()):
        return "", False

    # A full 8-bit-looking plane among HU-scaled neighbors suggests a screen capture.
    air_fraction = np.mean(neighbors < -500, axis=(1, 2))
    if (
        endpoint.min() >= 0
        and endpoint.max() <= 255
        and np.ptp(endpoint) >= 64
        and np.all(endpoint == np.rint(endpoint))
        and np.all(air_fraction >= 0.05)
    ):
        return "probable 8-bit screen capture among HU-scaled slices", True
    return f"abrupt change from neighboring slices ({edge_difference:.1f} HU in clipped window)", False


def crop_endpoints(image, axis, trim_first, trim_last):
    """Keep the stored voxel values, scaling, and coordinates of retained slices."""
    import numpy as np

    selection = [slice(None)] * 3
    selection[axis] = slice(int(trim_first), image.shape[axis] - int(trim_last))
    voxels = image.dataobj.get_unscaled()[tuple(selection)]
    cropped = type(image)(voxels, None, header=image.header.copy(), extra=image.extra)
    shift = np.eye(4)
    shift[axis, 3] = int(trim_first)
    for get_form, set_form in ((image.get_qform, cropped.set_qform), (image.get_sform, cropped.set_sform)):
        affine, code = get_form(coded=True)
        if code:
            set_form(affine @ shift, code=code)
    cropped.header.set_slope_inter(image.dataobj.slope, image.dataobj.inter)
    return cropped


def curate_scan(source, destination, slice_axis, flag_only, row):
    import nibabel as nib
    import numpy as np
    from asparagus.functional.loading import load_image_file
    from asparagus_preprocessing.utils.nifti import verify_nifti_header_is_valid
    from asparagus_preprocessing.utils.process_case import verify_3D_image_is_valid

    image = nib.load(source)
    row["input_shape"] = "x".join(map(str, image.shape))
    if len(image.shape) != 3 or min(image.shape) < 2:
        return "excluded", "expected a 3D volume with at least two voxels per axis"
    if image.get_data_dtype().kind not in "iuf":
        return "excluded", "expected a scalar intensity volume"

    voxels = load_image_file(str(source))[0].numpy()
    try:
        verify_3D_image_is_valid([voxels], min_slices=2)
    except ValueError as error:
        return "excluded", str(error).strip()
    if np.isinf(voxels).any():
        return "excluded", "volume contains infinite values"

    axis = slice_axis if slice_axis is not None else image.header.get_dim_info()[2]
    if axis is None:
        axis = 2
    row["slice_axis"] = axis
    first_reason = last_reason = ""
    trim_first = trim_last = False
    review_reason = ""
    if image.shape[axis] < 5:
        review_reason = "fewer than five slices for comparing each endpoint against three interior slices"
    elif not verify_nifti_header_is_valid(image) or not np.isfinite(image.affine).all():
        review_reason = "missing or nonfinite spatial transform"
    else:
        planes = np.moveaxis(voxels, axis, 0)
        first_reason, trim_first = assess_endpoint(planes[0], planes[1:4])
        last_reason, trim_last = assess_endpoint(planes[-1], planes[-2:-5:-1])
        if flag_only and (trim_first or trim_last):
            review_reason = "automatic trim candidate kept in flag-only mode"
        elif (first_reason and not trim_first) or (last_reason and not trim_last):
            review_reason = "inspect flagged endpoint slices"
        if flag_only:
            trim_first = trim_last = False
        del planes
    del voxels

    row.update(first_slice=first_reason, last_slice=last_reason)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".curate-", dir=destination.parent) as temp:
        staged = Path(temp) / destination.name
        if trim_first or trim_last:
            output = crop_endpoints(image, axis, trim_first, trim_last)
            nib.save(output, staged)
        else:
            shutil.copyfile(source, staged)
            output = image
        staged.replace(destination)

    row.update(
        trimmed_first=int(trim_first),
        trimmed_last=int(trim_last),
        output_shape="x".join(map(str, output.shape)),
    )
    if review_reason:
        return "review", review_reason
    if trim_first or trim_last:
        return "trimmed", ""
    return "copied", ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="existing directory containing CT .nii or .nii.gz files")
    parser.add_argument("destination", type=Path, help="new directory for curated CTs and ct_curation.csv")
    parser.add_argument(
        "--slice-axis", type=int, choices=(0, 1, 2), help="stored slice axis override (default: NIfTI slice axis or 2)"
    )
    parser.add_argument("--flag-only", action="store_true", help="copy valid CTs unchanged and report proposed trims")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    destination = args.destination.expanduser().resolve()
    if not source.is_dir():
        parser.error(f"CT directory does not exist: {source}")
    if destination.exists():
        parser.error(f"destination already exists: {destination}")

    try:
        scans = list(find_scans(source))
        if not scans:
            parser.error(f"no CT NIfTIs found under {source}")
        # Check dependencies before creating the destination or handling individual scans.
        import nibabel  # noqa: F401
        from asparagus.functional.loading import load_image_file  # noqa: F401
        from asparagus_preprocessing.utils.process_case import verify_3D_image_is_valid  # noqa: F401

        destination.mkdir(parents=True, exist_ok=False)
    except (OSError, ImportError) as error:
        parser.error(str(error))

    report = destination / "ct_curation.csv"
    columns = (
        "input_path",
        "status",
        "reason",
        "input_shape",
        "slice_axis",
        "first_slice",
        "last_slice",
        "trimmed_first",
        "trimmed_last",
        "output_shape",
        "output_path",
    )
    counts = Counter()
    trimmed = 0
    with report.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for scan in scans:
            target = destination / scan.relative_to(source)
            row = {"input_path": scan}
            try:
                status, reason = curate_scan(scan, target, args.slice_axis, args.flag_only, row)
            except Exception as error:
                status, reason = "error", f"{type(error).__name__}: {error}"
            if status in {"copied", "trimmed", "review"}:
                row["output_path"] = target
                trimmed += bool(row["trimmed_first"] or row["trimmed_last"])
            row.update(status=status, reason=reason)
            writer.writerow(row)
            counts[status] += 1

    written = counts["copied"] + counts["trimmed"] + counts["review"]
    print(f"Scanned {len(scans)} NIfTIs and wrote {written} volumes ({trimmed} trimmed).")
    print(f"Flagged {counts['review']} for review, excluded {counts['excluded']}, and recorded {counts['error']} errors.")
    print(f"Report: {report}")
    return int(counts["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
