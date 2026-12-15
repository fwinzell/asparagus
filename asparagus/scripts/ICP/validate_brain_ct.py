#!/usr/bin/env python3
"""Report NIfTI orientation, possible gantry tilt and suspect slices for brain CTs.

Slice checks expect intensities in HU. Slice indices are zero-based in the
stored NIfTI along the reported slice axis. Possible gantry tilt denotes a
slice step at least 0.1 degrees away from the slice plane normal.
"""

import argparse
import csv
from pathlib import Path
from tempfile import NamedTemporaryFile

import nibabel as nib
import numpy as np

if __package__:
    from .curate_brain_ct import assess_endpoint
else:
    from curate_brain_ct import assess_endpoint


SCAN_PATTERN = "*/*/CT/*/Processed/dcm2niix_v1.0.20261029/*"
COLUMNS = (
    "input_path",
    "status",
    "reason",
    "input_shape",
    "affine_source",
    "orientation",
    "slice_plane",
    "slice_axis",
    "slice_count",
    "obliquity_axis_0_deg",
    "obliquity_axis_1_deg",
    "obliquity_axis_2_deg",
    "has_affine_shear",
    "slice_tilt_deg",
    "possible_gantry_tilt",
    "dcm2niix_tilt_suffix",
    "has_abnormal_slices",
    "abnormal_slice_count",
    "abnormal_slice_indices",
    "abnormal_slice_reasons",
    "max_adjacent_slice_difference_hu",
)


def find_scans(ct_root):
    """Find dcm2niix NIfTIs in patient/study/CT/series/Processed folders."""
    return sorted(
        path
        for path in ct_root.glob(SCAN_PATTERN)
        if (path.parent.name == "dcm2niix_v1.0.20261029" or path.parent.name.startswith("dcm2niix_v1.0.20261029_"))
        and path.name.endswith((".nii", ".nii.gz"))
        and not path.name.startswith("._")
        and path.is_file()
    )


def affine_metrics(image, slice_axis):
    """Measure shear and the angle between the slice step and the plane normal."""
    affine = image.affine
    axes = affine[:3, :3]
    if not np.isfinite(affine).all() or np.linalg.matrix_rank(axes) < 3:
        raise ValueError("nonfinite or singular NIfTI affine")

    directions = axes / np.linalg.norm(axes, axis=0)
    has_shear = not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4)
    in_plane = [axis for axis in range(3) if axis != slice_axis]
    normal = np.cross(directions[:, in_plane[0]], directions[:, in_plane[1]])
    step = directions[:, slice_axis]
    tilt = np.degrees(np.arctan2(np.linalg.norm(np.cross(normal, step)), abs(normal @ step)))
    obliquity = np.degrees(nib.affines.obliquity(affine))

    return {
        "orientation": "".join(nib.aff2axcodes(affine)),
        "slice_plane": ("sagittal", "coronal", "axial")[np.argmax(np.abs(normal))],
        **{f"obliquity_axis_{axis}_deg": round(angle, 6) for axis, angle in enumerate(obliquity)},
        "has_affine_shear": has_shear,
        "slice_tilt_deg": round(tilt, 6),
        "possible_gantry_tilt": bool(tilt >= 0.1),
    }


def detect_abnormal_slices(planes):
    """Find uniform slices, endpoint artifacts and isolated interior discontinuities."""
    constant = planes.min(axis=(1, 2)) == planes.max(axis=(1, 2))
    findings = {int(index): "constant-intensity slice" for index in np.flatnonzero(constant)}
    content = np.flatnonzero(~constant)
    if content.size:
        first, last = content[0], content[-1]
        core = planes[first : last + 1]
        if len(core) >= 5:
            for index, ordered in ((first, core), (last, core[::-1])):
                reason, _ = assess_endpoint(ordered[0], ordered[1:4])
                if reason:
                    findings[int(index)] = reason

    # Keep one adjacent pair in the brain window at a time to limit memory use.
    scores = np.empty(len(planes) - 1)
    previous = np.clip(planes[0], 0, 80)
    for index, plane in enumerate(planes[1:]):
        windowed = np.clip(plane, 0, 80)
        scores[index] = np.abs(windowed - previous).mean()
        previous = windowed

    nonconstant_pairs = ~(constant[:-1] | constant[1:])
    if nonconstant_pairs.any():
        # Both neighbors must differ from the candidate by at least 10 HU
        # and three times the median neighboring difference in this scan.
        threshold = max(10, 3 * np.median(scores[nonconstant_pairs]))
        jumps = (scores >= threshold) & nonconstant_pairs
        for index in np.flatnonzero(jumps[:-1] & jumps[1:]) + 1:
            findings[int(index)] = "abrupt change from both adjacent slices"

    return dict(sorted(findings.items())), float(scores.max())


def validate_scan(path, slice_axis, row):
    image = nib.load(path)
    row["input_shape"] = "x".join(map(str, image.shape))
    if len(image.shape) != 3 or min(image.shape) < 2:
        raise ValueError(f"expected a 3D volume with at least two voxels per axis, got {image.shape}")
    if image.get_data_dtype().kind not in "iuf":
        raise ValueError("expected a scalar intensity volume")

    if slice_axis is None:
        slice_axis = image.header.get_dim_info()[2]
    if slice_axis is None:
        slice_axis = 2
    row.update(slice_axis=slice_axis, slice_count=image.shape[slice_axis])

    if image.header["sform_code"]:
        row["affine_source"] = "sform"
    elif image.header["qform_code"]:
        row["affine_source"] = "qform"
    else:
        row["affine_source"] = "fallback"
    row.update(affine_metrics(image, slice_axis))

    volume = image.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(volume).all():
        raise ValueError("volume contains nonfinite intensities")
    findings, max_difference = detect_abnormal_slices(np.moveaxis(volume, slice_axis, 0))
    row.update(
        has_abnormal_slices=bool(findings),
        abnormal_slice_count=len(findings),
        abnormal_slice_indices=" ".join(map(str, findings)),
        abnormal_slice_reasons=" | ".join(f"{index}: {reason}" for index, reason in findings.items()),
        max_adjacent_slice_difference_hu=round(max_difference, 3),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="CT root containing patient folders")
    parser.add_argument(
        "--output", type=Path, default=Path("ct_validation.csv"), help="CSV report path (default: ct_validation.csv)"
    )
    parser.add_argument(
        "--slice-axis", type=int, choices=(0, 1, 2), help="stored slice axis override (default: NIfTI slice axis or 2)"
    )
    args = parser.parse_args()
    ct_root = args.source.expanduser().resolve()
    output = args.output.expanduser().absolute()
    if not ct_root.is_dir():
        parser.error(f"CT directory does not exist: {ct_root}")
    if output.suffix.lower() != ".csv":
        parser.error("--output must have a .csv extension")
    scans = find_scans(ct_root)
    if not scans:
        parser.error(f"no dcm2niix CT NIfTIs found under {ct_root}")

    scan_errors = 0
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False
        ) as report:
            temporary_path = Path(report.name)
            try:
                writer = csv.DictWriter(report, fieldnames=COLUMNS)
                writer.writeheader()
                for scan in scans:
                    stem = scan.name.removesuffix(".gz").removesuffix(".nii")
                    row = {"input_path": scan, "dcm2niix_tilt_suffix": stem.lower().endswith("_tilt")}
                    try:
                        validate_scan(scan, args.slice_axis, row)
                        row["status"] = "ok"
                    except Exception as error:
                        row.update(status="error", reason=f"{type(error).__name__}: {error}")
                        scan_errors += 1
                    writer.writerow(row)
                report.close()
                temporary_path.replace(output)
            finally:
                temporary_path.unlink(missing_ok=True)
    except OSError as error:
        parser.exit(1, f"Could not write report: {error}\n")

    print(f"Checked {len(scans)} scans, recorded {scan_errors} errors. Report: {output}")
    return int(scan_errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
