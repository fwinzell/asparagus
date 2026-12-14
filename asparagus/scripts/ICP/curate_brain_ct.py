#!/usr/bin/env python3
"""Copy 3D CT NIfTIs and trim constant slices or artifacts at either end.

The heuristics expect CT intensities in HU. Clear graphic strokes and probable
screen captures can trigger a trim. Other endpoint discontinuities are flagged
in ct_curation.csv for review. Each copied scan keeps its relative input path.
Removed slices are saved as grayscale PNGs beside the curated volume.
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from os import SEEK_END
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory


# Replace these with absolute server paths if the checkouts live elsewhere.
# Each path should point to the checkout containing that project's pyproject.toml.
ASPARAGUS_REPO = Path(__file__).resolve().parents[3]
PREPROCESSING_REPO = ASPARAGUS_REPO.parent / "asparagus_preprocessing"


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


def assess_endpoint(endpoint, neighbors=None):
    """Return a reason and whether the endpoint meets an automatic trim rule."""
    import numpy as np

    if np.all(endpoint == endpoint.flat[0]):
        return "constant-intensity endpoint slice (including empty slices)", True
    if neighbors is None:
        return "", False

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


def count_constant_endpoints(planes):
    """Count consecutive uniform slices from the outside of an ordered stack."""
    for index, plane in enumerate(planes):
        if not assess_endpoint(plane)[1]:
            return index
    return len(planes)


def assess_stack(planes):
    """Strip uniform padding and evaluate the first and last remaining slices."""
    first = count_constant_endpoints(planes)
    last = count_constant_endpoints(planes[first:][::-1])
    core = planes[first : len(planes) - last]
    counts = [first, last]
    reasons = ["", ""]
    flagged = False
    for end, (ordered, constant_count) in enumerate(((core, first), (core[::-1], last))):
        if len(ordered) >= 5:
            reasons[end], trim = assess_endpoint(ordered[0], ordered[1:4])
            if trim:
                exposed_padding = count_constant_endpoints(ordered[1:])
                counts[end] += 1 + exposed_padding
                if exposed_padding:
                    reasons[end] += " followed by constant-intensity slices"
            elif reasons[end]:
                flagged = True
        if constant_count:
            reasons[end] = "constant-intensity endpoint slices" + (f" and {reasons[end]}" if reasons[end] else "")
    return counts, reasons, flagged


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


def save_slice_png(plane, path):
    """Preserve 8-bit grayscale or scale the slice's full intensity range for review."""
    import numpy as np
    from PIL import Image

    pixels = plane.T.astype(np.float64)
    low, high = pixels.min(), pixels.max()
    if low < 0 or high > 255 or not np.all(pixels == np.rint(pixels)):
        pixels -= low
        if high > low:
            pixels *= 255 / (high - low)
    Image.fromarray(np.rint(pixels).astype(np.uint8)).save(path)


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
    trim_first = trim_last = 0
    review_reason = ""
    if image.shape[axis] < 3:
        return "excluded", "fewer than three slices for comparing each endpoint against one interior slice"
    planes = np.moveaxis(voxels, axis, 0)
    if not verify_nifti_header_is_valid(image) or not np.isfinite(image.affine).all():
        review_reason = "missing or nonfinite spatial transform"
    else:
        (trim_first, trim_last), (first_reason, last_reason), flagged = assess_stack(planes)
        if flag_only and (trim_first or trim_last):
            review_reason = "automatic trim candidate kept in flag-only mode"
            trim_first = trim_last = 0
        elif len(planes) - trim_first - trim_last < 2:
            row.update(first_slice=first_reason, last_slice=last_reason)
            return "excluded", "fewer than two slices would remain after removing uninformative endpoints"
        elif flagged:
            review_reason = "inspect flagged endpoint slices"
        elif len(planes) < 5 and not (trim_first or trim_last):
            review_reason = "fewer than five slices for comparing each endpoint against three interior slices"
    del voxels

    row.update(first_slice=first_reason, last_slice=last_reason)
    scan_name = destination.name.removesuffix(".nii.gz")
    previews = {}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".curate-", dir=destination.parent) as temp:
        staging = Path(temp)
        staged = staging / destination.name
        if trim_first or trim_last:
            for end, ordered, count in (("first", planes, trim_first), ("last", planes[::-1], trim_last)):
                for index in range(count):
                    suffix = end if index == 0 else f"{end}-{index + 1}"
                    preview = destination.with_name(f"{scan_name}.trimmed-{suffix}.png")
                    save_slice_png(ordered[index], staging / preview.name)
                    previews[suffix] = preview
            del planes, ordered
            output = crop_endpoints(image, axis, trim_first, trim_last)
            nib.save(output, staged)
        else:
            shutil.copyfile(source, staged)
            output = image

        published_previews = []
        try:
            for preview in previews.values():
                (staging / preview.name).replace(preview)
                published_previews.append(preview)
            staged.replace(destination)
        except OSError:
            for preview in published_previews:
                preview.unlink(missing_ok=True)
            raise

    row.update(
        trimmed_first=int(trim_first),
        trimmed_last=int(trim_last),
        output_shape="x".join(map(str, output.shape)),
    )
    row.update({f"trimmed_{end}_png": previews[end] for end in ("first", "last") if end in previews})
    if review_reason:
        return "review", review_reason
    if trim_first or trim_last:
        return "trimmed", ""
    return "copied", ""


def can_append_report(report, columns):
    """Keep a previous report intact if its schema differs or a write was interrupted."""
    with report.open("rb") as file:
        file.seek(-1, SEEK_END)
        if file.read(1) != b"\n":
            return False
    try:
        with report.open(newline="", encoding="utf-8") as file:
            reader = csv.reader(file, strict=True)
            return next(reader, []) == list(columns) and all(len(row) == len(columns) for row in reader)
    except (csv.Error, UnicodeError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="existing CT root containing patient folders")
    parser.add_argument("destination", type=Path, help="directory for curated CTs and ct_curation.csv")
    parser.add_argument(
        "--slice-axis", type=int, choices=(0, 1, 2), help="stored slice axis override (default: NIfTI slice axis or 2)"
    )
    parser.add_argument("--flag-only", action="store_true", help="copy valid CTs unchanged and report proposed trims")
    parser.add_argument("--resume", action="store_true", help="reuse the destination and skip patient directories already there")
    args = parser.parse_args()
    ct_root = args.source.expanduser().resolve()
    output_root = args.destination.expanduser().resolve()
    if not ct_root.is_dir():
        parser.error(f"CT directory does not exist: {ct_root}")
    if output_root == ct_root:
        parser.error("source and destination must be different directories")
    if output_root.exists() and not args.resume:
        parser.error(f"destination already exists: {output_root}. Use --resume to skip patients already there.")

    checkout_paths = [
        str(repo) for repo in (ASPARAGUS_REPO, PREPROCESSING_REPO) if (repo / "pyproject.toml").is_file()
    ]
    sys.path[:0] = checkout_paths

    try:
        from asparagus.scripts.ICP.segment_brain_ct import find_scans

        scans = [scan for scan in find_scans(ct_root) if not scan.name.startswith("._")]
        if not scans:
            parser.error(f"no CT NIfTIs found under {ct_root}")
        # Check dependencies before creating the destination or handling individual scans.
        import nibabel  # noqa: F401
        from asparagus.functional.loading import load_image_file  # noqa: F401
        from asparagus_preprocessing.utils.process_case import verify_3D_image_is_valid  # noqa: F401

        output_root.mkdir(parents=True, exist_ok=args.resume)
        existing_patients = {path.name for path in output_root.iterdir() if path.is_dir()} if args.resume else set()
    except (OSError, ImportError, ValueError) as error:
        parser.error(str(error))

    report = output_root / "ct_curation.csv"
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
        "trimmed_first_png",
        "trimmed_last_png",
    )
    counts = Counter()
    trimmed = 0
    skipped_patients = set()
    report_has_header = args.resume and report.exists() and report.stat().st_size > 0
    if report_has_header and not can_append_report(report, columns):
        with NamedTemporaryFile(prefix="ct_curation_resume_", suffix=".csv", dir=output_root, delete=False) as file:
            report = Path(file.name)
        print(f"Previous report has a different format or an incomplete row. Saving new results to {report}.")
        report_has_header = False
    with report.open("a" if args.resume else "x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        if not report_has_header:
            writer.writeheader()
            file.flush()
        for scan in scans:
            relative = scan.relative_to(ct_root)
            patient = relative.parts[0]
            if patient in existing_patients:
                skipped_patients.add(patient)
                continue
            target = output_root / relative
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
            file.flush()
            counts[status] += 1

    written = counts["copied"] + counts["trimmed"] + counts["review"]
    if args.resume:
        print(f"Skipped {len(skipped_patients)} patients with existing output directories.")
    print(f"Scanned {sum(counts.values())} NIfTIs and wrote {written} volumes ({trimmed} trimmed).")
    print(f"Flagged {counts['review']} for review, excluded {counts['excluded']}, and recorded {counts['error']} errors.")
    print(f"Report: {report}")
    return int(counts["error"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
