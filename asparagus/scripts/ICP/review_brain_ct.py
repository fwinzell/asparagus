#!/usr/bin/env python3
"""Automatically exclude two-slice CTs, then open the remaining review cases."""

import argparse
import csv
import sys
from pathlib import Path
from shutil import copymode
from tempfile import TemporaryDirectory

if __package__:
    from .curate_brain_ct import crop_endpoints, save_slice_png
    from .view_brain_ct import display_ct
else:
    from curate_brain_ct import crop_endpoints, save_slice_png
    from view_brain_ct import display_ct


def read_report(report):
    with report.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        columns = reader.fieldnames or []
        if not {"status", "output_path"}.issubset(columns):
            raise ValueError("expected a curation CSV with status and output_path columns")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("the curation CSV contains an incomplete or malformed row")
        return columns, rows


def save_report(report, columns, rows, row, updated):
    fields = columns + [field for field in updated if field not in columns]
    with TemporaryDirectory(prefix=".ct-review-", dir=report.parent) as temp:
        staged = Path(temp) / report.name
        with staged.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(updated if candidate is row else candidate for candidate in rows)
        copymode(report, staged)
        staged.replace(report)
    columns[:] = fields
    row.update(updated)


def apply_decision(report, columns, rows, row, scan, axis, decision):
    updated = {"status": decision}
    if decision == "copied":
        updated["reason"] = f"{row.get('reason') or ''} - kept after review".lstrip()
        save_report(report, columns, rows, row, {**row, **updated})
        return

    if not scan.resolve().is_relative_to(report.parent) or scan.is_symlink():
        raise ValueError("the scan must be a regular file inside the curated root to delete or trim it")
    if row.get("input_path"):
        original = report.parent / Path(row["input_path"]).expanduser()
        if original.exists() and scan.samefile(original):
            raise ValueError("the output path points to the original scan")

    with TemporaryDirectory(prefix=".ct-review-", dir=scan.parent) as temp:
        directory = Path(temp)
        backup = directory / "original.nii.gz"
        preview = None
        if decision == "trimmed":
            import nibabel as nib

            image = nib.load(scan)
            if image.shape[axis] < 3:
                raise ValueError("trimming would leave fewer than two slices")
            cropped = crop_endpoints(image, axis, True, False)
            if not image.header["qform_code"] and not image.header["sform_code"]:
                affine = image.affine.copy()
                affine[:3, 3] += affine[:3, axis]
                cropped.set_sform(affine, code=2)
            staged = directory / "trimmed.nii.gz"
            nib.save(cropped, staged)
            copymode(scan, staged)
            preview = scan.with_name(f"{scan.name.removesuffix('.nii.gz')}.review-trimmed-first.png")
            if preview.exists():
                raise FileExistsError(f"review PNG already exists: {preview}")
            selection = [slice(None)] * 3
            selection[axis] = 0
            save_slice_png(image.dataobj[tuple(selection)], directory / preview.name)
            updated.update(
                slice_axis=axis,
                trimmed_first=1,
                output_shape="x".join(map(str, cropped.shape)),
                trimmed_first_png=str(preview),
            )
        else:
            updated.update(
                reason=f"{row.get('reason') or ''} - excluded after review".lstrip(),
                output_path="",
                output_shape="",
            )

        published_preview = False
        try:
            if decision == "trimmed":
                backup.hardlink_to(scan)
                (directory / preview.name).replace(preview)
                published_preview = True
                staged.replace(scan)
            else:
                scan.replace(backup)
            save_report(report, columns, rows, row, {**row, **updated})
        except BaseException:
            if backup.exists():
                backup.replace(scan)
            if published_preview:
                preview.unlink()
            raise


def is_two_slice_scan(row):
    """Use the current output dimensions and the stored acquisition axis."""
    try:
        shape = tuple(map(int, row.get("output_shape", "").split("x")))
        axis = int(row.get("slice_axis", ""))
    except ValueError:
        return False
    return len(shape) == 3 and min(shape) >= 2 and axis in (0, 1, 2) and shape[axis] == 2


def curated_path(report, row):
    if not row["output_path"]:
        raise ValueError("review row has no output_path")
    return report.parent / Path(row["output_path"]).expanduser()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="ct_curation.csv or a resume report")
    report = parser.parse_args().report.expanduser().resolve()
    try:
        columns, rows = read_report(report)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    cases = [row for row in rows if row["status"] == "review"]
    if not cases:
        print("No CTs marked for review.")
        return 0

    failed = 0
    manual_cases = []
    for row in cases:
        if not is_two_slice_scan(row):
            manual_cases.append(row)
            continue
        try:
            scan = curated_path(report, row)
            apply_decision(report, columns, rows, row, scan, None, "excluded")
            print(f"Automatically excluded two-slice CT {scan}.", flush=True)
        except (OSError, ValueError) as error:
            failed += 1
            print(f"  Could not exclude {row['output_path']}: {error}", file=sys.stderr, flush=True)
    if not manual_cases:
        return int(failed > 0)

    try:
        import matplotlib.pyplot as plt
        import nibabel as nib
        from nibabel.filebasedimages import ImageFileError
    except ImportError as error:
        parser.exit(1, f"{error}. Install dependencies with python -m pip install nibabel matplotlib.\n")
    if plt.get_backend().lower() == "agg":
        parser.exit(1, "Matplotlib has no interactive display. Run this from a session with GUI support.\n")

    for index, row in enumerate(manual_cases, start=1):
        output_path = row["output_path"]
        print(f"[{index}/{len(manual_cases)}] {output_path or '(missing output path)'}", flush=True)
        for field in ("reason", "first_slice", "last_slice"):
            if row.get(field):
                print(f"  {field.replace('_', ' ').capitalize()}  {row[field]}", flush=True)
        try:
            scan = curated_path(report, row)
            axis = int(row["slice_axis"]) if row.get("slice_axis") else nib.load(scan).header.get_dim_info()[2]
            if axis is None:
                axis = 2
            if axis not in (0, 1, 2):
                raise ValueError(f"invalid slice axis {axis}")
            decision = display_ct(
                scan, show_masks=False, slice_axis=axis, review_title=f"Review {index} of {len(manual_cases)}"
            )
            if decision is not None:
                apply_decision(report, columns, rows, row, scan, axis, decision)
                print(f"  Saved as {decision}.", flush=True)
        except (OSError, ValueError, ImageFileError) as error:
            failed += 1
            print(f"  Could not complete review: {error}", file=sys.stderr, flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
