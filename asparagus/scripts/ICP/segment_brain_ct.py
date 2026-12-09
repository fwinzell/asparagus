#!/usr/bin/env python3
"""Batch-segment brain CT NIfTI files using TotalSegmentator's Python API."""

import argparse
import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory


def read_worklist(worklist: Path) -> list[Path]:
    """Read a one-column CSV, resolving relative paths from its directory."""
    scans = []
    headers = {"file_path", "path", "nifti_path"}
    with worklist.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        first_record = True
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) != 1 or "\0" in row[0]:
                raise ValueError(f"line {reader.line_num}: expected one path column")
            is_header = first_record and row[0].strip().lower() in headers
            first_record = False
            if not is_header:
                scans.append(worklist.parent / row[0])

    if not scans:
        raise ValueError("the CSV contains no scan paths")
    return scans


def find_scans(ct_root: Path) -> list[Path]:
    """Find NIfTIs in patient/study/CT/series/Processed/dcm2niix folders."""
    pattern = "*/*/CT/*/Processed/dcm2niix/*.nii.gz"
    scans = sorted(scan for scan in ct_root.glob(pattern) if scan.is_file())
    if not scans:
        raise ValueError(f"no scan files match {pattern}")
    return scans


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source",
        type=Path,
        help="CT root containing patient folders, or a one-column CSV worklist. "
        "Relative worklist entries are resolved from the CSV directory.",
    )
    parser.add_argument(
        "--one-case",
        action="store_true",
        help="Process only the first scan in sorted folder order or worklist order.",
    )
    parser.add_argument(
        "--device",
        default="gpu",
        help="TotalSegmentator device, e.g. cpu, gpu, or gpu:0 (default: gpu).",
    )
    parser.add_argument(
        "--ventricle-parts",
        action="store_true",
        help="Also segment ventricular subdivisions if supported by your installed version.",
    )
    args = parser.parse_args()

    source = Path(os.path.abspath(args.source))
    try:
        scans = find_scans(source) if source.is_dir() else read_worklist(source)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(f"Could not find scans in {source}: {error}")

    if args.one_case:
        scans = scans[:1]

    try:
        from totalsegmentator.python_api import totalsegmentator
    except ImportError as error:
        print(f"Error importing the TotalSegmentator Python API: {error}", file=sys.stderr)
        return 1

    tasks = ["brain_structures"]
    if args.ventricle_parts:
        tasks.append("ventricle_parts")

    completed = skipped = failed = 0
    for scan in scans:
        if not scan.name.endswith((".nii", ".nii.gz")) or not scan.is_file():
            print(f"Error: expected a .nii or .nii.gz file: {scan}", file=sys.stderr)
            failed += 1
            continue

        scan_output = scan.parent / "TotalSegmentator" / scan.name
        for task in tasks:
            output = scan_output / task
            try:
                if output.is_dir():
                    print(f"Skipping {task} (existing output): {output}", flush=True)
                    skipped += 1
                    continue

                print(f"Running {task} on {scan}", flush=True)
                scan_output.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(prefix=".in-progress.", dir=scan_output) as temporary:
                    staging = Path(temporary) / "masks"
                    staging.mkdir()
                    totalsegmentator(scan, staging, task=task, ml=False, device=args.device)
                    if not any(mask.is_file() for mask in staging.glob("*.nii.gz")):
                        raise RuntimeError("no NIfTI masks were written")
                    # Publish the entire task directory only after a successful run.
                    staging.rename(output)
            except (Exception, SystemExit) as error:
                # The API can call sys.exit() on license errors.
                print(
                    f"Error running {task} for {scan}: {type(error).__name__}: {error}",
                    file=sys.stderr,
                )
                failed += 1
                continue

            print(f"Saved {output}", flush=True)
            completed += 1

    print(f"Completed tasks: {completed} | Skipped tasks: {skipped} | Errors: {failed}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
