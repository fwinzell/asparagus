#!/usr/bin/env python3
"""Batch-segment brain CT NIfTI files using TotalSegmentator's Python API."""

import argparse
import csv
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

DCM2NIIX_VERSION = "1.0.20261029"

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
    pattern = f"*/*/CT/*/Processed/dcm2niix_v{DCM2NIIX_VERSION}/*.nii.gz"
    scans = sorted(scan for scan in ct_root.glob(pattern) if scan.is_file())
    if not scans:
        raise ValueError(f"no scan files match {pattern}")
    return scans


def check_scan_load(scan: Path) -> tuple[bool, str]:
    """Read the NIfTI header and all voxels before running segmentation."""
    from nibabel import load

    try:
        image = load(scan)
        data = image.get_fdata(dtype="float32", caching="unchanged")
    except Exception as error:
        #raise RuntimeError(f"failed to load {scan}: {type(error).__name__}: {error}") from error
        return False, f"failed to load {scan}: {type(error).__name__}: {error}"
    
    if len(image.shape) < 3 or 0 in image.shape:
        #raise ValueError(f"expected a nonempty volume with at least 3 dimensions, got {image.shape}")
        return False, f"expected a nonempty volume with at least 3 dimensions, got {image.shape}"

    if any(dim < 3 for dim in image.shape[:3]):
        #raise ValueError(f"expected a volume with at least 3 voxels in each dimension, got {image.shape}")
        return False, f"expected a volume with at least 3 voxels in each dimension, got {image.shape}"
    
    return True, f"successfully loaded {scan} with shape {image.shape}"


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
        "--check-only",
        action="store_true",
        help="Check how many of the selected NIfTI volumes load without running segmentation.",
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

    if not args.check_only:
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
        if args.one_case and completed > 0:
            break

        if not scan.name.endswith((".nii", ".nii.gz")) or not scan.is_file():
            print(f"Error: expected a .nii or .nii.gz file: {scan}", file=sys.stderr)
            failed += 1
            continue

        loaded, message = check_scan_load(scan)
        if not loaded:
            print(f"Error: {message}", file=sys.stderr)
            failed += 1
            continue
        
        if args.check_only:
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

    if args.check_only:
        print(f"Loaded volumes: {len(scans) - failed} | Load errors: {failed}")
    else:
        print(f"Completed tasks: {completed} | Skipped tasks: {skipped} | Errors: {failed}")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
