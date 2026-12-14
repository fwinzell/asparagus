#!/usr/bin/env python3
"""Open curated CTs marked for review, one at a time in CSV order."""

import argparse
import csv
import sys
from pathlib import Path

if __package__:
    from .view_brain_ct import display_ct
else:
    from view_brain_ct import display_ct


def read_review_cases(report):
    with report.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        if not {"status", "output_path"}.issubset(reader.fieldnames or ()):
            raise ValueError("expected a curation CSV with status and output_path columns")
        return [row for row in reader if row["status"] == "review"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="ct_curation.csv or a resume report")
    report = parser.parse_args().report.expanduser().resolve()
    try:
        cases = read_review_cases(report)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    if not cases:
        print("No CTs marked for review.")
        return 0

    try:
        import matplotlib.pyplot as plt
        from nibabel.filebasedimages import ImageFileError
    except ImportError as error:
        parser.exit(1, f"{error}. Install dependencies with python -m pip install nibabel matplotlib.\n")
    if plt.get_backend().lower() == "agg":
        parser.exit(1, "Matplotlib has no interactive display. Run this from a session with GUI support.\n")

    failed = 0
    for index, row in enumerate(cases, start=1):
        output_path = row["output_path"]
        print(f"[{index}/{len(cases)}] {output_path or '(missing output path)'}", flush=True)
        for field in ("reason", "first_slice", "last_slice"):
            if row.get(field):
                print(f"  {field.replace('_', ' ').capitalize()}  {row[field]}", flush=True)
        try:
            if not output_path:
                raise ValueError("review row has no output_path")
            scan = report.parent / Path(output_path).expanduser()
            axis = int(row["slice_axis"]) if row.get("slice_axis") else None
            if axis not in (None, 0, 1, 2):
                raise ValueError(f"invalid slice axis {axis}")
            display_ct(scan, show_masks=False, slice_axis=axis)
        except (OSError, ValueError, ImageFileError) as error:
            failed += 1
            print(f"  Could not display CT: {error}", file=sys.stderr, flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
