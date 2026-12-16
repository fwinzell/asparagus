#!/usr/bin/env python3
"""Review abnormal slices from ct_validation.csv in an interactive CT viewer.

Slice numbers are zero-based, as in the validation report. Preview and revert
slice deletions before saving. Saving replaces the scan in place, and deleting
the whole scan removes its file. A separate review CSV tracks decisions.
"""

import argparse
import csv
import fcntl
import re
import sys
from pathlib import Path
from shutil import copymode
from tempfile import NamedTemporaryFile, TemporaryDirectory
from textwrap import shorten


LOG_COLUMNS = (
    "input_path",
    "decision",
    "slice_axis",
    "deleted_slice_indices",
    "interior_gaps_compacted",
    "output_path",
    "backup_path",
)


def read_rows(path, required_fields):
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file, strict=True)
        if not required_fields.issubset(reader.fieldnames or []):
            raise ValueError(f"{path.name} must contain {', '.join(sorted(required_fields))}")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"{path.name} contains a malformed row")
        return rows


def parse_slice_numbers(text, count):
    """Accept individual indices and inclusive ranges separated by spaces or commas."""
    numbers = set()
    for token in text.replace(",", " ").split():
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", token):
            raise ValueError("Enter slice numbers or ranges, for example 0, 4, 8-10.")
        first, _, last = token.partition("-")
        start, stop = int(first), int(last or first)
        if not 0 <= start <= stop < count:
            raise ValueError(f"Enter ascending ranges within slice indices 0–{count - 1}.")
        numbers.update(range(start, stop + 1))
    return sorted(numbers)


def retained_slices(count, selected):
    """Find the retained indices and a regular step if they lie on one grid."""
    removed = set(selected)
    remaining = [index for index in range(count) if index not in removed]
    if len(remaining) < 2:
        raise ValueError("Keep at least two slices, or choose Delete scan.")
    step = remaining[1] - remaining[0]
    regular = all(right - left == step for left, right in zip(remaining, remaining[1:]))
    return remaining, step if regular else 1, not regular


def remove_slices(image, axis, selected):
    """Preserve raw intensities and adjust the NIfTI forms for the retained grid."""
    import numpy as np

    remaining, step, compacted = retained_slices(image.shape[axis], selected)
    voxels = np.take(image.dataobj.get_unscaled(), remaining, axis=axis)
    edited = type(image)(voxels, None, header=image.header.copy(), extra=image.extra)

    transform = np.eye(4)
    transform[axis, 3] = remaining[0]
    transform[axis, axis] = step
    for read_form, write_form in ((image.get_qform, edited.set_qform), (image.get_sform, edited.set_sform)):
        affine, code = read_form(coded=True)
        if code:
            write_form(affine @ transform, code=int(code))
    if not image.header["sform_code"] and not image.header["qform_code"]:
        edited.set_sform(image.affine @ transform, code=2)
    zooms = list(image.header.get_zooms())
    zooms[axis] *= step
    edited.header.set_zooms(zooms)
    edited.header["slice_code"] = 0
    edited.header["slice_start"] = 0
    edited.header["slice_end"] = 0
    edited.header["slice_duration"] = 0
    edited.header.set_slope_inter(image.dataobj.slope, image.dataobj.inter)
    return edited, compacted


def display_review(image, scan, axis, flagged, reasons, progress):
    """Show the stored slices and return the action selected in the window."""
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np
    from matplotlib.widgets import Button, Slider, TextBox

    planes = np.moveaxis(image.get_fdata(dtype=np.float32, caching="unchanged"), axis, 0)
    count = len(planes)
    initial = flagged[0] if flagged else 0
    x_spacing, y_spacing = np.delete(nib.affines.voxel_sizes(image.affine), axis)
    fig, ax = plt.subplots(figsize=(10, 8))
    fig.subplots_adjust(left=0.07, right=0.93, top=0.83, bottom=0.34)
    filename = scan.name if len(scan.name) <= 100 else f"{scan.name[:70]}…{scan.name[-29:]}"
    fig.suptitle(f"{progress}\n{filename}")
    ax.set_axis_off()
    view = ax.imshow(
        planes[initial].T, cmap="gray", vmin=0, vmax=80, origin="lower",
        aspect=y_spacing / x_spacing, interpolation="nearest",
    )
    slider = Slider(
        fig.add_axes([0.13, 0.275, 0.57, 0.03]), "Slice", 0, count - 1, valinit=initial, valstep=1, valfmt="%d"
    )
    next_flag = Button(fig.add_axes([0.77, 0.262, 0.18, 0.055]), "Next flagged")
    entry = TextBox(fig.add_axes([0.28, 0.192, 0.67, 0.053]), "Slices to delete ")
    status = fig.text(0.055, 0.177, "", va="top", fontsize=10)
    preview_button = Button(fig.add_axes([0.055, 0.081, 0.28, 0.049]), "Preview deletion")
    revert_button = Button(fig.add_axes([0.35, 0.081, 0.28, 0.049]), "Revert preview")
    save_button = Button(fig.add_axes([0.645, 0.081, 0.305, 0.049]), "Save slice changes")
    keep_button = Button(fig.add_axes([0.055, 0.019, 0.28, 0.049]), "Keep as is")
    delete_button = Button(fig.add_axes([0.35, 0.019, 0.28, 0.049]), "Delete scan")
    skip_button = Button(fig.add_axes([0.645, 0.019, 0.305, 0.049]), "Skip")
    decision = None
    confirm_delete = False
    visible = list(range(count))
    selected = []
    preview_text = ""

    def update_slice(value):
        position = int(value)
        index = visible[position]
        view.set_data(planes[index].T)
        description = reasons.get(index, "Flagged by validation") if index in flagged else ""
        label = f"Preview {position + 1}/{len(visible)}  |  Original slice {index}" if selected else f"Original slice {index}"
        ax.set_title(f"{label}  |  Stored axis {axis}\n{shorten(description, width=105)}")
        fig.canvas.draw_idle()

    def jump_to_flag(_event):
        positions = [position for position, index in enumerate(visible) if index in flagged]
        if positions:
            slider.set_val(next((pos for pos in positions if pos > slider.val), positions[0]))

    def show_status(message, *, confirming=False):
        nonlocal confirm_delete
        confirm_delete = confirming
        delete_button.label.set_text("Confirm scan deletion" if confirming else "Delete scan")
        status.set_text(message)
        fig.canvas.draw_idle()

    def show_stack(indices, original_index):
        nonlocal visible
        visible = indices
        slider.valmax = len(visible) - 1
        slider.ax.set_xlim(0, slider.valmax)
        position = min(range(len(visible)), key=lambda pos: abs(visible[pos] - original_index))
        slider.set_val(position)

    def finish(action, indices=()):
        nonlocal decision
        decision = action, indices
        plt.close(fig)

    def preview_deletion(_event):
        nonlocal selected, preview_text
        try:
            requested = parse_slice_numbers(entry.text, count)
            if not requested:
                raise ValueError("Enter the slice numbers to delete, for example 0, 4, 8-10.")
            remaining, _, compacted = retained_slices(count, requested)
        except ValueError as error:
            show_status(str(error))
            return
        selected, preview_text = requested, entry.text
        show_stack(remaining, visible[int(slider.val)])
        message = f"Previewing removal of {len(selected)} slices. Save or revert the preview."
        if compacted:
            message += "\nSaving closes interior gaps and shifts retained slices."
        show_status(message)

    def revert_preview(_event):
        nonlocal selected
        selected = []
        show_stack(list(range(count)), visible[int(slider.val)])
        show_status("Original stack restored. Enter original slice numbers to preview another selection.")

    def save_preview(_event):
        if selected and entry.text == preview_text:
            finish("slices_deleted", selected)
        else:
            show_status("Preview the current selection before saving.")

    def delete_scan(_event):
        if confirm_delete:
            finish("deleted")
        else:
            show_status("Remove this scan from its current location? Click Confirm scan deletion.", confirming=True)

    slider.on_changed(update_slice)
    next_flag.on_clicked(jump_to_flag)
    entry.on_text_change(lambda _text: show_status("Preview uses original slice numbers."))
    preview_button.on_clicked(preview_deletion)
    revert_button.on_clicked(revert_preview)
    save_button.on_clicked(save_preview)
    keep_button.on_clicked(lambda _event: finish("kept"))
    delete_button.on_clicked(delete_scan)
    skip_button.on_clicked(lambda _event: finish("skipped"))
    update_slice(initial)
    status.set_text("Enter zero-based numbers or ranges, such as 0, 4, 8-10.")
    try:
        plt.show(block=True)
    finally:
        plt.close(fig)
    return decision


def write_log(path, records, record):
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False) as file:
        staged = Path(file.name)
        try:
            writer = csv.DictWriter(file, fieldnames=LOG_COLUMNS)
            writer.writeheader()
            writer.writerows(records.values())
            writer.writerow(record)
            file.close()
            staged.replace(path)
        finally:
            staged.unlink(missing_ok=True)
    records[record["input_path"]] = record


def scan_version(scan):
    status = scan.stat()
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns


def apply_decision(log, records, scan, image, axis, version, action, selected):
    import nibabel as nib

    if scan_version(scan) != version:
        raise ValueError("the scan changed while it was open")
    record = {
        "input_path": str(scan),
        "decision": action,
        "slice_axis": axis,
        "output_path": str(scan),
        "deleted_slice_indices": " ".join(map(str, selected)),
    }
    if action == "kept":
        write_log(log, records, record)
        return
    if action not in {"slices_deleted", "deleted"}:
        raise ValueError(f"unknown review action {action}")
    if scan.is_symlink():
        raise ValueError("deletion requires a scan path that is a regular file")

    with TemporaryDirectory(prefix=".ct-review-", dir=scan.parent) as temp:
        staged = Path(temp) / scan.name
        rollback = Path(temp) / "original"
        if action == "slices_deleted":
            edited, compacted = remove_slices(image, axis, selected)
            record["interior_gaps_compacted"] = compacted
            nib.save(edited, staged)
            copymode(scan, staged)
        else:
            record["output_path"] = ""

        if scan_version(scan) != version:
            raise ValueError("the scan changed before the decision could be saved")
        rollback.hardlink_to(scan)
        changed = False
        try:
            if action == "slices_deleted":
                staged.replace(scan)
            else:
                scan.unlink()
            changed = True
            write_log(log, records, record)
        except BaseException:
            if changed:
                rollback.replace(scan)
            raise


def review_cases(cases, log, records):
    import nibabel as nib

    failures = 0
    for index, (scan, row) in enumerate(cases.items(), 1):
        progress = f"Review {index} of {len(cases)}"
        print(f"{progress}  {scan}", flush=True)
        try:
            version = scan_version(scan)
            image = nib.load(scan)
            if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)) or image.ndim != 3 or min(image.shape) < 2:
                raise ValueError(f"expected a 3D NIfTI with at least two voxels per axis, got {image.shape}")
            axis = int(row["slice_axis"])
            if axis not in (0, 1, 2):
                raise ValueError(f"invalid stored slice axis {axis}")
            shape = row.get("input_shape")
            if shape and shape != "x".join(map(str, image.shape)):
                raise ValueError("the scan shape differs from the validation report")
            flagged = parse_slice_numbers(row["abnormal_slice_indices"], image.shape[axis])
            reasons = {}
            for entry in row.get("abnormal_slice_reasons", "").split(" | "):
                number, _, reason = entry.partition(": ")
                if number.isdecimal():
                    reasons[int(number)] = reason
            decision = display_review(image, scan, axis, flagged, reasons, progress)
            if decision is None:
                break
            action, selected = decision
            if action != "skipped":
                apply_decision(log, records, scan, image, axis, version, action, selected)
                print(f"  Saved decision  {action.replace('_', ' ')}", flush=True)
        except (OSError, ValueError, csv.Error, nib.filebasedimages.ImageFileError) as error:
            failures += 1
            print(f"  Could not complete review: {error}", file=sys.stderr, flush=True)
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="ct_validation.csv")
    args = parser.parse_args()
    report = args.report.expanduser().resolve()
    log = report.with_name(f"{report.stem}_review.csv")
    try:
        rows = read_rows(report, {"input_path", "has_abnormal_slices", "slice_axis", "abnormal_slice_indices"})
        cases = {}
        for row in rows:
            if row["has_abnormal_slices"].strip().lower() not in {"true", "1", "yes"}:
                continue
            if not row["input_path"].strip():
                raise ValueError("a flagged row is missing its input_path")
            scan = report.parent / Path(row["input_path"]).expanduser()
            cases.setdefault(scan.parent.resolve() / scan.name, row)
        if not cases:
            print("No CTs flagged for abnormal slices.")
            return 0

        lock_path = log.with_name(f".{log.name}.lock")
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(1, f"Another review is already using {log}.\n")
            history = read_rows(log, set(LOG_COLUMNS)) if log.exists() else []
            records = {row["input_path"]: row for row in history}
            pending = {scan: row for scan, row in cases.items() if str(scan) not in records}
            if not pending:
                print(f"All flagged CTs have decisions in {log}.")
                return 0

            import matplotlib.pyplot as plt

            if plt.get_backend().lower() == "agg":
                parser.exit(1, "Matplotlib has no interactive display. Run this from a session with GUI support.\n")
            print(f"Review decisions will be saved to {log}.", flush=True)
            return review_cases(pending, log, records)
    except ImportError as error:
        parser.exit(1, f"{error}. Install dependencies with python -m pip install nibabel matplotlib.\n")
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
