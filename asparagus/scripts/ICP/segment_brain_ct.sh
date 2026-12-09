#!/usr/bin/env bash

usage() {
    cat <<'EOF'
Usage: segment_brain_ct.sh WORKLIST.csv [--device DEVICE] [--ventricle-parts]

Run TotalSegmentator's licensed brain_structures task on each CT NIfTI.
The CSV may be headerless or start with file_path, path, or nifti_path.
Relative paths are resolved from the directory containing the CSV.

Masks are saved to TotalSegmentator/<input filename>/brain_structures/
next to each scan. Existing task outputs are skipped.
--ventricle-parts also runs the ventricle_parts task, if supported by
your installed TotalSegmentator version.
--device passes a device such as cpu, gpu, or gpu:0 to TotalSegmentator.
EOF
}

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
    usage
    exit 0
fi
if [[ $# -eq 0 ]]; then
    usage >&2
    exit 2
fi

worklist=$1
shift
tasks=(brain_structures)
device_args=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --device)
            if [[ $# -lt 2 || -z $2 || $2 == -* ]]; then
                printf 'Error: --device requires a value.\n' >&2
                exit 2
            fi
            device_args=(--device "$2")
            shift 2
            ;;
        --ventricle-parts)
            tasks=(brain_structures ventricle_parts)
            shift
            ;;
        *)
            printf 'Error: unknown option %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

for dependency in python3 TotalSegmentator; do
    if ! command -v "$dependency" >/dev/null 2>&1; then
        printf 'Error: %s is required on PATH.\n' "$dependency" >&2
        exit 1
    fi
done

path_list=$(mktemp "${TMPDIR:-/tmp}/brain-ct-worklist.XXXXXXXX") || exit 1
trap 'rm -f -- "$path_list"' EXIT

# Use the standard CSV parser for quoted paths, commas, and Windows line endings.
# NUL-delimited output preserves the exact path when read by Bash.
if ! python3 - "$worklist" >"$path_list" <<'PY'
import csv
import os
import sys

worklist = os.path.abspath(sys.argv[1])
base_dir = os.path.dirname(worklist)
headers = {"file_path", "path", "nifti_path"}
first_record = True
try:
    with open(worklist, encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        for row in reader:
            if not row or (len(row) == 1 and not row[0].strip()):
                continue
            if len(row) != 1 or "\0" in row[0]:
                raise ValueError(f"line {reader.line_num}: expected one path column")
            path = row[0]
            is_header = first_record and path.strip().lower() in headers
            first_record = False
            if not is_header:
                sys.stdout.buffer.write(os.fsencode(os.path.join(base_dir, path)) + b"\0")
except (OSError, ValueError, csv.Error) as error:
    sys.exit(f"Error reading {worklist}: {error}")
PY
then
    exit 2
fi
if [[ ! -s $path_list ]]; then
    printf 'Error: the CSV contains no scan paths.\n' >&2
    exit 2
fi

run_task() (
    local scan=$1 task=$2 output_dir=$3
    local staging_dir
    staging_dir=$(mktemp -d "$output_dir/.in-progress.XXXXXXXX") || exit 1
    trap 'rm -rf -- "$staging_dir"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    TotalSegmentator -i "$scan" -o "$staging_dir" --task "$task" "${device_args[@]}" </dev/null ||
        exit 1

    shopt -s nullglob
    local masks=("$staging_dir"/*.nii.gz)
    if [[ ${#masks[@]} -eq 0 ]]; then
        printf 'Error: %s produced no NIfTI masks.\n' "$task" >&2
        exit 1
    fi

    # Rename as a directory so a failed run leaves the task available for retry.
    # A concurrent run that already published its masks leaves a nonempty destination.
    python3 -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' \
        "$staging_dir" "$output_dir/$task"
)

completed=0
skipped=0
failed=0
while IFS= read -r -d '' scan <&3; do
    if [[ $scan != *.nii && $scan != *.nii.gz ]] || [[ ! -f $scan || ! -r $scan ]]; then
        printf 'Error: expected a readable .nii or .nii.gz file: %s\n' "$scan" >&2
        failed=$((failed + 1))
        continue
    fi

    output_dir="${scan%/*}/TotalSegmentator/${scan##*/}"
    if ! mkdir -p -- "$output_dir"; then
        failed=$((failed + 1))
        continue
    fi

    for task in "${tasks[@]}"; do
        if [[ -d $output_dir/$task ]]; then
            printf 'Skipping %s (existing output): %s\n' "$task" "$output_dir/$task"
            skipped=$((skipped + 1))
            continue
        fi

        printf 'Running %s on %s\n' "$task" "$scan"
        if run_task "$scan" "$task" "$output_dir"; then
            printf 'Saved %s\n' "$output_dir/$task"
            completed=$((completed + 1))
        else
            printf 'Error: %s failed for %s\n' "$task" "$scan" >&2
            failed=$((failed + 1))
        fi
    done
done 3<"$path_list"

printf 'Completed tasks: %d | Skipped tasks: %d | Errors: %d\n' "$completed" "$skipped" "$failed"
exit "$((failed > 0))"
