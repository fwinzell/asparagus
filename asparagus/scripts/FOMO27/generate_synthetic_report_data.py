"""Generate synthetic feature/report pairs for report-generation pipeline tests.

The generated features are independent random noise. The reports are synthetic
template text and are not clinically meaningful or associated with the features.
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np


REPORT_TEMPLATES = (
    "FINDINGS: The brain parenchyma demonstrates no focal signal abnormality. "
    "The ventricles and extra-axial spaces are within expected limits.\n\n"
    "IMPRESSION: No acute intracranial abnormality.",
    "FINDINGS: Gray-white matter differentiation is maintained. No mass effect, "
    "midline shift, or hydrocephalus is identified.\n\n"
    "IMPRESSION: No acute intracranial finding.",
    "FINDINGS: No focal lesion or abnormal parenchymal signal is described. "
    "The visualized ventricles are normal in caliber.\n\n"
    "IMPRESSION: Unremarkable synthetic brain MRI report.",
    "FINDINGS: The brain parenchyma and ventricular system are unremarkable "
    "in this synthetic example.\n\n"
    "IMPRESSION: No acute finding in this synthetic example.",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate random 12x12x12xd HDF5 features and synthetic text reports."
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory where features/, reports/, and manifest.csv are written.")
    parser.add_argument("--num-scans", type=int, default=1000, help="Number of scan records to generate (default: 1000).")
    parser.add_argument("--d", type=int, default=1, help="Feature channel dimension (default: 1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for features, reports, and split assignment.")
    parser.add_argument("--train-fraction", type=float, default=0.8, help="Training fraction (default: 0.8).")
    parser.add_argument("--val-fraction", type=float, default=0.1, help="Validation fraction (default: 0.1); remainder is test.")
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing output directory.")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_scans < 1:
        raise SystemExit("--num-scans must be at least 1")
    if args.d < 1:
        raise SystemExit("--d must be at least 1")
    if args.train_fraction <= 0 or args.val_fraction < 0 or args.train_fraction + args.val_fraction >= 1:
        raise SystemExit("Fractions must satisfy train > 0, val >= 0, and train + val < 1")
    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"Output directory is not empty: {args.output_dir} (pass --overwrite to proceed)")

    features_dir = args.output_dir / "features"
    reports_dir = args.output_dir / "reports"
    features_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    indices = rng.permutation(args.num_scans)
    n_train = int(args.num_scans * args.train_fraction)
    n_val = int(args.num_scans * args.val_fraction)
    splits = np.full(args.num_scans, "test", dtype=object)
    splits[indices[:n_train]] = "train"
    splits[indices[n_train : n_train + n_val]] = "val"

    manifest_path = args.output_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as manifest_file:
        writer = csv.DictWriter(manifest_file, fieldnames=["scan_id", "feature_path", "report_path", "split"])
        writer.writeheader()
        for i in range(args.num_scans):
            scan_id = f"scan_{i:05d}"
            feature_path = features_dir / f"{scan_id}.h5"
            report_path = reports_dir / f"{scan_id}.txt"

            features = rng.standard_normal((12, 12, 12, args.d), dtype=np.float32)
            with h5py.File(feature_path, "w") as h5_file:
                h5_file.create_dataset("features", data=features, compression="gzip", compression_opts=1)
                h5_file.attrs["scan_id"] = scan_id
                h5_file.attrs["synthetic"] = True

            report = REPORT_TEMPLATES[int(rng.integers(len(REPORT_TEMPLATES)))]
            report_path.write_text(report + "\n", encoding="utf-8")
            writer.writerow(
                {
                    "scan_id": scan_id,
                    "feature_path": str(feature_path.relative_to(args.output_dir)),
                    "report_path": str(report_path.relative_to(args.output_dir)),
                    "split": splits[i],
                }
            )

    print(f"Generated {args.num_scans} records in {args.output_dir}")
    print(f"Feature shape: (12, 12, 12, {args.d}); manifest: {manifest_path}")


if __name__ == "__main__":
    main()
