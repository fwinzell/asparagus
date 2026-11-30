"""PyTorch dataset for the synthetic HDF5 feature/report dataset."""

import csv
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset


class SyntheticReportDataset(Dataset):
    """Load HDF5 feature arrays and plain-text reports via ``manifest.csv``.

    The manifest paths are resolved relative to the manifest's directory, as
    written by ``generate_synthetic_report_data.py``. Features are returned in
    their stored ``(12, 12, 12, d)`` layout; the model can choose how to arrange
    or project the spatial tokens.
    """

    def __init__(self, manifest_path: str | Path, split: str, feature_key: str = "features"):
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.root_dir = self.manifest_path.parent
        self.feature_key = feature_key
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be one of: train, val, test")
        if not self.manifest_path.is_file():
            raise FileNotFoundError(f"Manifest not found: {self.manifest_path}")

        with self.manifest_path.open(newline="", encoding="utf-8") as manifest_file:
            reader = csv.DictReader(manifest_file)
            required_columns = {"scan_id", "feature_path", "report_path", "split"}
            missing_columns = required_columns.difference(reader.fieldnames or [])
            if missing_columns:
                raise ValueError(f"Manifest is missing required columns: {sorted(missing_columns)}")
            self.records = [row for row in reader if row["split"] == split]

        if not self.records:
            raise ValueError(f"No records found for split '{split}' in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index]
        feature_path = self.root_dir / record["feature_path"]
        report_path = self.root_dir / record["report_path"]

        # Open and close per item so each DataLoader worker owns its file handle.
        with h5py.File(feature_path, "r") as h5_file:
            if self.feature_key not in h5_file:
                raise KeyError(f"Dataset '{self.feature_key}' not found in {feature_path}")
            features = torch.from_numpy(h5_file[self.feature_key][...]).to(dtype=torch.float32)

        report = report_path.read_text(encoding="utf-8").strip()
        return {
            "scan_id": record["scan_id"],
            "features": features,
            "report": report,
        }
