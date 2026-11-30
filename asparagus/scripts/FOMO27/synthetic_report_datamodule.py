"""Lightning data module for synthetic feature-to-report experiments."""

from pathlib import Path
from typing import Literal

import lightning as L
import torch
from torch.utils.data import DataLoader

from asparagus.scripts.FOMO27.synthetic_report_dataset import SyntheticReportDataset


def collate_synthetic_reports(batch: list[dict]) -> dict:
    """Stack equal-shaped feature arrays and preserve report text as strings."""
    return {
        "scan_id": [item["scan_id"] for item in batch],
        "features": torch.stack([item["features"] for item in batch]),
        "reports": [item["report"] for item in batch],
    }


class SyntheticReportDataModule(L.LightningDataModule):
    """Create train, validation, and test loaders from the generated manifest.

    Tokenization is intentionally left to the model/training module. Keeping
    reports as strings avoids coupling the data pipeline to a particular Qwen
    tokenizer or maximum sequence length.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        batch_size: int = 1,
        num_workers: int = 0,
        feature_key: str = "features",
        pin_memory: bool = False,
    ):
        super().__init__()
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        if num_workers < 0:
            raise ValueError("num_workers cannot be negative")
        self.manifest_path = Path(manifest_path)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.feature_key = feature_key
        self.pin_memory = pin_memory

    def setup(self, stage: Literal["fit", "validate", "test", "predict"] | None = None) -> None:
        if stage in (None, "fit", "validate"):
            self.train_dataset = SyntheticReportDataset(self.manifest_path, "train", self.feature_key)
            self.val_dataset = SyntheticReportDataset(self.manifest_path, "val", self.feature_key)
        if stage in (None, "test"):
            self.test_dataset = SyntheticReportDataset(self.manifest_path, "test", self.feature_key)

    def _loader(self, dataset: SyntheticReportDataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.num_workers > 0,
            collate_fn=collate_synthetic_reports,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, shuffle=False)

    def test_dataloader(self) -> DataLoader:
        return self._loader(self.test_dataset, shuffle=False)
