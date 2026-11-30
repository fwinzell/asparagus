from asparagus.scripts.FOMO27.synthetic_report_dataset import SyntheticReportDataset
from asparagus.scripts.FOMO27.synthetic_report_datamodule import SyntheticReportDataModule

import argparse
from pathlib import Path
import lightning as L
import torch


def main(config):
    """Run a simple test of the synthetic report dataset and datamodule."""
    print(f"Loading dataset from manifest: {config.manifest_path}")
    dataset = SyntheticReportDataset(config.manifest_path, split="train", feature_key=config.feature_key)
    print(f"Dataset length: {len(dataset)}")
    sample = dataset[0]
    print(f"Sample keys: {list(sample.keys())}")
    print(f"Sample scan_id: {sample['scan_id']}")
    print(f"Sample features shape: {sample['features'].shape}")
    print(f"Sample report: {sample['report'][:100]}...")

    print("\nTesting DataModule...")
    datamodule = SyntheticReportDataModule(
        manifest_path=config.manifest_path,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        feature_key=config.feature_key,
        pin_memory=config.pin_memory,
    )
    datamodule.setup(stage="fit")
    train_loader = datamodule._loader(datamodule.train_dataset, shuffle=True)
    for batch in train_loader:
        print(f"Batch scan_ids: {batch['scan_id']}")
        print(f"Batch features shape: {batch['features'].shape}")
        print(f"Batch reports: {[r[:50] + '...' for r in batch['reports']]}")
        break  # Only show the first batch for brevity


def parse_args():
    parser = argparse.ArgumentParser(description="Test SyntheticReportDataset and SyntheticReportDataModule")
    parser.add_argument("--manifest-path", type=Path, required=True, help="Path to the manifest CSV file")
    parser.add_argument("--feature-key", type=str, default="features", help="Key for features in HDF5 files")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for DataLoader")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of workers for DataLoader")
    parser.add_argument("--pin-memory", action="store_true", help="Pin memory for DataLoader")
    return parser.parse_args()

if __name__ == "__main__":
    """
        Example:
        python main.py --manifest-path /Users/filipwinzell/Datasets/FOMO27/manifest.csv 
    """
    config = parse_args()
    main(config)


