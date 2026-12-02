"""Train Qwen 3 or Qwen3.5 with projected 3D features for report generation."""

import argparse
import importlib.metadata
import json
import platform
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback
from torch.nn.utils.rnn import pad_sequence

from asparagus.scripts.FOMO27.qwen_feature_model import load_qwen_feature_report_model
from asparagus.scripts.FOMO27.synthetic_report_datamodule import SyntheticReportDataModule


class QwenReportTrainingModule(L.LightningModule):
    """Lightning module for teacher-forced causal language-model training."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.0,
        max_report_tokens: int = 256,
    ):
        super().__init__()
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        if max_report_tokens < 2:
            raise ValueError("max_report_tokens must be at least 2")
        if tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must have a pad_token_id")
        self.model = model
        self.tokenizer = tokenizer
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_report_tokens = max_report_tokens
        self.save_hyperparameters(ignore=["model", "tokenizer"])

    def _encode_reports(self, reports: list[str], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        sequences = []
        eos_token_id = self.tokenizer.eos_token_id
        for report in reports:
            token_ids = self.tokenizer.encode(report, add_special_tokens=False)
            if eos_token_id is not None:
                token_ids = token_ids[: self.max_report_tokens - 1] + [eos_token_id]
            else:
                token_ids = token_ids[: self.max_report_tokens]
            if not token_ids:
                raise ValueError("Encountered an empty report after tokenization")
            sequences.append(torch.tensor(token_ids, dtype=torch.long))

        padded_ids = pad_sequence(
            sequences,
            batch_first=True,
            padding_value=self.tokenizer.pad_token_id,
        ).to(device)
        lengths = torch.tensor([len(sequence) for sequence in sequences], device=device)
        positions = torch.arange(padded_ids.shape[1], device=device).unsqueeze(0)
        text_attention_mask = (positions < lengths.unsqueeze(1)).long()
        return padded_ids, text_attention_mask

    def _shared_step(self, batch: dict, stage: str) -> torch.Tensor:
        features = batch["features"]
        if features.ndim != 5:
            raise ValueError(f"Expected features shaped (B, X, Y, Z, d), got {tuple(features.shape)}")

        token_ids, text_attention_mask = self._encode_reports(batch["reports"], features.device)
        text_embeddings = self.model.qwen.get_input_embeddings()(token_ids)
        feature_embeddings = self.model.project_features(features).reshape(features.shape[0], -1, self.model.hidden_size)

        input_embeddings = torch.cat((feature_embeddings, text_embeddings), dim=1)
        feature_attention_mask = torch.ones(
            (features.shape[0], feature_embeddings.shape[1]),
            dtype=text_attention_mask.dtype,
            device=features.device,
        )
        attention_mask = torch.cat((feature_attention_mask, text_attention_mask), dim=1)

        labels = torch.full(
            attention_mask.shape,
            fill_value=-100,
            dtype=torch.long,
            device=features.device,
        )
        labels[:, feature_embeddings.shape[1] :] = token_ids.masked_fill(text_attention_mask == 0, -100)

        # A causal LM's logits at position t predict the label at t + 1. Keep
        # only positions predicting report tokens: the final feature-prefix
        # position predicts report token 0, followed by each prior report
        # position predicting the next token. Avoiding logits for the 1,728
        # feature positions saves substantial memory with Qwen's large vocab.
        prefix_length = feature_embeddings.shape[1]
        report_length = token_ids.shape[1]
        logits_positions = torch.arange(
            prefix_length - 1,
            prefix_length + report_length - 1,
            device=features.device,
        )
        report_targets = token_ids.masked_fill(text_attention_mask == 0, -100)

        output = self.model.qwen(
            inputs_embeds=input_embeddings,
            attention_mask=attention_mask,
            labels=labels,
            shift_labels=report_targets,
            logits_to_keep=logits_positions,
            use_cache=False,
        )
        loss = output.loss
        self.log(
            f"{stage}/loss",
            loss,
            on_step=(stage == "train"),
            on_epoch=True,
            prog_bar=(stage == "train"),
            batch_size=features.shape[0],
            sync_dist=True,
        )
        return loss

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "train")

    def validation_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        trainable_parameters = [parameter for parameter in self.parameters() if parameter.requires_grad]
        if not trainable_parameters:
            raise RuntimeError("The model has no trainable parameters")
        return torch.optim.AdamW(
            trainable_parameters,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )


class TrainingCostCallback(Callback):
    """Write fit wall time and estimated allocated GPU-hours as JSON."""

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.start_time = None

    def on_train_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        self.start_time = time.perf_counter()

    def on_train_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self.start_time is None or not trainer.is_global_zero:
            return
        elapsed_seconds = time.perf_counter() - self.start_time
        is_gpu_run = trainer.strategy.root_device.type in {"cuda", "mps"}
        gpu_count = trainer.num_devices * trainer.num_nodes if is_gpu_run else 0
        result = {
            "train_wall_seconds": elapsed_seconds,
            "train_wall_hours": elapsed_seconds / 3600,
            "device_type": trainer.strategy.root_device.type,
            "gpu_count": gpu_count,
            "allocated_gpu_hours": elapsed_seconds * gpu_count / 3600,
            "global_step": trainer.global_step,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "training_cost.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"Training wall time: {result['train_wall_hours']:.4f} hours")
        print(f"Allocated GPU-hours: {result['allocated_gpu_hours']:.4f}")


def _parse_widths(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    return tuple(int(width.strip()) for width in value.split(","))


def _create_run_dir(output_root: Path) -> tuple[str, Path]:
    """Create a unique UTC timestamped run directory under ``output_root``."""
    output_root = output_root.expanduser().resolve()
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_id, run_dir


def _package_version(package_name: str) -> str | None:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _write_run_config(args: argparse.Namespace, run_id: str, run_dir: Path, model: torch.nn.Module) -> Path:
    """Save requested settings and resolved run metadata before training."""
    arguments = vars(args).copy()
    for path_key in ("manifest", "model_path", "output_dir"):
        arguments[path_key] = str(Path(arguments[path_key]).expanduser().resolve())

    visible_gpus = []
    if torch.cuda.is_available():
        visible_gpus = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]

    qwen_config = model.qwen.config
    peft_configs = getattr(model.qwen, "peft_config", {})
    active_peft_config = next(iter(peft_configs.values()), None)
    lora_settings = None
    if active_peft_config is not None:
        lora_settings = {
            "rank": getattr(active_peft_config, "r", None),
            "alpha": getattr(active_peft_config, "lora_alpha", None),
            "dropout": getattr(active_peft_config, "lora_dropout", None),
            "target_modules": getattr(active_peft_config, "target_modules", None),
            "bias": getattr(active_peft_config, "bias", None),
            "task_type": getattr(active_peft_config, "task_type", None),
        }
    run_config = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_dir": str(run_dir),
        "arguments": arguments,
        "model": {
            "model_type": getattr(qwen_config, "model_type", None),
            "model_config": qwen_config.to_dict(),
            "feature_projector_input_dim": model.feature_projector.input_dim,
            "feature_projector_output_dim": model.feature_projector.output_dim,
            "feature_projector_hidden_dims": _parse_widths(args.mlp_hidden_dims),
            "feature_projector_trainable_parameters": sum(
                parameter.numel() for parameter in model.feature_projector.parameters() if parameter.requires_grad
            ),
            "lora": lora_settings,
        },
        "data": {
            "manifest_path": arguments["manifest"],
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "feature_key": "features",
            "train_split": "train",
            "validation_split": None if args.skip_validation else "val",
        },
        "trainer": {
            "accelerator": args.accelerator,
            "devices": args.devices,
            "precision": args.precision,
            "max_steps": args.max_steps,
            "max_epochs": -1,
            "limit_val_batches": 0 if args.skip_validation else 1.0,
            "check_val_every_n_epoch": 1,
            "gradient_accumulation_steps": 1,
            "logger": False,
            "checkpointing": False,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "lightning": _package_version("lightning"),
            "transformers": _package_version("transformers"),
            "peft": _package_version("peft"),
            "cuda_available": torch.cuda.is_available(),
            "visible_gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
            "visible_gpus": visible_gpus,
        },
    }
    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(run_config, indent=2, default=str) + "\n", encoding="utf-8")
    return config_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a Qwen report generator from precomputed MRI features.")
    parser.add_argument("--manifest", type=Path, required=True, help="Path to the generated manifest.csv.")
    parser.add_argument("--model-path", type=Path, required=True, help="Local Transformers model directory; Hub access is disabled.")
    parser.add_argument("--feature-dim", type=int, default=1)
    parser.add_argument("--mlp-hidden-dims", default="", help="Comma-separated projector widths; empty means linear projection.")
    parser.add_argument("--activation", choices=("gelu", "relu", "silu"), default="gelu")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default=None,
        help="Comma-separated LoRA targets; defaults are selected for the detected Qwen family.",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--max-report-tokens", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=100, help="Fixed optimizer-step budget for cost comparisons.")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", choices=("auto", "cpu", "gpu", "mps"), default="auto")
    parser.add_argument("--precision", default="bf16-mixed")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for projector initialization, data-loader workers, and training.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/qwen3_report"), help="Parent directory for timestamped run folders.")
    args = parser.parse_args()
    if args.max_steps < 1:
        raise SystemExit("--max-steps must be at least 1")

    L.seed_everything(args.seed, workers=True)

    model, tokenizer = load_qwen_feature_report_model(
        model_path=args.model_path,
        feature_dim=args.feature_dim,
        mlp_hidden_dims=_parse_widths(args.mlp_hidden_dims),
        activation=args.activation,
        dropout=args.dropout,
        dtype=args.dtype,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        lora_target_modules=(
            tuple(module.strip() for module in args.lora_target_modules.split(",") if module.strip())
            if args.lora_target_modules
            else None
        ),
        gradient_checkpointing=args.gradient_checkpointing,
    )
    data_module = SyntheticReportDataModule(
        manifest_path=args.manifest,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.accelerator == "gpu",
    )
    training_module = QwenReportTrainingModule(
        model=model,
        tokenizer=tokenizer,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_report_tokens=args.max_report_tokens,
    )

    run_id, run_dir = _create_run_dir(args.output_dir)
    config_path = _write_run_config(args, run_id, run_dir, model)
    print(f"Run ID: {run_id}")
    print(f"Run directory: {run_dir}")
    print(f"Run configuration: {config_path}")

    trainer = L.Trainer(
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        max_steps=args.max_steps,
        max_epochs=-1,
        limit_val_batches=0 if args.skip_validation else 1.0,
        check_val_every_n_epoch=1,
        logger=False,
        enable_checkpointing=False,
        callbacks=[TrainingCostCallback(run_dir)],
        default_root_dir=run_dir,
        log_every_n_steps=1,
        enable_progress_bar=True,
    )
    trainer.fit(training_module, datamodule=data_module)

    # Save the compact trainable pieces without duplicating frozen Qwen weights.
    if trainer.is_global_zero:
        model.qwen.save_pretrained(run_dir / "lora_adapter")
        torch.save(model.feature_projector.state_dict(), run_dir / "feature_projector.pt")
        tokenizer.save_pretrained(run_dir / "tokenizer")
        print(f"Saved LoRA adapter, projector, and tokenizer under {run_dir}")


if __name__ == "__main__":
    """
    Examples:
    python -m asparagus.scripts.FOMO27.train_qwen3_report \
            --manifest /Users/filipwinzell/Datasets/FOMO27/manifest.csv \
            --model-path /Users/filipwinzell/Python/P1/huggingface/models/Qwen3.5-4B \
            --accelerator mps \
            --devices 1 \
            --dtype float32 \
            --precision 32-true \
            --output-dir /Users/filipwinzell/Python/P1/asparagus_models/FOMO27/qwen3-report 


    python -m asparagus.scripts.FOMO27.train_qwen3_report \
            --manifest /users/people/filwin_r/data/FOMO27/synth10k_d_1024/manifest.csv \
            --model-path /users/people/filwin_r/huggingface/models/Qwen3.5-2B \
            --feature-dim 1024 \
            --output-dir /users/people/filwin_r/output/asparagus_models/FOMO27/qwen3-report \
    """
    main()
