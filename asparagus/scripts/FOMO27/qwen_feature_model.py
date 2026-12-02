"""Load Qwen 3 or Qwen3.5 with a feature projector and LoRA adapters.

This module only assembles the components. The report-generation forward pass,
loss masking, and optimizer are intentionally left to the trainer implementation.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


DEFAULT_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
)
QWEN35_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "out_proj",
)
DTYPE_OPTIONS = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


class FeatureProjector(nn.Module):
    """Apply an MLP independently to each spatial feature vector."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_dims: Sequence[int] = (),
        activation: str = "gelu",
        dropout: float = 0.0,
    ):
        super().__init__()
        if input_dim < 1 or output_dim < 1 or any(width < 1 for width in hidden_dims):
            raise ValueError("input_dim, output_dim, and hidden layer widths must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        activation_layers = {
            "gelu": nn.GELU,
            "relu": nn.ReLU,
            "silu": nn.SiLU,
        }
        if activation not in activation_layers:
            raise ValueError(f"activation must be one of {sorted(activation_layers)}")

        widths = [input_dim, *hidden_dims, output_dim]
        layers: list[nn.Module] = []
        for layer_index, (in_width, out_width) in enumerate(zip(widths, widths[1:])):
            layers.append(nn.Linear(in_width, out_width))
            if layer_index < len(widths) - 2:
                layers.append(activation_layers[activation]())
                if dropout:
                    layers.append(nn.Dropout(dropout))
        self.network = nn.Sequential(*layers)
        self.input_dim = input_dim
        self.output_dim = output_dim

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.input_dim:
            raise ValueError(f"Expected final feature dimension {self.input_dim}, got {features.shape[-1]}")
        return self.network(features)


class QwenFeatureReportModel(nn.Module):
    """Qwen causal LM plus a per-location feature-to-embedding MLP."""

    def __init__(self, qwen: nn.Module, feature_dim: int, mlp_hidden_dims: Sequence[int] = (), activation: str = "gelu", dropout: float = 0.0):
        super().__init__()
        text_config = getattr(qwen.config, "text_config", qwen.config)
        hidden_size = getattr(text_config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Could not find hidden_size in the loaded model config")
        self.qwen = qwen
        self.feature_projector = FeatureProjector(
            input_dim=feature_dim,
            output_dim=hidden_size,
            hidden_dims=mlp_hidden_dims,
            activation=activation,
            dropout=dropout,
        )

    def project_features(self, features: torch.Tensor) -> torch.Tensor:
        """Project ``(batch, x, y, z, d)`` features to Qwen embedding width."""
        embedding_dtype = self.qwen.get_input_embeddings().weight.dtype
        projector_dtype = next(self.feature_projector.parameters()).dtype
        return self.feature_projector(features.to(dtype=projector_dtype)).to(dtype=embedding_dtype)

    @property
    def hidden_size(self) -> int:
        return self.feature_projector.output_dim


def load_qwen_feature_report_model(
    model_path: str | Path,
    feature_dim: int,
    mlp_hidden_dims: Sequence[int] = (),
    activation: str = "gelu",
    dropout: float = 0.0,
    dtype: str = "bfloat16",
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    lora_target_modules: Sequence[str] | None = None,
    gradient_checkpointing: bool = False,
) -> tuple[QwenFeatureReportModel, object]:
    """Load a local Qwen checkpoint, discard unused vision weights, and add LoRA.

    ``model_path`` must point to a local Transformers model directory containing
    the model configuration, weights, and tokenizer files. Hub access is
    disabled for both loads. The tokenizer is kept separate so the trainer can
    control prompt formatting, padding, and target-label masking.
    """
    if dtype not in DTYPE_OPTIONS:
        raise ValueError(f"dtype must be one of {sorted(DTYPE_OPTIONS)}")
    if lora_rank < 1 or lora_alpha < 1:
        raise ValueError("lora_rank and lora_alpha must be positive")
    model_path = Path(model_path).expanduser().resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Local model directory not found: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    if config.model_type == "qwen3_5":
        # Qwen3.5 stores its text decoder and vision tower in one checkpoint.
        # We use the multimodal class to load the checkpoint, then drop the
        # unused image encoder because this task supplies precomputed features.
        try:
            from transformers import AutoModelForMultimodalLM
        except ImportError as error:
            raise ImportError(
                "Qwen3.5 needs a Transformers release with AutoModelForMultimodalLM; "
                "install the report-generation extra from this project."
            ) from error
        qwen = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            dtype=DTYPE_OPTIONS[dtype],
            local_files_only=True,
        )
        if not hasattr(qwen, "model") or not hasattr(qwen.model, "visual"):
            raise TypeError("Loaded Qwen3.5 model does not expose the expected model.visual module")
        qwen.model.visual = None
        default_targets = QWEN35_LORA_TARGETS
    elif config.model_type == "qwen3":
        qwen = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=DTYPE_OPTIONS[dtype],
            local_files_only=True,
        )
        default_targets = DEFAULT_LORA_TARGETS
    else:
        raise ValueError(f"Unsupported model_type '{config.model_type}'; expected 'qwen3' or 'qwen3_5'")

    selected_targets = tuple(lora_target_modules) if lora_target_modules is not None else default_targets
    if not selected_targets:
        raise ValueError("lora_target_modules cannot be empty")
    if gradient_checkpointing:
        qwen.gradient_checkpointing_enable()
        qwen.config.use_cache = False

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(selected_targets),
        bias="none",
    )
    qwen = get_peft_model(qwen, lora_config)

    model = QwenFeatureReportModel(
        qwen=qwen,
        feature_dim=feature_dim,
        mlp_hidden_dims=mlp_hidden_dims,
        activation=activation,
        dropout=dropout,
    )
    return model, tokenizer


def _parse_widths(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    return tuple(int(width.strip()) for width in value.split(","))


def main() -> None:
    parser = argparse.ArgumentParser(description="Load Qwen 3/Qwen3.5, a feature projector, and LoRA adapters.")
    parser.add_argument("--model-path", type=Path, required=True, help="Local Transformers model directory (Hub access is disabled).")
    parser.add_argument("--feature-dim", type=int, default=1024, help="Input feature channel dimension d.")
    parser.add_argument("--mlp-hidden-dims", default="", help="Comma-separated MLP hidden widths; empty means one linear layer.")
    parser.add_argument("--activation", choices=("gelu", "relu", "silu"), default="gelu")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--dtype", choices=tuple(DTYPE_OPTIONS), default="bfloat16")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora-target-modules",
        default=None,
        help="Comma-separated LoRA targets; defaults are selected for the detected Qwen family.",
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()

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
    print(f"Loaded local model from {args.model_path}")
    print(f"Tokenizer vocabulary size: {len(tokenizer)}")
    print(f"Feature projection: {args.feature_dim} -> {model.hidden_size}")
    model.qwen.print_trainable_parameters()
    projector_params = sum(parameter.numel() for parameter in model.feature_projector.parameters())
    print(f"Trainable projector parameters: {projector_params:,}")


if __name__ == "__main__":
    main()
