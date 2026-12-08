"""Shared runtime options and actor-critic loss components."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from engine.catalog_cli import add_catalog_args
from nn.models import ARCHITECTURES, COLOR_PRESETS, ModelConfig, Prediction

from .data import Batch


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    add_catalog_args(parser)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--amp", action="store_true", help="Use CUDA BF16 autocast")
    parser.add_argument("--smoke", action="store_true", help="Use a tiny configuration for end-to-end validation")
    parser.add_argument("--output-dir", type=Path, required=True)


def add_model_args(parser: argparse.ArgumentParser) -> None:
    architecture = parser.add_mutually_exclusive_group()
    architecture.add_argument("--arch", choices=ARCHITECTURES)
    architecture.add_argument("--preset", choices=COLOR_PRESETS, help="Opt in to a Color-Attention capacity preset")
    parser.add_argument("--domain-physics", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--hidden", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--n-layers", type=int)
    parser.add_argument("--n-heads", type=int)


def model_config(args: argparse.Namespace) -> ModelConfig:
    architecture = "color_attention" if args.preset else args.arch or "entity_attention"
    width, layers = COLOR_PRESETS[args.preset or "compact"] if architecture == "color_attention" else (128, 3)
    if args.smoke and args.preset is None:
        width, layers = 32, 1
    return ModelConfig(
        architecture=architecture, use_domain_physics=args.domain_physics is not False,
        hidden=args.hidden if args.hidden is not None else (64 if args.smoke else 512),
        d_model=args.d_model if args.d_model is not None else width,
        n_layers=args.n_layers if args.n_layers is not None else layers,
        n_heads=args.n_heads if args.n_heads is not None else 4,
    )


def configure_runtime(args: argparse.Namespace, parser: argparse.ArgumentParser) -> torch.device:
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not 0 <= args.seed < 2**63:
        parser.error("--seed must be between 0 and 2^63-1")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() and not args.smoke else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this PyTorch installation")
    if args.amp and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("--amp requires a CUDA device with BF16 support")
    return device


def argument_metadata(args: argparse.Namespace, source: str, device: torch.device) -> dict:
    return {"args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
            "catalog": source, "device": str(device), "torch_version": str(torch.__version__)}


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def auxiliary_losses(prediction: Prediction, batch: Batch, *,
                     score_targets: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    deadline_losses = F.binary_cross_entropy_with_logits(prediction.horizon_logits, batch.horizons, reduction="none")
    horizon = (deadline_losses * batch.horizon_valid).sum() / batch.horizon_valid.sum().clamp_min(1)
    score = (F.smooth_l1_loss(prediction.score_diff, batch.score_diffs) if score_targets is None else
             F.cross_entropy(prediction.score_diff.float(), score_targets))
    return horizon, score
