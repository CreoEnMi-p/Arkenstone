"""Export a policy checkpoint with a dynamic batch axis to standard ONNX."""

import argparse
from pathlib import Path

import torch

from engine import ACTION_COUNT
from features.plans import PLANS_PER_PLAYER

from .checkpoints import load_checkpoint
from .encoding import PHYSICS_WIDTH, RAW_WIDTH
from .models import ActorCritic, Prediction


def export_onnx(model: ActorCritic, destination: Path) -> None:
    config = model.config
    count = config.entity_rows + (2 * PLANS_PER_PLAYER if config.plan is not None else 0)
    device = next(model.parameters()).device
    tokens = torch.zeros((1, count, RAW_WIDTH + PHYSICS_WIDTH), device=device)
    tokens[:, :config.entity_rows, 0] = 1
    mask = torch.ones((1, ACTION_COUNT), dtype=torch.bool, device=device)
    names = ("tokens", "legal_mask", *Prediction._fields)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(model, (tokens, mask), destination, opset_version=17, dynamo=False,
                          input_names=names[:2], output_names=names[2:],
                          dynamic_axes={name: {0: "batch"} for name in names})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    model, _ = load_checkpoint(args.checkpoint)
    export_onnx(model, args.output)


if __name__ == "__main__":
    main()
