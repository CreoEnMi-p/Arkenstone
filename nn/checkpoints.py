"""Versioned checkpoint I/O shared by training and inference."""

from dataclasses import asdict
from pathlib import Path

import torch

from .models import ActorCritic, ModelConfig, build_model


def save_checkpoint(path: Path, model: ActorCritic, *, seed: int, training: dict,
                    training_state: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    payload = {
        "version": 1, "model_config": asdict(model.config), "seed": seed,
        "training": training, "weights": model.state_dict(),
    }
    if training_state is not None:
        payload["training_state"] = training_state
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu", *,
                    load_training_state: bool = False) -> tuple[ActorCritic, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1:
        raise ValueError(f"unknown checkpoint version in {path}")
    model = build_model(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["weights"])
    metadata = {key: value for key, value in payload.items() if key not in ("weights", "training_state")}
    if load_training_state and "training_state" in payload:
        metadata["training_state"] = payload["training_state"]
    return model.to(device).eval(), metadata


def with_plans(model: ActorCritic, mode: str, cards: int, beam: int) -> ActorCritic:
    """Keep all backbone tensors when initializing a plan ablation."""
    from dataclasses import replace

    config = replace(model.config, plan_mode=mode, plan_cards=cards, plan_beam=beam)
    if config == model.config:
        return model
    extended = build_model(config).to(next(model.parameters()).device)
    # A change of representation starts new plan adapters. The entity weights
    # have identical keys and shapes across all three modes.
    if config.plan_mode == model.config.plan_mode:
        extended.load_state_dict(model.state_dict())
    else:
        backbone = {key: value for key, value in model.state_dict().items() if not key.startswith("plans.")}
        missing, unexpected = extended.load_state_dict(backbone, strict=False)
        if unexpected or any(not key.startswith("plans.") for key in missing):
            raise ValueError("incompatible entity backbone")
    return extended.eval()
