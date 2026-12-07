"""Versioned checkpoint I/O shared by training and inference."""

from dataclasses import asdict
from pathlib import Path

import torch

from .models import ActorCritic, ModelConfig, build_model


def save_checkpoint(path: Path, model: ActorCritic, *, seed: int, training: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "version": 1, "model_config": asdict(model.config), "seed": seed,
        "training": training, "weights": model.state_dict(),
    }, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[ActorCritic, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1:
        raise ValueError(f"unknown checkpoint version in {path}")
    model = build_model(ModelConfig(**payload["model_config"]))
    model.load_state_dict(payload["weights"])
    metadata = {key: value for key, value in payload.items() if key != "weights"}
    return model.to(device).eval(), metadata
