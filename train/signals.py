"""Optional Gumbel-AZ supervision and inference-weight averaging."""

from dataclasses import dataclass, replace
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from engine import ACTION_COUNT
from nn.encoding import PLAYER_START
from nn.models import SCORE_BINS, SCORE_LIMIT, build_model

from .data import IGNORE_TARGET


@dataclass(frozen=True)
class Signals:
    wdl: bool = False
    hl_gauss: bool = False
    ownership_weight: float = 0.0
    opp_policy_weight: float = 0.0
    search_value_weight: float = 0.0
    fast_policy_weight: float = 0.0
    replay_window_scale: float = 0.0
    ema_decay: float = 0.0


EXPERIMENT = Signals(wdl=True, hl_gauss=True, ownership_weight=0.25, replay_window_scale=4.0, ema_decay=0.995)


def configure_distributions(model, options: Signals):
    config = replace(model.config, wdl=options.wdl, hl_gauss=options.hl_gauss)
    if config == model.config:
        return model
    # Keep the existing backbone and RNG stream for warm starts and paired ablations.
    with torch.random.fork_rng(devices=[]):
        updated = build_model(config).to(next(model.parameters()).device)
    weights = updated.state_dict()
    for name, value in model.state_dict().items():
        if weights[name].shape == value.shape:
            weights[name] = value
    updated.load_state_dict(weights)
    return updated


def value_loss(prediction, outcomes, search_values, *, wdl: bool, weight: float):
    prediction = prediction.float()
    if not weight:
        if wdl:
            return F.cross_entropy(prediction, outcomes.long() + 1)
        return F.mse_loss(prediction, outcomes)
    searched = torch.where(search_values.isfinite(), search_values.clamp(-1, 1), outcomes)
    if not wdl:
        return F.mse_loss(prediction, outcomes.lerp(searched, weight))
    absolute = searched.abs()
    soft = torch.stack(((-searched).relu(), 1 - absolute, searched.relu()), dim=-1)
    return F.cross_entropy(prediction, F.one_hot(outcomes.long() + 1, 3).float().lerp(soft, weight))


def score_distribution(scores):
    """A Gaussian with one bin of standard deviation, with tails in the outer bins."""
    width = 2 * SCORE_LIMIT / (SCORE_BINS - 1)
    edges = torch.linspace(-SCORE_LIMIT + width / 2, SCORE_LIMIT - width / 2, SCORE_BINS - 1,
                           device=scores.device, dtype=torch.float32)
    centered = edges - scores.float().clamp(-SCORE_LIMIT, SCORE_LIMIT).unsqueeze(-1)
    cdf = (1 + torch.erf(centered / (width * sqrt(2)))) * 0.5
    return torch.diff(F.pad(cdf, (1, 0)), append=torch.ones_like(cdf[..., :1]))


def masked_class_loss(logits, labels):
    labels = labels.long().flatten()
    total = F.cross_entropy(logits.float().flatten(end_dim=-2), labels,
                            ignore_index=IGNORE_TARGET, reduction="sum")
    return total / (labels != IGNORE_TARGET).sum().clamp_min(1)


class RolloutHeads(nn.Module):
    """Training-only heads stored in training state, outside the inference model."""

    def __init__(self, model_config, options: Signals):
        super().__init__()
        entity_model = model_config.architecture != "mlp"
        if options.ownership_weight and not entity_model:
            raise ValueError("ownership supervision requires an entity model; set --ownership-weight 0 for MLP")
        width = model_config.d_model if entity_model else model_config.hidden
        self.ownership = nn.Linear(width, 3) if options.ownership_weight else None
        self.opponent = nn.Linear(width, ACTION_COUNT) if options.opp_policy_weight else None

    def forward(self, context, entities):
        ownership = self.ownership(entities[:, :PLAYER_START]) if self.ownership is not None else None
        opponent = self.opponent(context) if self.opponent is not None else None
        return ownership, opponent


@torch.no_grad()
def update_ema(ema, model, decay: float) -> None:
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
