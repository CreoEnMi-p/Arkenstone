"""Masked MLP baseline and permutation-equivariant entity policy."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from engine import ACTION_COUNT, Action
from features.plans import MAX_PLAN_CARDS, PLANS_PER_PLAYER, PlanConfig

from .plan_encoding import PLAN_CARDS, PLAN_FEATURES, PLAN_FEATURE_WIDTH, PLAN_FIRST

from .encoding import (
    BANK_SLOT, NOBLE_START, OPP_RESERVE_START, PHYSICS_WIDTH, PLAYER_START, RAW_WIDTH,
    SELF_RESERVE_START, TOKEN_COUNT, TOKEN_KINDS,
)

HORIZONS = (1, 2, 3, 5, 8)
ARCHITECTURES = ("mlp", "entity_attention")
PLAN_MODES = ("off", "features", "attention")


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "entity_attention"
    use_domain_physics: bool = True
    hidden: int = 512
    d_model: int = 128
    n_layers: int = 3
    n_heads: int = 4
    plan_mode: str = "off"
    plan_cards: int = 4
    plan_beam: int = 6

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"unknown architecture: {self.architecture}")
        if min(self.hidden, self.d_model, self.n_layers, self.n_heads) < 1 or self.d_model % self.n_heads:
            raise ValueError("model dimensions must be positive and d_model divisible by n_heads")
        if self.plan_mode not in PLAN_MODES or (self.plan_mode != "off" and self.architecture != "entity_attention"):
            raise ValueError("plan features require entity_attention and a valid plan mode")
        PlanConfig(self.plan_cards, self.plan_beam)

    @property
    def plan_config(self) -> PlanConfig:
        return PlanConfig(self.plan_cards, self.plan_beam)

    @property
    def plan(self) -> PlanConfig | None:
        return None if self.plan_mode == "off" else self.plan_config

    @property
    def physics_enabled(self) -> bool:
        return self.architecture == "entity_attention" and self.use_domain_physics


class Prediction(NamedTuple):
    logits: torch.Tensor
    value: torch.Tensor
    horizon_logits: torch.Tensor
    score_diff: torch.Tensor


class OutcomeHeads(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.value_head = nn.Linear(width, 1)
        self.horizon_head = nn.Linear(width, 2 * len(HORIZONS))
        self.score_diff_head = nn.Linear(width, 1)

    def forward(self, context: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor) -> Prediction:
        horizon = self.horizon_head(context).float().reshape(-1, 2, len(HORIZONS))
        # Positive increments guarantee cumulative probabilities across deadlines.
        base, increments = horizon[..., :1], F.softplus(horizon[..., 1:])
        horizon = torch.cat((base, base + increments.cumsum(dim=-1)), dim=-1)
        return Prediction(
            logits.float().masked_fill(~mask, -torch.inf),
            self.value_head(context).float().squeeze(-1).tanh(),
            horizon,
            self.score_diff_head(context).float().squeeze(-1),
        )


class MLPActorCritic(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = nn.Sequential(
            nn.Linear(TOKEN_COUNT * RAW_WIDTH, config.hidden), nn.Tanh(),
            nn.Linear(config.hidden, config.hidden), nn.Tanh(),
        )
        self.policy = nn.Linear(config.hidden, ACTION_COUNT)
        self.outcomes = OutcomeHeads(config.hidden)

    def forward(self, tokens: torch.Tensor, legal_mask: torch.Tensor) -> Prediction:
        context = self.backbone(tokens[..., :RAW_WIDTH].flatten(1))
        return self.outcomes(context, self.policy(context), legal_mask)


class AttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_output = nn.Linear(width, width)
        self.ff_norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def forward(self, tokens: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        batch, count, width = tokens.shape
        qkv = self.qkv(self.attn_norm(tokens)).reshape(batch, count, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = F.scaled_dot_product_attention(query, key, value, attn_mask=present[:, None, None, :])
        tokens = tokens + self.attn_output(attention.transpose(1, 2).reshape(batch, count, width))
        return tokens + self.ff(self.ff_norm(tokens))


def _zero_projection(inputs: int, outputs: int) -> nn.Linear:
    projection = nn.Linear(inputs, outputs)
    nn.init.zeros_(projection.weight)
    nn.init.zeros_(projection.bias)
    return projection


class PlanEncoder(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        width = config.d_model
        self.features = nn.Linear(PLAN_FEATURE_WIDTH, width)
        self.context = _zero_projection(2 * width, width)
        self.value = nn.Linear(width, 1)
        self.policy = _zero_projection(width, 1)
        self.attention = AttentionBlock(width, config.n_heads) if config.plan_mode == "attention" else None
        if self.attention is not None:
            self.order = nn.Linear(MAX_PLAN_CARDS * width, width)
            self.entity_delta = _zero_projection(width, width)

    def forward(self, data, entities, entity_mask):
        batch, count, width = entities.shape
        present = data[..., 0] > 0
        plans = self.features(data[..., PLAN_FEATURES])
        if self.attention is not None:
            rows = torch.arange(batch, device=entities.device)[:, None]
            owners = entities[rows, (data[..., 0].long() - 1).clamp_min(0)]
            references = data[..., PLAN_CARDS].long()
            cards = entities[rows.unsqueeze(-1), (references - 1).clamp_min(0)]
            ordered_cards = (cards * (references != 0).unsqueeze(-1)).flatten(start_dim=2)
            plans = plans + owners + self.order(ordered_cards)
            combined = torch.cat((entities, plans), dim=1)
            context = self.attention(combined, torch.cat((entity_mask, present), dim=1))
            plans = context[:, count:]
            entities = entities + self.entity_delta(context[:, :count]) * present.any(dim=1)[:, None, None]
        by_seat = (plans * present.unsqueeze(-1)).reshape(batch, 2, PLANS_PER_PLAYER, width)
        depths = present.reshape(batch, 2, PLANS_PER_PLAYER).sum(dim=-1, keepdim=True).clamp_min(1)
        summary = (by_seat.sum(dim=2) / depths).flatten(start_dim=1)
        delta = self.context(summary) * present.any(dim=1, keepdim=True)
        first = data[..., PLAN_FIRST].long()
        advance = F.one_hot((first - 1).clamp_min(0), ACTION_COUNT) * (first != 0).unsqueeze(-1)
        bias = (self.policy(plans) * advance).sum(dim=1) / advance.sum(dim=1).clamp_min(1)
        return entities, delta, bias, self.value(plans).squeeze(-1).float().tanh()


class EntityAttentionActorCritic(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        width = config.d_model
        self.input_width = RAW_WIDTH + (PHYSICS_WIDTH if config.use_domain_physics else 0)
        self.input_projection = nn.Linear(self.input_width, width)
        self.type_embedding = nn.Embedding(max(TOKEN_KINDS) + 1, width)
        self.register_buffer("token_kinds", torch.tensor(TOKEN_KINDS), persistent=False)
        self.blocks = nn.ModuleList(AttentionBlock(width, config.n_heads) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(width)
        self.context = nn.Sequential(nn.Linear(3 * width, width), nn.GELU())
        self.market_policy = nn.Linear(width, 2)
        self.reserved_policy = nn.Linear(width, 1)
        self.noble_policy = nn.Linear(width, 1)
        self.global_counts = (Action.BUY_MARKET, Action.CHOOSE_NOBLE - Action.RESERVE_DECK, ACTION_COUNT - Action.USE_GOLD)
        self.global_policy = nn.Linear(width, sum(self.global_counts))
        self.outcomes = OutcomeHeads(width)
        self.plans = PlanEncoder(config) if config.plan is not None else None

    def forward(self, tokens: torch.Tensor, legal_mask: torch.Tensor) -> Prediction:
        return self.forward_with_plans(tokens, legal_mask)[0]

    def forward_with_plans(self, tokens: torch.Tensor, legal_mask: torch.Tensor):
        plan_tokens = tokens[:, TOKEN_COUNT:]
        tokens = tokens[:, :TOKEN_COUNT]
        present = tokens[..., 0].bool()
        embedded = self.input_projection(tokens[..., :self.input_width])
        encoded = embedded + self.type_embedding(self.token_kinds).to(embedded.dtype)
        for block in self.blocks:
            encoded = block(encoded, present)
        encoded = self.norm(encoded)
        mean = (encoded * present.unsqueeze(-1)).sum(dim=1) / present.sum(dim=1, keepdim=True)
        context = self.context(torch.cat((encoded[:, BANK_SLOT], encoded[:, PLAYER_START], mean), dim=-1))
        plan_values = None
        if self.plans is not None:
            encoded, delta, action_bias, plan_values = self.plans(plan_tokens, encoded, present)
            context = context + delta
        global_start, global_middle, global_end = self.global_policy(context).split(self.global_counts, dim=-1)
        market = self.market_policy(encoded[:, :SELF_RESERVE_START])
        reserved = self.reserved_policy(encoded[:, SELF_RESERVE_START:OPP_RESERVE_START]).squeeze(-1)
        nobles = self.noble_policy(encoded[:, NOBLE_START:PLAYER_START]).squeeze(-1)
        logits = torch.cat((global_start, market[..., 0], reserved, market[..., 1], global_middle, nobles, global_end), dim=-1)
        if plan_values is not None:
            logits = logits + action_bias
        return self.outcomes(context, logits, legal_mask), plan_values


ActorCritic = MLPActorCritic | EntityAttentionActorCritic


def build_model(config: ModelConfig) -> ActorCritic:
    if config.architecture == "mlp":
        return MLPActorCritic(config)
    return EntityAttentionActorCritic(config)
