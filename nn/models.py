"""Masked MLP baseline and permutation-equivariant entity policy."""

from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from engine import ACTION_COUNT, Action
from engine.actions import TAKE_SETS
from engine.catalog import COLOR_COUNT
from features.plans import MAX_PLAN_CARDS, PLANS_PER_PLAYER, PlanConfig

from .plan_encoding import PLAN_CARDS, PLAN_FEATURES, PLAN_FEATURE_WIDTH, PLAN_FIRST

from .encoding import (
    BANK_SLOT, NOBLE_START, OPP_RESERVE_START, PHYSICS_WIDTH, PLAYER_START, RAW_WIDTH,
    SELF_RESERVE_START, TOKEN_COUNT, TOKEN_KINDS, COLOR_START, COLOR_TOKEN_COUNT, COLOR_TOKEN_KINDS,
)

HORIZONS = (1, 2, 3, 5, 8)
SCORE_BINS = 41
SCORE_LIMIT = 2.0
ARCHITECTURES = ("mlp", "entity_attention", "color_attention")
COLOR_PRESETS = {"compact": (128, 4), "expanded": (192, 5)}
PLAN_MODES = ("off", "features", "attention")


@dataclass(frozen=True)
class ModelConfig:
    architecture: str = "entity_attention"
    use_domain_physics: bool = True
    hidden: int = 512
    d_model: int = 128
    n_layers: int | None = None
    n_heads: int = 4
    plan_mode: str = "off"
    plan_cards: int = 4
    plan_beam: int = 6
    wdl: bool = False
    hl_gauss: bool = False

    def __post_init__(self) -> None:
        if self.architecture not in ARCHITECTURES:
            raise ValueError(f"unknown architecture: {self.architecture}")
        if self.n_layers is None:
            object.__setattr__(self, "n_layers", COLOR_PRESETS["compact"][1] if self.color_entities else 3)
        if min(self.hidden, self.d_model, self.n_layers, self.n_heads) < 1 or self.d_model % self.n_heads:
            raise ValueError("model dimensions must be positive and d_model divisible by n_heads")
        if self.plan_mode not in PLAN_MODES or (self.plan_mode != "off" and self.architecture == "mlp"):
            raise ValueError("plan features require an entity architecture and a valid plan mode")
        PlanConfig(self.plan_cards, self.plan_beam)

    @property
    def plan_config(self) -> PlanConfig:
        return PlanConfig(self.plan_cards, self.plan_beam)

    @property
    def plan(self) -> PlanConfig | None:
        return None if self.plan_mode == "off" else self.plan_config

    @property
    def physics_enabled(self) -> bool:
        return self.architecture != "mlp" and self.use_domain_physics

    @property
    def color_entities(self) -> bool:
        return self.architecture == "color_attention"

    @property
    def entity_rows(self) -> int:
        return COLOR_TOKEN_COUNT if self.color_entities else TOKEN_COUNT


class Prediction(NamedTuple):
    logits: torch.Tensor
    value: torch.Tensor
    horizon_logits: torch.Tensor
    score_diff: torch.Tensor


class OutcomeHeads(nn.Module):
    def __init__(self, width: int, config: ModelConfig) -> None:
        super().__init__()
        self.wdl = config.wdl
        self.hl_gauss = config.hl_gauss
        self.value_head = nn.Linear(width, 3 if self.wdl else 1)
        self.horizon_head = nn.Linear(width, 2 * len(HORIZONS))
        self.score_diff_head = nn.Linear(width, SCORE_BINS if self.hl_gauss else 1)
        self.register_buffer("score_bins", torch.linspace(-SCORE_LIMIT, SCORE_LIMIT, SCORE_BINS),
                             persistent=False)

    def forward(self, context: torch.Tensor, logits: torch.Tensor, mask: torch.Tensor,
                *, distribution_logits: bool = False) -> Prediction:
        horizon = self.horizon_head(context).float().reshape(-1, 2, len(HORIZONS))
        # Positive increments guarantee cumulative probabilities across deadlines.
        base, increments = horizon[..., :1], F.softplus(horizon[..., 1:])
        horizon = torch.cat((base, base + increments.cumsum(dim=-1)), dim=-1)
        value = self.value_head(context).float()
        if not self.wdl:
            value = value.squeeze(-1).tanh()
        elif not distribution_logits:
            probabilities = value.softmax(dim=-1)  # loss, draw, win
            value = probabilities[:, 2] - probabilities[:, 0]
        score = self.score_diff_head(context).float()
        if not self.hl_gauss:
            score = score.squeeze(-1)
        elif not distribution_logits:
            score = (score.softmax(dim=-1) * self.score_bins.float()).sum(dim=-1)
        return Prediction(logits.float().masked_fill(~mask, -torch.inf), value, horizon, score)


class MLPActorCritic(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = nn.Sequential(
            nn.Linear(TOKEN_COUNT * RAW_WIDTH, config.hidden), nn.Tanh(),
            nn.Linear(config.hidden, config.hidden), nn.Tanh(),
        )
        self.policy = nn.Linear(config.hidden, ACTION_COUNT)
        self.outcomes = OutcomeHeads(config.hidden, config)

    def forward(self, tokens: torch.Tensor, legal_mask: torch.Tensor) -> Prediction:
        context = self.backbone(tokens[..., :RAW_WIDTH].flatten(1))
        return self.outcomes(context, self.policy(context), legal_mask)

    def training_outputs(self, tokens: torch.Tensor, legal_mask: torch.Tensor):
        context = self.backbone(tokens[..., :RAW_WIDTH].flatten(1))
        prediction = self.outcomes(context, self.policy(context), legal_mask, distribution_logits=True)
        return prediction, None, context, None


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


def _rms_norm(x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
    if torch.onnx.is_in_onnx_export():
        result = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)
        return result if weight is None else result * weight
    weight = None if weight is None else weight.to(x.dtype)
    return F.rms_norm(x, (x.shape[-1],), weight, 1e-6).to(x.dtype)


class ModernAttentionBlock(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.attn_scale = nn.Parameter(torch.ones(width))
        self.ff_scale = nn.Parameter(torch.ones(width))
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_output = nn.Linear(width, width)
        # Round the gated FFN down to a tensor-core multiple to fit the compact budget.
        inner = max(32, (8 * width // 96) * 32)
        self.ff_input = nn.Linear(width, 2 * inner)
        self.ff_output = nn.Linear(inner, width)

    def forward(self, tokens: torch.Tensor, present: torch.Tensor) -> torch.Tensor:
        batch, count, width = tokens.shape
        qkv = self.qkv(_rms_norm(tokens, self.attn_scale)).reshape(batch, count, 3, self.heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key = _rms_norm(qkv[:2]).unbind(0)
        attention = F.scaled_dot_product_attention(query, key, qkv[2], attn_mask=present[:, None, None, :])
        tokens = tokens + self.attn_output(attention.transpose(1, 2).reshape(batch, count, width))
        gate, hidden = self.ff_input(_rms_norm(tokens, self.ff_scale)).chunk(2, dim=-1)
        return tokens + self.ff_output(F.silu(gate) * hidden)


class ColorPolicy(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.register_buffer("take_members", torch.tensor(
            [[float(color in group) for color in range(COLOR_COUNT)] for group in TAKE_SETS]
        ), persistent=False)
        self.single = nn.Linear(width, 3)
        self.take_sum = nn.Linear(width, width)
        self.pair_features = nn.Linear(width, width, bias=False)
        self.take_out = nn.Linear(width, 1)
        self.take_bias = nn.Linear(width, 1)

    def forward(self, colors: torch.Tensor, context: torch.Tensor):
        double, discard, use_gold = self.single(colors).unbind(dim=-1)
        members = self.take_members.to(colors.dtype)
        summed = members @ colors
        pairs = self.pair_features(colors)
        # For each feature, half the difference gives the sum over unordered pairs.
        interaction = ((members @ pairs).square() - members @ pairs.square()) * 0.5
        distinct = self.take_out(F.silu(self.take_sum(summed) + interaction)).squeeze(-1)
        return distinct + self.take_bias(context), double, discard, use_gold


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
        block = ModernAttentionBlock if config.color_entities else AttentionBlock
        self.attention = block(width, config.n_heads) if config.plan_mode == "attention" else None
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
        kinds = COLOR_TOKEN_KINDS if config.color_entities else TOKEN_KINDS
        block = ModernAttentionBlock if config.color_entities else AttentionBlock
        self.type_embedding = nn.Embedding(max(kinds) + 1, width)
        self.register_buffer("token_kinds", torch.tensor(kinds), persistent=False)
        self.blocks = nn.ModuleList(block(width, config.n_heads) for _ in range(config.n_layers))
        self.norm = nn.RMSNorm(width, eps=1e-6) if config.color_entities else nn.LayerNorm(width)
        self.context = nn.Sequential(nn.Linear(3 * width, width), nn.GELU())
        self.market_policy = nn.Linear(width, 2)
        self.reserved_policy = nn.Linear(width, 1)
        self.noble_policy = nn.Linear(width, 1)
        self.color_policy = ColorPolicy(width) if config.color_entities else None
        self.global_counts = (
            (Action.DISCARD - Action.RESERVE_DECK, 1, 1) if config.color_entities else
            (Action.BUY_MARKET, Action.CHOOSE_NOBLE - Action.RESERVE_DECK, ACTION_COUNT - Action.USE_GOLD)
        )
        self.global_policy = nn.Linear(width, sum(self.global_counts))
        self.outcomes = OutcomeHeads(width, config)
        self.plans = PlanEncoder(config) if config.plan is not None else None

    def forward(self, tokens: torch.Tensor, legal_mask: torch.Tensor) -> Prediction:
        return self.forward_with_plans(tokens, legal_mask)[0]

    def forward_with_plans(self, tokens: torch.Tensor, legal_mask: torch.Tensor):
        prediction, plan_values, _, _ = self._forward(tokens, legal_mask, distribution_logits=False)
        return prediction, plan_values

    def training_outputs(self, tokens: torch.Tensor, legal_mask: torch.Tensor):
        return self._forward(tokens, legal_mask, distribution_logits=True)

    def forward_unpadded(self, tokens, legal_mask, indices):
        """Run attention and FFN on equal-length groups of present entities."""
        if not self.config.color_entities or self.plans is not None or self.training:
            raise ValueError("unpadding requires Color-Attention inference without plan tokens")
        return self._forward(tokens, legal_mask, distribution_logits=False, compact_indices=indices)[0]

    def _encode(self, tokens, kinds, present):
        embedded = self.input_projection(tokens[..., :self.input_width])
        encoded = embedded + self.type_embedding(kinds).to(embedded.dtype)
        for block in self.blocks:
            encoded = block(encoded, present)
        return _rms_norm(encoded, self.norm.weight) if self.config.color_entities else self.norm(encoded)

    def _forward(self, tokens: torch.Tensor, legal_mask: torch.Tensor, *, distribution_logits: bool,
                 compact_indices=None):
        plan_tokens = tokens[:, self.config.entity_rows:]
        tokens = tokens[:, :self.config.entity_rows]
        present = tokens[..., 0].bool()
        if compact_indices is None:
            encoded = self._encode(tokens, self.token_kinds, present)
        else:
            indices = compact_indices
            selected = tokens.gather(1, indices.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
            encoded = self._encode(selected, self.token_kinds[indices], torch.ones_like(indices, dtype=torch.bool))
            slots = indices.unsqueeze(-1).expand_as(encoded)
            encoded = encoded.new_zeros(tokens.shape[0], tokens.shape[1], encoded.shape[-1]).scatter(1, slots, encoded)
        mean = (encoded * present.unsqueeze(-1)).sum(dim=1) / present.sum(dim=1, keepdim=True)
        context = self.context(torch.cat((encoded[:, BANK_SLOT], encoded[:, PLAYER_START], mean), dim=-1))
        plan_values = None
        if self.plans is not None:
            encoded, delta, action_bias, plan_values = self.plans(plan_tokens, encoded, present)
            context = context + delta
        global_moves = self.global_policy(context).split(self.global_counts, dim=-1)
        market = self.market_policy(encoded[:, :SELF_RESERVE_START])
        reserved = self.reserved_policy(encoded[:, SELF_RESERVE_START:OPP_RESERVE_START]).squeeze(-1)
        nobles = self.noble_policy(encoded[:, NOBLE_START:PLAYER_START]).squeeze(-1)
        cards = (market[..., 0], reserved, market[..., 1])
        if self.color_policy is None:
            before, middle, after = global_moves
            logits = torch.cat((before, *cards, middle, nobles, after), dim=-1)
        else:
            deck_and_pass, discard_gold, confirm = global_moves
            distinct, double, discard, use_gold = self.color_policy(encoded[:, COLOR_START:], context)
            logits = torch.cat((distinct, double, *cards, deck_and_pass, discard, discard_gold, nobles,
                                use_gold, confirm), dim=-1)
        if plan_values is not None:
            logits = logits + action_bias
        prediction = self.outcomes(context, logits, legal_mask, distribution_logits=distribution_logits)
        return prediction, plan_values, context, encoded


ActorCritic = MLPActorCritic | EntityAttentionActorCritic


def build_model(config: ModelConfig) -> ActorCritic:
    if config.architecture == "mlp":
        return MLPActorCritic(config)
    return EntityAttentionActorCritic(config)
