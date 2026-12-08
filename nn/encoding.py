"""Fixed tensor layout with shared semantics within each entity group."""

from threading import local

import numpy as np
import torch

from engine import Action, ActorObservation, LegalMask, Phase
from engine.actions import MARKET_SLOTS, MAX_NOBLES, RESERVE_LIMIT
from engine.catalog import COLOR_COUNT, COLORS, LEVELS
from features.entities import extract_features
from features.plans import PlanConfig

from .plan_encoding import plan_rows

MARKET_START = 0
SELF_RESERVE_START = MARKET_SLOTS
OPP_RESERVE_START = SELF_RESERVE_START + RESERVE_LIMIT
NOBLE_START = OPP_RESERVE_START + RESERVE_LIMIT
PLAYER_START = NOBLE_START + MAX_NOBLES
BANK_SLOT = PLAYER_START + 2
TOKEN_COUNT = BANK_SLOT + 1
COLOR_START = TOKEN_COUNT
COLOR_TOKEN_COUNT = COLOR_START + COLOR_COUNT
RAW_WIDTH = 32
PHYSICS_WIDTH = 10
TOKEN_KINDS = (
    (0,) * MARKET_SLOTS + (1,) * RESERVE_LIMIT + (2,) * RESERVE_LIMIT
    + (3,) * MAX_NOBLES + (4, 5, 6)
)


COLOR_TOKEN_KINDS = TOKEN_KINDS + (7,) * COLOR_COUNT
HIGH_POINTS_START = 25
COLOR_SUPPLY_START = 17
COLOR_COST_START = COLOR_SUPPLY_START + len(LEVELS)
_deck_tables = local()


def _token(raw: tuple = (), physics: tuple = ()) -> list[float]:
    if not raw:
        return [0.0] * (RAW_WIDTH + PHYSICS_WIDTH)
    return [1.0, *raw, *([0.0] * (RAW_WIDTH - 1 - len(raw))),
            *physics, *([0.0] * (PHYSICS_WIDTH - len(physics)))]


def _scaled(values: tuple, scale: float) -> tuple[float, ...]:
    return tuple(value / scale for value in values)


def _estimated(value: int | None) -> float:
    return -1.0 if value is None else value / 10.0


def encode_observation(
    obs: ActorObservation, legal_mask: LegalMask, *, use_domain_physics: bool, plan: PlanConfig | None = None,
    color_entities: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(obs.players) != 2 or obs.viewer != obs.active_player or not legal_mask.bits:
        raise ValueError("encoding requires the active observation of a nonterminal two-player game")

    physics = extract_features(obs) if use_domain_physics else None
    rows = [_token() for _ in range(TOKEN_COUNT)]
    seats = (obs.viewer, 1 - obs.viewer)
    target = obs.rules.target_points
    payment_action = obs.payment.action if obs.payment is not None else None
    card_features = {(entity.owner, entity.slot): entity for entity in physics.cards} if physics else {}

    def card_token(card, level: int, owner: int | None, slot: int, hidden: bool) -> list[float]:
        entity = card_features.get((owner, slot))
        domain = () if entity is None else (
            *(_estimated(entity.turns[seat]) for seat in seats),
            *(_estimated(entity.block_turns[seat] if entity.block_turns is not None else None) for seat in seats),
        )
        present_purchase = Action.BUY_MARKET + slot if owner is None else Action.BUY_RESERVED + slot
        pending = (owner is None or owner == obs.viewer) and present_purchase == payment_action
        return _token((
            *(level == index for index in (1, 2, 3)), card is not None, hidden, pending,
            card.points / target if card else 0.0,
            *(card is not None and card.color == color for color in range(len(COLORS))),
            *(_scaled(card.cost, 10) if card else (0.0,) * len(COLORS)),
        ), domain)

    for slot, card in enumerate(obs.market):
        if card is not None:
            rows[MARKET_START + slot] = card_token(card, card.level, None, slot, False)
    for seat, start in zip(seats, (SELF_RESERVE_START, OPP_RESERVE_START)):
        for slot, reserve in enumerate(obs.players[seat].reserves):
            rows[start + slot] = card_token(reserve.card, reserve.level, seat, slot, reserve.hidden)

    noble_features = {entity.slot: entity for entity in physics.nobles} if physics else {}
    for slot, noble in enumerate(obs.nobles):
        if noble is not None:
            domain = ()
            if physics:
                own, other = (noble_features[slot].missing_bonuses[seat] for seat in seats)
                domain = (*_scaled(own, 5), *_scaled(other, 5))
            rows[NOBLE_START + slot] = _token((noble.points / target, *_scaled(noble.requirements, 5)), domain)

    for slot, seat in enumerate(seats):
        player = obs.players[seat]
        domain = ()
        if physics:
            clock = physics.players[seat].clock
            relative = physics.relative_progress[seat]
            domain = (_estimated(clock.lower_bound), _estimated(clock.projected_turns),
                      clock.remaining_points / target, _estimated(relative), relative is not None)
        rows[PLAYER_START + slot] = _token((
            *_scaled(player.tokens, 10), *_scaled(player.bonuses, 10), player.score / target,
            len(player.purchased) / 20, len(player.reserves) / RESERVE_LIMIT, len(player.nobles) / MAX_NOBLES,
        ), domain)

    rows[BANK_SLOT] = _token((
        *_scaled(obs.bank, 7), *_scaled(obs.deck_sizes, 40), *(obs.phase is phase for phase in Phase),
        obs.turn / 100, obs.viewer == obs.first_player, target / 15, obs.consecutive_passes / 2,
        *(_scaled(obs.payment.tokens, 10) if obs.payment is not None else (0.0,) * 6),
    ))
    if color_entities:
        deck = _unseen_tiers(obs)
        totals = deck[:, -1].clip(min=1)
        rows[BANK_SLOT][HIGH_POINTS_START:HIGH_POINTS_START + len(LEVELS)] = (deck[:, 5] / totals).tolist()
        rows.extend(_color_rows(obs, seats, deck, totals))
    if plan is not None:
        rows.extend(plan_rows(obs, legal_mask, plan, RAW_WIDTH + PHYSICS_WIDTH, PLAYER_START))
    return torch.tensor(rows, dtype=torch.float32), torch.tensor(tuple(legal_mask), dtype=torch.bool)



def _catalog_deck_table(obs: ActorObservation):
    table = getattr(_deck_tables, "last", None)
    if table is None or table[0] is not obs.catalog:
        contributions = np.zeros((len(obs.catalog.cards), len(LEVELS), 12), dtype=np.int64)
        indices = {}
        for index, card in enumerate(obs.catalog.cards):
            indices[card.id] = index
            tier = contributions[index, card.level - 1]
            tier[card.color] = 1
            tier[5] = card.points >= 3
            tier[6:11] = card.cost
            tier[11] = 1
        table = _deck_tables.last = (obs.catalog, indices, contributions, contributions.sum(axis=0))
    return table[1:]


def _unseen_tiers(obs: ActorObservation) -> np.ndarray:
    indices, contributions, total = _catalog_deck_table(obs)
    seen = {card.id for card in obs.market if card is not None}
    for player in obs.players:
        seen.update(card.id for card in player.purchased)
        # Deck reservations stay in the publicly unseen set, even for their owner.
        seen.update(reserve.card.id for reserve in player.reserves if not reserve.hidden and reserve.card is not None)
    known = [indices[card_id] for card_id in seen]
    unseen = total - contributions[known].sum(axis=0)
    unseen[np.asarray(obs.deck_sizes) == 0] = 0
    return unseen


def _color_rows(obs: ActorObservation, seats: tuple[int, int], deck: np.ndarray, totals: np.ndarray):
    market = tuple(card for card in obs.market if card is not None)
    nobles = tuple(noble for noble in obs.nobles if noble is not None)
    players = tuple(obs.players[seat] for seat in seats)
    market_scale = 10 * max(1, len(market))
    noble_scale = 5 * max(1, len(nobles))
    supplies = (deck[:, :5] / totals[:, None]).T.tolist()
    costs = (deck[:, 6:11] / (10 * totals[:, None])).T.tolist()
    return [
        _token((
            *(color == index for index in range(COLOR_COUNT)),
            obs.bank[color] / 7, *(player.tokens[color] / 10 for player in players),
            *(player.bonuses[color] / 10 for player in players),
            sum(card.cost[color] for card in market) / market_scale,
            *(sum(max(0, card.cost[color] - player.bonuses[color] - player.tokens[color])
                  for card in market) / market_scale for player in players),
            sum(noble.requirements[color] for noble in nobles) / noble_scale,
            *(sum(max(0, noble.requirements[color] - player.bonuses[color])
                  for noble in nobles) / noble_scale for player in players),
            *supplies[color], *costs[color],
        ))
        for color in range(COLOR_COUNT)
    ]
