"""Observation-only tokens and two-card progress plans."""

from dataclasses import dataclass
from functools import lru_cache
from math import ceil
from typing import Callable

from engine import ActorObservation, Card, Noble
from engine.actions import DISTINCT_LIMIT, RESERVE_LIMIT
from engine.catalog import GOLD
from engine.state import DOUBLE_MIN_STOCK, HAND_LIMIT, PlayerObservation, minimum_payment

from .acquisition import CollectionRules, minimum_purchase_turns

COLLECTION = CollectionRules(HAND_LIMIT, DISTINCT_LIMIT, DOUBLE_MIN_STOCK)


@dataclass(frozen=True, slots=True)
class Plan:
    cards: tuple[int, ...]
    turns: int
    points: int


@dataclass(frozen=True, slots=True)
class Clock:
    lower_bound: int | None
    projected_turns: int | None
    remaining_points: int
    frontier: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class CardEntity:
    card: Card | None
    level: int
    owner: int | None
    slot: int
    turns: tuple[int | None, ...]
    block_turns: tuple[int | None, ...] | None


@dataclass(frozen=True, slots=True)
class NobleEntity:
    slot: int
    noble: Noble
    missing_bonuses: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class PlayerEntity:
    id: int
    score: int
    tokens: tuple[int, ...]
    bonuses: tuple[int, ...]
    purchased_count: int
    clock: Clock


@dataclass(frozen=True, slots=True)
class BankEntity:
    tokens: tuple[int, ...]
    deck_sizes: tuple[int, ...]
    turn: int
    target_points: int
    active_player: int


@dataclass(frozen=True, slots=True)
class EntityFeatures:
    cards: tuple[CardEntity, ...]
    nobles: tuple[NobleEntity, ...]
    players: tuple[PlayerEntity, ...]
    bank: BankEntity
    relative_progress: tuple[int | None, ...]


def reserve_gold_budget(obs: ActorObservation, player: PlayerObservation) -> int:
    # Reserving a market target gives gold and keeps that card available to its buyer.
    sources = sum(card is not None for card in obs.market) + sum(obs.deck_sizes)
    return min(obs.bank[GOLD], RESERVE_LIMIT - len(player.reserves), sources)


def purchase_turns(
    card: Card, player: PlayerObservation, bank: tuple[int, ...], reserve_budget: int,
) -> int | None:
    return minimum_purchase_turns(
        card.cost, player.bonuses, player.tokens[:GOLD], bank[:GOLD],
        wild=player.tokens[GOLD], wild_collection_turns=reserve_budget, rules=COLLECTION,
    )


def _with_bonus(bonuses: tuple[int, ...], card: Card) -> tuple[int, ...]:
    return tuple(count + (color == card.color) for color, count in enumerate(bonuses))


def _best_noble(nobles: tuple[Noble, ...], bonuses: tuple[int, ...]) -> Noble | None:
    return next((noble for noble in nobles if all(have >= need for have, need in zip(bonuses, noble.requirements))), None)


def _noble_points(noble: Noble | None) -> int:
    return noble.points if noble is not None else 0


Candidate = tuple[Card, int | None, bool]


def _second_leg(
    costs: tuple[int, ...], bonuses: tuple[int, ...], held: tuple[int, ...], bank: tuple[int, ...], reserve_budget: int,
) -> int | None:
    """Fast second-leg proxy using optimistic collection limits."""
    cost = 0
    shortfall = 0
    stock_gap = 0
    slowest_color = 0
    wild = held[GOLD]
    for price, bonus, have, stock in zip(costs, bonuses, held, bank):
        price -= bonus
        if price <= 0:
            continue
        cost += price
        need = price - have
        if need <= 0:
            continue
        shortfall += need
        if need > stock:
            stock_gap += need - stock
        after_wild = need - wild
        if after_wild > slowest_color:
            double_turns = max(0, (stock - DOUBLE_MIN_STOCK) // 2 + 1)
            slowest_color = max(slowest_color, after_wild - min(after_wild // 2, double_turns))
    if cost > HAND_LIMIT or stock_gap > wild + reserve_budget:
        return None
    return 1 + max(0, (shortfall - wild + DISTINCT_LIMIT - 1) // DISTINCT_LIMIT,
                   slowest_color, stock_gap - wild)


@lru_cache(maxsize=4_096)
def _second_leg_times(
    costs: tuple[tuple[int, ...], ...], bonuses: tuple[int, ...], held: tuple[int, ...],
    bank: tuple[int, ...], reserve_budget: int,
) -> tuple[int | None, ...]:
    # Different first cards can produce identical resources and a shared color bonus.
    return tuple(_second_leg(cost, bonuses, held, bank, reserve_budget) for cost in costs)


def two_card_plans(obs: ActorObservation, player_id: int, candidates: tuple[Candidate, ...]) -> tuple[Plan, ...]:
    """Re-plan the second leg after the first purchase spends tokens and grants a bonus."""
    player = obs.players[player_id]
    nobles = tuple(sorted((n for n in obs.nobles if n is not None), key=lambda n: (-n.points, n.id)))
    sources = sum(card is not None for card in obs.market) + sum(obs.deck_sizes)
    costs = tuple(card.cost for card, _, _ in candidates)
    plans = []
    bonuses_by_color = {}
    for first, turns, first_on_market in candidates:
        if turns is None:
            continue
        if first.color not in bonuses_by_color:
            bonuses = _with_bonus(player.bonuses, first)
            noble = _best_noble(nobles, bonuses)
            remaining_nobles = tuple(other for other in nobles if other != noble)
            bonuses_by_color[first.color] = bonuses, _noble_points(noble), remaining_nobles, {}
        bonuses, first_noble_points, other_nobles, next_noble_points = bonuses_by_color[first.color]
        first_points = first.points + first_noble_points
        plans.append(Plan((first.id,), turns, first_points))

        # Newly collected tokens used on the first card return to stock. Keep
        # only unused starting tokens in the hypothetical second-leg hand.
        payment = minimum_payment(first, player.bonuses, player.tokens)
        spent = tuple(min(pay, have) for pay, have in zip(payment, player.tokens))
        held = tuple(have - pay for have, pay in zip(player.tokens, spent))
        bank = tuple(stock + pay for stock, pay in zip(obs.bank, spent))
        reserve_slots = len(player.reserves) - (not first_on_market)
        remaining_sources = sources - first_on_market
        budget = min(bank[GOLD], RESERVE_LIMIT - reserve_slots, remaining_sources)
        for (second, _, _), second_turns in zip(candidates, _second_leg_times(costs, bonuses, held, bank, budget)):
            if first.id == second.id or second_turns is None:
                continue
            if second.color not in next_noble_points:
                next_noble = _best_noble(other_nobles, _with_bonus(bonuses, second))
                next_noble_points[second.color] = _noble_points(next_noble)
            plans.append(Plan((first.id, second.id), turns + second_turns,
                              first_points + second.points + next_noble_points[second.color]))
    return tuple(plans)


Planner = Callable[[ActorObservation, int, tuple[Candidate, ...]], tuple[Plan, ...]]


def _ranked_clocks(plans: tuple[Plan, ...], gap: int) -> list[tuple[int, tuple[int, ...]]]:
    if not gap:
        return [(0, ())]
    return sorted(
        (plan.turns if plan.points >= gap else (plan.turns * gap + plan.points - 1) // plan.points, plan.cards)
        for plan in plans if plan.points
    )


def extract_features(obs: ActorObservation, *, planner: Planner = two_card_plans) -> EntityFeatures:
    cards = [(card, card.level, None, slot) for slot, card in enumerate(obs.market) if card is not None]
    cards.extend((reserve.card, reserve.level, owner, slot)
                 for owner, player in enumerate(obs.players) for slot, reserve in enumerate(player.reserves))
    times_by_player = []
    blocks_by_player = []
    players = []
    point_ceiling = max(card.points for card in obs.catalog.cards) + max(
        (noble.points for noble in obs.nobles if noble is not None), default=0,
    )
    for player_id, player in enumerate(obs.players):
        reserve_budget = reserve_gold_budget(obs, player)
        times = tuple(
            purchase_turns(card, player, obs.bank, reserve_budget)
            if card is not None and owner in (None, player_id) else None
            for card, _, owner, _ in cards
        )
        candidates = tuple(
            (card, turns, owner is None) for (card, _, owner, _), turns in zip(cards, times)
            if card is not None and owner in (None, player_id)
        )
        plans = planner(obs, player_id, candidates)
        best_by_turn = {}
        for plan in plans:
            best_by_turn[plan.turns] = max(best_by_turn.get(plan.turns, 0), plan.points)
        frontier = [(0, 0)]
        for turns, points in sorted(best_by_turn.items()):
            if points > frontier[-1][1]:
                frontier.append((turns, points))
        gap = max(0, obs.rules.target_points - player.score)
        lower_bound = 0 if not gap else ceil(gap / point_ceiling) if point_ceiling else None
        ranked = _ranked_clocks(plans, gap)
        projected = ranked[0][0] if ranked else None
        clock = Clock(lower_bound, projected, gap, tuple(frontier))
        players.append(PlayerEntity(player_id, player.score, player.tokens, player.bonuses, len(player.purchased), clock))
        times_by_player.append(times)
        # Removing any card outside the best path leaves that path intact.
        blocks = {}
        if ranked:
            for card_id in ranked[0][1]:
                blocks[card_id] = next((turns - projected for turns, path in ranked if card_id not in path), None)
        blocks_by_player.append(blocks)

    entities = []
    for index, (card, level, owner, slot) in enumerate(cards):
        blocks = None
        if owner is None:
            blocks = tuple(
                impacts.get(card.id, 0) if player.clock.projected_turns is not None else None
                for impacts, player in zip(blocks_by_player, players)
            )
        entities.append(CardEntity(card, level, owner, slot, tuple(times[index] for times in times_by_player), blocks))

    nobles = tuple(
        NobleEntity(slot, noble, tuple(tuple(max(0, need - have) for need, have in zip(noble.requirements, player.bonuses))
                                      for player in obs.players))
        for slot, noble in enumerate(obs.nobles) if noble is not None
    )
    bank = BankEntity(obs.bank, obs.deck_sizes, obs.turn, obs.rules.target_points, obs.active_player)
    own_clock = players[obs.viewer].clock.projected_turns
    relative = tuple(player.clock.projected_turns - own_clock
                     if own_clock is not None and player.clock.projected_turns is not None else None
                     for player in players)
    return EntityFeatures(tuple(entities), nobles, tuple(players), bank, relative)
