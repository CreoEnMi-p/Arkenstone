"""Bounded purchase-order search over the visible market.

Each leg constructs a legal static-market witness. The beam and the greedy
collection policy make the reported clocks and removal costs estimates.
"""
from dataclasses import dataclass
from functools import lru_cache

from engine import Action, ActorObservation, Card, LegalMask, Phase
from engine.actions import DISTINCT_LIMIT, MARKET_SLOTS, MARKET_WIDTH, RESERVE_LIMIT, TAKE_SETS
from engine.catalog import COLOR_COUNT, GOLD
from engine.state import DOUBLE_MIN_STOCK, HAND_LIMIT, minimum_payment

MAX_PLAN_CARDS = 5
PLANS_PER_PLAYER = 6
_EMPTY = (0,) * (COLOR_COUNT + 1)


@dataclass(frozen=True)
class PlanConfig:
    cards: int = 4
    beam: int = 6

    def __post_init__(self):
        if not 3 <= self.cards <= MAX_PLAN_CARDS or self.beam < 1:
            raise ValueError("plan depth must be 3–5 cards and beam width must be positive")


@dataclass(frozen=True, slots=True)
class Route:
    cards: tuple[int, ...]
    turns: int
    points: int
    hit: int | None
    first: int | None
    tokens: tuple[int, ...]
    bank: tuple[int, ...]
    bonuses: tuple[int, ...]
    reserves: tuple[int, ...]
    nobles: int
    demand: tuple[int, ...]
    savings: int
    dependencies: frozenset[int] = frozenset()
    deck_uses: tuple[int, ...] = (0, 0, 0)


@dataclass(frozen=True, slots=True)
class Plan:
    route: Route
    conflict: float
    key_card: int | None
    removal_turns: int | None
    alternative: Route | None
    score: float


def _discard(tokens, price, preference):
    while sum(tokens) > HAND_LIMIT:
        color = min((i for i, n in enumerate(tokens) if n),
                    key=lambda i: (i == GOLD or tokens[i] <= price[i], i == GOLD, preference[i], i))
        tokens[color] -= 1
    return tuple(tokens)


def _rank(route):
    if route.hit is not None:
        return (0, route.hit, -route.points, -route.savings)
    return (1, -(route.points + 0.6 * len(route.cards) + 0.16 * route.savings) / max(1, route.turns),
            -route.points, route.turns)


def _resources(route):
    return tuple(i for i, amount in enumerate(route.demand) if amount)


def _diverse(routes, limit, *, opening_only=False):
    ordered = sorted(routes, key=lambda route: (_rank(route), route.cards))
    chosen = []
    seen = set()
    for route in ordered:
        # Keep separate opening targets and distinguish their bank dependencies.
        key = route.cards[:1] if opening_only else (route.cards[:1], route.first, _resources(route))
        if key not in seen:
            chosen.append(route)
            seen.add(key)
        if len(chosen) == limit:
            return chosen
    if len(chosen) < limit:
        used = set(chosen)
        chosen.extend(route for route in ordered if route not in used)
    return chosen[:limit]


class _Market:
    def __init__(self, obs, seat, excluded):
        self.obs = obs
        self.legs = {}
        self.excluded = frozenset(excluded)
        pending = obs.payment.action - Action.BUY_MARKET if obs.payment is not None else None
        self.locked = pending if seat == obs.viewer else None
        market = obs.market
        deck_uses = (0,) * len(obs.deck_sizes)
        if seat != obs.viewer and pending is not None and pending < MARKET_SLOTS:
            # Before the opponent acts, the committed card leaves and any refill uses one deck slot.
            market = (*market[:pending], None, *market[pending + 1:])
            deck_uses = tuple(int(level == pending // MARKET_WIDTH and stock > 0)
                              for level, stock in enumerate(obs.deck_sizes))
        self.player = player = obs.players[seat]
        self.gap = obs.rules.target_points - player.score
        self.cards: tuple[Card | None, ...] = (*market, *(r.card for r in player.reserves))
        self.supply = tuple(a + b for a, b in zip(obs.bank, player.tokens))
        self.preference = tuple(sum(card.cost[i] for card in self.cards if card is not None)
                                for i in range(COLOR_COUNT)) + (0,)
        self.start = Route((), 0, 0, 0 if self.gap <= 0 else None, None, player.tokens, obs.bank,
                           player.bonuses, tuple(MARKET_SLOTS + i for i in range(len(player.reserves))),
                           sum(1 << i for i, noble in enumerate(obs.nobles) if noble is not None), _EMPTY, 0,
                           deck_uses=deck_uses)

    def finish(self, route, tokens, first, *, slot=None, reserves=None, noble_slot=None, price=_EMPTY,
               reserved_slot=None, deck_uses=None):
        card = self.cards[slot] if slot is not None else None
        bonuses = list(route.bonuses)
        cards, points, savings = route.cards, route.points, route.savings
        dependencies = route.dependencies
        for origin in (slot, reserved_slot):
            if origin is not None and 0 <= origin < MARKET_SLOTS and origin != self.locked:
                dependencies = dependencies | {origin}
        if card is not None:
            cards = (*cards, slot)
            points += card.points
            savings += sum(min(cost, bonus) for cost, bonus in zip(card.cost, bonuses))
            bonuses[card.color] += 1
        if deck_uses is None:
            deck_uses = route.deck_uses
        leaving = reserved_slot if reserved_slot is not None else slot
        if leaving is not None and leaving < MARKET_SLOTS and leaving not in route.reserves:
            level = leaving // MARKET_WIDTH
            if deck_uses[level] < self.obs.deck_sizes[level]:
                deck_uses = tuple(n + (i == level) for i, n in enumerate(deck_uses))
        tokens = _discard(list(tokens), price, self.preference)
        bank = tuple(total - have for total, have in zip(self.supply, tokens))
        nobles = route.nobles
        if noble_slot is None:
            eligible = [(noble.points, -index) for index, noble in enumerate(self.obs.nobles)
                        if nobles & (1 << index) and
                        all(have >= need for have, need in zip(bonuses, noble.requirements))]
            if eligible:
                noble_slot = -max(eligible)[1]
        if noble_slot is not None:
            nobles ^= 1 << noble_slot
            points += self.obs.nobles[noble_slot].points
        turns = route.turns + 1
        return Route(cards, turns, points, turns if points >= self.gap else None,
                     route.first if route.first is not None else first, tokens, bank, tuple(bonuses),
                     route.reserves if reserves is None else reserves, nobles,
                     tuple(max(previous, base - current) for previous, base, current
                           in zip(route.demand, self.obs.bank, bank)), savings, dependencies,
                     deck_uses)

    def payment(self, route, slot, first, paid):
        reserves = tuple(origin for origin in route.reserves if origin != slot)
        return self.finish(route, [n - spend for n, spend in zip(route.tokens, paid)], first,
                           slot=slot, reserves=reserves)

    def opening(self, mask):
        """Continue a binding move through the remaining micro-steps."""
        route = self.start
        if self.obs.phase is Phase.MAIN_ACTION:
            return (route,)
        if self.obs.phase is Phase.CHOOSE_PAYMENT:
            action = self.obs.payment.action
            slot = action - Action.BUY_MARKET
            payment = self.obs.payment.tokens
            return tuple(self.payment(route, slot, first, payment if first == Action.CONFIRM_PAYMENT else
                                      tuple(n + (i == GOLD) - (i == first - Action.USE_GOLD)
                                            for i, n in enumerate(payment)))
                         for first in mask.actions())
        if self.obs.phase is Phase.CHOOSE_NOBLE:
            return tuple(self.finish(route, route.tokens, first, noble_slot=first - Action.CHOOSE_NOBLE)
                         for first in mask.actions())
        return tuple(self.finish(route, [n - (i == first - Action.DISCARD)
                                         for i, n in enumerate(route.tokens)], first)
                     for first in mask.actions())

    def acquire(self, route, slot, *, reserve_first=False):
        card = self.cards[slot]
        price = tuple(max(cost - bonus, 0) for cost, bonus in zip(card.cost, route.bonuses)) + (0,)
        if sum(price) > HAND_LIMIT:
            return None
        while True:
            paid = minimum_payment(card, route.bonuses, route.tokens)
            held, bank = route.tokens, route.bank
            in_reserve = slot in route.reserves
            if not reserve_first and paid[GOLD] <= held[GOLD]:
                action = (Action.BUY_RESERVED + route.reserves.index(slot) if in_reserve else Action.BUY_MARKET + slot)
                return self.payment(route, slot, action, paid)

            missing = tuple(max(0, price[i] - held[i]) for i in range(COLOR_COUNT))
            colors = sorted((i for i in range(COLOR_COUNT) if bank[i]),
                            key=lambda i: (missing[i] > 0, self.preference[i], missing[i], i), reverse=True)
            distinct = colors[:DISTINCT_LIMIT]
            useful = sum(missing[i] > 0 for i in distinct)
            doubles = [i for i in colors if bank[i] >= DOUBLE_MIN_STOCK and missing[i] >= 2]
            reserves = route.reserves
            tokens = list(held)
            reserved_slot = None
            deck_uses = route.deck_uses
            blind_level = next((i for i, available in enumerate(self.obs.deck_sizes)
                                if available > deck_uses[i]), None) if useful == 0 else None
            if reserve_first or (useful == 0 and bank[GOLD] and not in_reserve and len(reserves) < RESERVE_LIMIT):
                if in_reserve or len(reserves) == RESERVE_LIMIT:
                    return None
                action = Action.RESERVE_MARKET + slot
                reserves = (*reserves, slot)
                tokens[GOLD] += bool(bank[GOLD])
                reserved_slot = slot
            elif not useful and bank[GOLD] and blind_level is not None and len(reserves) < RESERVE_LIMIT:
                action = Action.RESERVE_DECK + blind_level
                reserves = (*reserves, -1)
                deck_uses = tuple(n + (i == blind_level) for i, n in enumerate(deck_uses))
                tokens[GOLD] += 1
            elif doubles and useful < 2:
                color = max(doubles, key=lambda i: (missing[i], self.preference[i], i))
                action = Action.TAKE_DOUBLE + color
                tokens[color] += 2
            elif useful:
                action = _DISTINCT_ACTION[tuple(sorted(distinct))]
                for color in distinct:
                    tokens[color] += 1
            else:
                return None
            reserve_first = False
            next_route = self.finish(route, tokens, action, reserves=reserves, price=price,
                                     reserved_slot=reserved_slot, deck_uses=deck_uses)
            if next_route.hit is not None:
                return next_route
            if next_route.tokens == held and next_route.reserves == route.reserves:
                return None
            route = next_route

    def leg(self, route, slot, reserve=False):
        key = route, slot, reserve
        if key not in self.legs:
            self.legs[key] = self.acquire(route, slot, reserve_first=reserve)
        return self.legs[key]

    def beam(self, starts, config, mask=None, *, blocked=None):
        excluded = self.excluded | {blocked}
        active = list(starts)
        routes = [route for route in active if route.turns or (mask is None and route.hit == 0)]
        for _ in range(config.cards):
            expanded = []
            for route in active:
                if route.hit is not None or len(route.cards) >= config.cards:
                    continue
                for slot, card in enumerate(self.cards):
                    if card is None or slot in route.cards or slot in excluded:
                        continue
                    options = [self.leg(route, slot)]
                    if (route.first is None and slot < MARKET_SLOTS and len(route.reserves) < RESERVE_LIMIT
                            and (mask is None or mask[Action.RESERVE_MARKET + slot])):
                        options.append(self.leg(route, slot, reserve=True))
                    expanded.extend(plan for plan in options if plan is not None
                                    and (mask is None or mask[plan.first]))
            if not expanded:
                break
            routes.extend(expanded)
            active = _diverse(expanded, config.beam, opening_only=True)
        return sorted(dict.fromkeys(routes), key=lambda r: (_rank(r), r.cards, r.first))


_DISTINCT_ACTION = {colors: i for i, colors in enumerate(TAKE_SETS)}


def pareto_frontier(routes):
    fastest = {}
    for route in routes:
        fastest[route.points] = min(route.turns, fastest.get(route.points, route.turns))
    frontier = {points for points, turns in fastest.items()
                if not any(p > points and t <= turns for p, t in fastest.items())}
    return tuple(route for route in routes if route.points in frontier and route.turns == fastest[route.points])


def _select(routes, pareto):
    # Offer the best race route, other Pareto tradeoffs and openings with
    # different resource dependencies to the network.
    representatives = list({route.points: route for route in reversed(pareto)}.values())
    representatives.sort(key=lambda r: _rank(r))
    if len(representatives) > PLANS_PER_PLAYER:
        representatives = representatives[:PLANS_PER_PLAYER - 1] + [max(representatives, key=lambda r: r.points)]
    return (representatives + [r for r in _diverse(routes, len(routes)) if r not in representatives]
            )[:PLANS_PER_PLAYER]


def _replacement(route: Route, candidates: list[Route]) -> tuple[Route | None, int | None]:
    if route.hit is not None:
        # The beam sorts finishing routes by time to the game target first.
        best = next((candidate for candidate in candidates if candidate.hit is not None), None)
        if best is not None:
            return best, max(0, best.hit - route.hit)
    else:
        best = min((candidate for candidate in candidates if candidate.points >= route.points),
                   key=lambda candidate: candidate.turns, default=None)
        if best is not None:
            return best, max(0, best.turns - route.turns)
    return next(iter(candidates), None), None


@dataclass(frozen=True, slots=True)
class PlanOptions:
    candidates: tuple[Plan, ...]
    frontier: tuple[Route, ...]


@lru_cache(maxsize=4096)
def plan_position(obs: ActorObservation, mask: LegalMask, config: PlanConfig,
                  excluded_market: tuple[int, ...] = ()) -> tuple[PlanOptions, PlanOptions]:
    """Return plans for the acting seat and opponent, in that order.

    Opponent plans use their public cards and reserves. Their first actions
    are hypothetical at this snapshot and are never offered to the actor.
    """
    if obs.rules.player_count != 2 or obs.viewer != obs.active_player or not mask.bits:
        raise ValueError("planning requires an active, nonterminal two-player observation")
    markets = [_Market(obs, seat, excluded_market) for seat in (obs.viewer, 1 - obs.viewer)]
    mine, other = markets
    starts = (mine.opening(mask), (other.start,))
    masks = (mask, None)
    pools = tuple(market.beam(first, config, legal) for market, first, legal in zip(markets, starts, masks, strict=True))
    frontiers = tuple(pareto_frontier(pool) for pool in pools)
    selected = tuple(_select(pool, frontier) for pool, frontier in zip(pools, frontiers, strict=True))
    result = []
    for seat, (market, pool) in enumerate(zip(markets, pools)):
        rivals = selected[1 - seat]
        plans = []
        replanned = {}
        for route in selected[seat]:
            dependencies = route.dependencies
            conflict = max((
                0.5 * len(dependencies & rival.dependencies) / max(1, len(dependencies))
                + 0.5 * sum(max(0, a + b - stock) for a, b, stock in zip(route.demand, rival.demand, obs.bank))
                / max(1, sum(route.demand) + sum(rival.demand))
                for rival in rivals), default=0.0)
            key = None
            worst = None
            for slot in sorted(dependencies):
                fallback = next((r for r in pool if slot not in r.dependencies), None)
                severity = (2,) if fallback is None else _rank(fallback)
                if worst is None or severity > worst:
                    key, worst = slot, severity
            alternative, removal = None, None
            if key is not None:
                if key not in replanned:
                    replanned[key] = market.beam(starts[seat], config, masks[seat], blocked=key)
                alternative, removal = _replacement(route, replanned[key])
            progress = min(1.0, route.points / max(1, market.gap))
            score = (1.0 + 1.0 / max(1, route.hit) if route.hit is not None else
                     progress + (0.25 * len(route.cards) + 0.12 * route.savings) / max(1, route.turns))
            plans.append(Plan(route, conflict, key, removal, alternative, score - 0.25 * conflict))
        result.append(PlanOptions(tuple(plans), frontiers[seat]))
    return result[0], result[1]
