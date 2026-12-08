"""Micro-step engine. Policies receive immutable observations instead of worlds."""

from dataclasses import dataclass, field, replace
from enum import Enum
from random import Random

from .actions import (
    MARKET_SLOTS, MARKET_WIDTH, RESERVE_LIMIT, TAKE_MASKS, TAKE_SETS, Action, LegalMask,
)
from .catalog import COLOR_COUNT, GOLD, LEVELS, Card, Catalog, Noble

ZERO_COLORS = (0,) * COLOR_COUNT
ZERO_TOKENS = ZERO_COLORS + (0,)
HAND_LIMIT = 10
DOUBLE_MIN_STOCK = 4


class Phase(Enum):
    MAIN_ACTION = "MainAction"
    CHOOSE_PAYMENT = "ChoosePayment"
    DISCARD_GEMS = "DiscardGems"
    CHOOSE_NOBLE = "ChooseNoble"
    TERMINAL = "Terminal"


@dataclass(frozen=True, slots=True)
class Rules:
    player_count: int = 2
    target_points: int = 15
    splendor_zero_v1: bool = False

    def __post_init__(self) -> None:
        if self.player_count not in (2, 3, 4) or self.target_points < 1:
            raise ValueError("expected 2–4 players and a positive score target")

    @property
    def initial_bank(self) -> tuple[int, ...]:
        return ((4, 5, 7)[self.player_count - 2],) * COLOR_COUNT + (5,)


@dataclass(frozen=True, slots=True)
class ReservedCard:
    card: Card
    hidden: bool


@dataclass(frozen=True, slots=True)
class ReserveObservation:
    level: int
    card: Card | None
    hidden: bool


@dataclass(frozen=True, slots=True)
class Payment:
    action: int
    tokens: tuple[int, ...]


@dataclass(slots=True)
class PlayerState:
    tokens: list[int] = field(default_factory=lambda: list(ZERO_TOKENS))
    bonuses: list[int] = field(default_factory=lambda: list(ZERO_COLORS))
    purchased: list[Card] = field(default_factory=list)
    reserves: list[ReservedCard] = field(default_factory=list)
    nobles: list[Noble] = field(default_factory=list)
    score: int = 0

    def clone(self) -> "PlayerState":
        return PlayerState(
            self.tokens.copy(), self.bonuses.copy(), self.purchased.copy(),
            self.reserves.copy(), self.nobles.copy(), self.score,
        )


@dataclass(frozen=True, slots=True)
class PlayerObservation:
    tokens: tuple[int, ...]
    bonuses: tuple[int, ...]
    purchased: tuple[Card, ...]
    reserves: tuple[ReserveObservation, ...]
    nobles: tuple[Noble, ...]
    score: int


@dataclass(frozen=True, slots=True)
class ActorObservation:
    catalog: Catalog
    rules: Rules
    viewer: int
    active_player: int
    first_player: int
    turn: int
    phase: Phase
    market: tuple[Card | None, ...]
    deck_sizes: tuple[int, ...]
    nobles: tuple[Noble | None, ...]
    bank: tuple[int, ...]
    players: tuple[PlayerObservation, ...]
    payment: Payment | None
    consecutive_passes: int
    winners: tuple[int, ...] | None


def minimum_payment(
    card: Card, bonuses: tuple[int, ...] | list[int], tokens: tuple[int, ...] | list[int],
) -> tuple[int, ...]:
    gold = 0
    colored = []
    for color, cost in enumerate(card.cost):
        price = max(0, cost - bonuses[color])
        paid = min(price, tokens[color])
        colored.append(paid)
        gold += price - paid
    return (*colored, gold)


def _can_pay(card: Card, bonuses: list[int], tokens: list[int]) -> bool:
    gold = tokens[GOLD]
    for color, cost in enumerate(card.cost):
        short = cost - bonuses[color] - tokens[color]
        if short > 0:
            gold -= short
            if gold < 0:
                return False
    return True


@dataclass(slots=True)
class WorldState:
    catalog: Catalog
    rules: Rules
    bank: list[int]
    market: list[Card | None]
    decks: list[list[Card]]
    nobles: list[Noble | None]
    players: list[PlayerState]
    first_player: int
    active_player: int
    turn: int = 0
    phase: Phase = Phase.MAIN_ACTION
    payment: Payment | None = None
    consecutive_passes: int = 0
    winners: tuple[int, ...] | None = None

    @property
    def scores(self) -> tuple[int, ...]:
        return tuple(player.score for player in self.players)

    @classmethod
    def new(
        cls, catalog: Catalog, *, seed: int | None = None, rules: Rules = Rules(), first_player: int = 0,
    ) -> "WorldState":
        if not 0 <= first_player < rules.player_count:
            raise ValueError("first player is outside the table")
        rng = Random(seed)
        decks = [[card for card in catalog.cards if card.level == level] for level in LEVELS]
        market = []
        for deck in decks:
            rng.shuffle(deck)
            market.extend(deck.pop() if deck else None for _ in range(MARKET_WIDTH))
        nobles = rng.sample(catalog.nobles, min(len(catalog.nobles), rules.player_count + 1))
        return cls(
            catalog, rules, list(rules.initial_bank), market, decks, nobles,
            [PlayerState() for _ in range(rules.player_count)], first_player, first_player,
        )

    def clone(self) -> "WorldState":
        return WorldState(
            self.catalog, self.rules, self.bank.copy(), self.market.copy(),
            [deck.copy() for deck in self.decks], self.nobles.copy(),
            [player.clone() for player in self.players], self.first_player, self.active_player,
            self.turn, self.phase, self.payment, self.consecutive_passes, self.winners,
        )

    def get_observation(self, player_id: int) -> ActorObservation:
        if not 0 <= player_id < len(self.players):
            raise ValueError("observer is outside the table")
        players = []
        for index, player in enumerate(self.players):
            reserves = tuple(
                ReserveObservation(reserve.card.level, reserve.card if index == player_id or not reserve.hidden else None,
                                   reserve.hidden)
                for reserve in player.reserves
            )
            players.append(PlayerObservation(
                tuple(player.tokens), tuple(player.bonuses), tuple(player.purchased),
                reserves, tuple(player.nobles), player.score,
            ))
        return ActorObservation(
            self.catalog, self.rules, player_id, self.active_player, self.first_player, self.turn,
            self.phase, tuple(self.market), tuple(map(len, self.decks)), tuple(self.nobles),
            tuple(self.bank), tuple(players), self.payment, self.consecutive_passes, self.winners,
        )

    @classmethod
    def sample(cls, obs: ActorObservation, rng: Random) -> "WorldState":
        """Uniformly assign unseen cards within each level, without replacement."""
        known = {card.id for card in obs.market if card is not None}
        for player in obs.players:
            known.update(card.id for card in player.purchased)
            known.update(reserve.card.id for reserve in player.reserves if reserve.card is not None)
        decks = [[card for card in obs.catalog.cards if card.level == level and card.id not in known]
                 for level in LEVELS]
        for deck in decks:
            rng.shuffle(deck)
        players = []
        for player in obs.players:
            reserves = [
                ReservedCard(reserve.card if reserve.card is not None else decks[reserve.level - 1].pop(), reserve.hidden)
                for reserve in player.reserves
            ]
            players.append(PlayerState(
                list(player.tokens), list(player.bonuses), list(player.purchased),
                reserves, list(player.nobles), player.score,
            ))
        if tuple(map(len, decks)) != obs.deck_sizes:
            raise ValueError("observation and catalog disagree on the number of unseen cards")
        return cls(
            obs.catalog, obs.rules, list(obs.bank), list(obs.market), decks, list(obs.nobles),
            players, obs.first_player, obs.active_player, obs.turn, obs.phase, obs.payment,
            obs.consecutive_passes, obs.winners,
        )

    def _eligible_nobles(self, player: PlayerState) -> list[int]:
        return [
            slot for slot, noble in enumerate(self.nobles)
            if noble is not None and all(have >= need for have, need in zip(player.bonuses, noble.requirements))
        ]

    def legal_mask(self) -> LegalMask:
        player = self.players[self.active_player]
        if self.phase is Phase.MAIN_ACTION:
            bank_bits = 0
            bits = 0
            for color in range(COLOR_COUNT):
                stock = self.bank[color]
                if stock:
                    bank_bits |= 1 << color
                if stock >= DOUBLE_MIN_STOCK:
                    bits |= 1 << (Action.TAKE_DOUBLE + color)
            bits |= TAKE_MASKS[bank_bits]
            can_reserve = len(player.reserves) < RESERVE_LIMIT
            for slot, card in enumerate(self.market):
                if card is not None:
                    if can_reserve:
                        bits |= 1 << (Action.RESERVE_MARKET + slot)
                    if _can_pay(card, player.bonuses, player.tokens):
                        bits |= 1 << (Action.BUY_MARKET + slot)
            for slot, reserve in enumerate(player.reserves):
                if _can_pay(reserve.card, player.bonuses, player.tokens):
                    bits |= 1 << (Action.BUY_RESERVED + slot)
            if can_reserve:
                for level, deck in enumerate(self.decks):
                    if deck:
                        bits |= 1 << (Action.RESERVE_DECK + level)
            return LegalMask(bits or 1 << Action.PASS)
        if self.phase is Phase.DISCARD_GEMS:
            return LegalMask(sum(1 << (Action.DISCARD + i) for i, count in enumerate(player.tokens) if count))
        if self.phase is Phase.CHOOSE_NOBLE:
            return LegalMask(sum(1 << (Action.CHOOSE_NOBLE + slot) for slot in self._eligible_nobles(player)))
        if self.phase is Phase.CHOOSE_PAYMENT:
            bits = 1 << Action.CONFIRM_PAYMENT
            if player.tokens[GOLD] > self.payment.tokens[GOLD]:
                bits |= sum(1 << (Action.USE_GOLD + i) for i in range(COLOR_COUNT) if self.payment.tokens[i])
            return LegalMask(bits)
        return LegalMask()

    def step(self, action: int) -> None:
        if not isinstance(action, int) or not self.legal_mask()[action]:
            raise ValueError(f"illegal action {action} during {self.phase.value}")
        player = self.players[self.active_player]
        if self.phase is Phase.MAIN_ACTION:
            self._main_action(player, action)
        elif self.phase is Phase.DISCARD_GEMS:
            color = action - Action.DISCARD
            player.tokens[color] -= 1
            self.bank[color] += 1
            self._after_action(player)
        elif self.phase is Phase.CHOOSE_NOBLE:
            self._award_noble(player, action - Action.CHOOSE_NOBLE)
            self._end_turn()
        elif action == Action.CONFIRM_PAYMENT:
            self._complete_purchase(player)
        else:
            tokens = list(self.payment.tokens)
            tokens[action - Action.USE_GOLD] -= 1
            tokens[GOLD] += 1
            self.payment = replace(self.payment, tokens=tuple(tokens))

    def _remove_market(self, slot: int) -> Card:
        card = self.market[slot]
        deck = self.decks[slot // MARKET_WIDTH]
        self.market[slot] = deck.pop() if deck else None
        return card

    def _main_action(self, player: PlayerState, action: int) -> None:
        if action == Action.PASS and not self.rules.splendor_zero_v1:
            self.consecutive_passes += 1
        else:
            self.consecutive_passes = 0
        if action < Action.TAKE_DOUBLE:
            for color in TAKE_SETS[action]:
                self.bank[color] -= 1
                player.tokens[color] += 1
        elif action < Action.BUY_MARKET:
            color = action - Action.TAKE_DOUBLE
            self.bank[color] -= 2
            player.tokens[color] += 2
        elif action < Action.RESERVE_MARKET:
            self._start_purchase(player, action)
            return
        elif action < Action.PASS:
            hidden = action >= Action.RESERVE_DECK
            card = (self.decks[action - Action.RESERVE_DECK].pop() if hidden
                    else self._remove_market(action - Action.RESERVE_MARKET))
            player.reserves.append(ReservedCard(card, hidden))
            if self.bank[GOLD]:
                self.bank[GOLD] -= 1
                player.tokens[GOLD] += 1
        self._after_action(player)

    def _start_purchase(self, player: PlayerState, action: int) -> None:
        if action < Action.BUY_RESERVED:
            card = self.market[action - Action.BUY_MARKET]
        else:
            slot = action - Action.BUY_RESERVED
            reserve = player.reserves[slot]
            card = reserve.card
            # Announcing a binding purchase reveals the reserved card before payment.
            player.reserves[slot] = replace(reserve, hidden=False)
        tokens = minimum_payment(card, player.bonuses, player.tokens)
        self.payment = Payment(action, tokens)
        if not self.rules.splendor_zero_v1 and tokens[GOLD] < player.tokens[GOLD] and sum(tokens[:GOLD]):
            self.phase = Phase.CHOOSE_PAYMENT
        else:
            self._complete_purchase(player)

    def _complete_purchase(self, player: PlayerState) -> None:
        action = self.payment.action
        card = (self._remove_market(action - Action.BUY_MARKET) if action < Action.BUY_RESERVED
                else player.reserves.pop(action - Action.BUY_RESERVED).card)
        for color, count in enumerate(self.payment.tokens):
            player.tokens[color] -= count
            self.bank[color] += count
        self.payment = None
        player.purchased.append(card)
        player.bonuses[card.color] += 1
        player.score += card.points
        self._after_action(player)

    def _after_action(self, player: PlayerState) -> None:
        if sum(player.tokens) > HAND_LIMIT:
            self.phase = Phase.DISCARD_GEMS
            return
        eligible = self._eligible_nobles(player)
        if len(eligible) > 1:
            self.phase = Phase.CHOOSE_NOBLE
            return
        if eligible:
            self._award_noble(player, eligible[0])
        self._end_turn()

    def _award_noble(self, player: PlayerState, slot: int) -> None:
        noble = self.nobles[slot]
        self.nobles[slot] = None
        player.nobles.append(noble)
        player.score += noble.points
        self.consecutive_passes = 0

    def _end_turn(self) -> None:
        self.turn += 1
        self.active_player = (self.active_player + 1) % len(self.players)
        round_ended = self.active_player == self.first_player
        target_reached = round_ended and any(player.score >= self.rules.target_points for player in self.players)
        stalled = not self.rules.splendor_zero_v1 and self.consecutive_passes == len(self.players)
        if target_reached or stalled:
            keys = [(player.score, -len(player.purchased)) for player in self.players]
            best = max(keys)
            tied = tuple(index for index, key in enumerate(keys) if key == best)
            self.winners = tied if len(tied) == 1 else ()
            self.phase = Phase.TERMINAL
        else:
            self.phase = Phase.MAIN_ACTION
