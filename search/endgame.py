"""Exact final-reply checks with public one- and two-turn blocking heuristics."""

from dataclasses import dataclass
from random import Random
from typing import Iterator

from engine import Action, ActorObservation, Card, LegalMask, Phase, WorldState
from engine.actions import MARKET_WIDTH, RESERVE_LIMIT
from engine.catalog import GOLD
from engine.state import PlayerObservation, minimum_payment
from features.entities import purchase_turns, reserve_gold_budget


@dataclass(frozen=True)
class Tactic:
    action: int
    reason: str


def _key(player: PlayerObservation) -> tuple[int, int]:
    return player.score, -len(player.purchased)


def _unseen(obs: ActorObservation) -> tuple[Card, ...]:
    seen = {card.id for card in obs.market if card is not None}
    for player in obs.players:
        seen.update(card.id for card in player.purchased)
        seen.update(reserve.card.id for reserve in player.reserves if reserve.card is not None)
    return tuple(card for card in obs.catalog.cards if card.id not in seen)


def _noble_gain(obs: ActorObservation, player: PlayerObservation, color: int = -1) -> int:
    return max((n.points for n in obs.nobles if n is not None and all(
        have + (i == color) >= need for i, (have, need) in enumerate(zip(player.bonuses, n.requirements))
    )), default=0)


def _opponent_ceiling(
    obs: ActorObservation, unseen: tuple[Card, ...], refill: int | None, *, hidden: bool, turns: int = 1,
) -> tuple[int, int]:
    opponent = obs.players[1 - obs.viewer]
    cards = [card for slot, card in enumerate(obs.market) if card is not None and slot != refill]
    if refill is not None and obs.market[refill] is not None:
        cards.extend(card for card in unseen if card.level == refill // MARKET_WIDTH + 1)
    cards.extend(reserve.card for reserve in opponent.reserves if reserve.card is not None)
    if hidden:
        levels = {reserve.level for reserve in opponent.reserves if reserve.card is None}
        cards.extend(card for card in unseen if card.level in levels)
    best = _key(opponent)
    buys = []
    gains = tuple(_noble_gain(obs, opponent, color) for color in range(GOLD))
    budget = reserve_gold_budget(obs, opponent) if turns == 2 else 0
    for card in cards:
        points = opponent.score + card.points + gains[card.color]
        key = (points, best[1] - 1)
        if minimum_payment(card, opponent.bonuses, opponent.tokens)[GOLD] <= opponent.tokens[GOLD]:
            buys.append(key)
        elif turns == 2 and purchase_turns(card, opponent, obs.bank, budget) == 2:
            buys.append(key)
    reserve_open = len(opponent.reserves) < RESERVE_LIMIT and (any(obs.market) or any(obs.deck_sizes))
    if hidden or any(obs.bank[:GOLD]) or reserve_open or not buys:
        best = (best[0] + _noble_gain(obs, opponent), best[1])
    return max((best, *buys))


def _scoring_action(obs: ActorObservation, action: int) -> int:
    return obs.payment.action if obs.phase is Phase.CHOOSE_PAYMENT else action


def _refill_slot(obs: ActorObservation, action: int) -> int | None:
    action = _scoring_action(obs, action)
    if obs.phase in (Phase.MAIN_ACTION, Phase.CHOOSE_PAYMENT):
        if Action.BUY_MARKET <= action < Action.BUY_RESERVED:
            return action - Action.BUY_MARKET
        if Action.RESERVE_MARKET <= action < Action.RESERVE_DECK:
            return action - Action.RESERVE_MARKET
    return None


def _finish(world: WorldState, turn: int, discard_first: int = Action.DISCARD) -> Iterator[WorldState]:
    if world.winners is not None or world.turn != turn:
        yield world
        return
    if world.phase is Phase.CHOOSE_PAYMENT:
        world.step(Action.CONFIRM_PAYMENT)
        yield from _finish(world, turn, discard_first)
        return
    for action in world.legal_mask().actions():
        if world.phase is Phase.DISCARD_GEMS and action < discard_first:
            continue
        child = world.clone()
        child.step(action)
        yield from _finish(child, turn, action)


def _project(world: WorldState, action: int) -> Iterator[ActorObservation]:
    child = world.clone()
    child.step(action)
    for final in _finish(child, world.turn):
        yield final.get_observation(world.active_player)


def _imminent(obs: ActorObservation, reply: tuple[int, int]) -> bool:
    return reply[0] >= obs.rules.target_points and reply > _key(obs.players[obs.viewer])


def private_finish_cards(obs: ActorObservation) -> tuple[Card, ...]:
    if obs.viewer == obs.first_player:
        return ()
    player = obs.players[obs.viewer]
    return tuple(reserve.card for reserve in player.reserves if reserve.card is not None
                 and player.score + reserve.card.points >= obs.rules.target_points)


def endgame_candidate(obs: ActorObservation) -> bool:
    return max(player.score for player in obs.players) >= obs.rules.target_points - 3


def root_tactic(obs: ActorObservation, mask: LegalMask) -> tuple[bool, Tactic | None]:
    if not endgame_candidate(obs):
        return False, None
    return True, solve_endgame(obs, mask, root_solver=True)


def solve_endgame(obs: ActorObservation, mask: LegalMask, *, proven_only: bool = False,
                  root_solver: bool = False) -> Tactic | None:
    """Prove a current-turn win, or block a visible score threat if a reply exists.

    A win from first seat requires beating every affordable final reply, including
    all possible fills and hidden reserve identities. Blocking describes the
    visible race. A bank denial covers one collection followed by a purchase.
    """
    actor = obs.viewer
    actions = tuple(mask.actions())
    unseen = _unseen(obs)
    player = obs.players[actor]
    target = obs.rules.target_points
    world = WorldState.sample(obs, Random(0))
    best_win = None
    for action in actions:
        if obs.phase is Phase.MAIN_ACTION and (
            player.score + _noble_gain(obs, player) < target
            and not Action.BUY_MARKET <= action < Action.RESERVE_MARKET
        ):
            continue
        for after in _project(world, action):
            me = after.players[actor]
            win = after.winners == (actor,) and (me.score >= target or not root_solver)
            if after.winners is None and me.score >= target and actor == obs.first_player:
                reply = _opponent_ceiling(after, unseen, _refill_slot(obs, action), hidden=True)
                win = _key(me) > reply
            if win:
                if not root_solver:
                    return Tactic(action, "forced_win")
                candidate = (_key(me), -action)
                best_win = candidate if best_win is None else max(best_win, candidate)
    if best_win is not None:
        return Tactic(-best_win[1], "forced_win")

    private_finishes = private_finish_cards(obs)
    if private_finishes and obs.phase in (Phase.MAIN_ACTION, Phase.DISCARD_GEMS, Phase.CHOOSE_NOBLE):
        for action in actions:
            # At the start of the turn only resource collection can prepare
            # the purchase. In later micro-steps prove the remaining suffix.
            if obs.phase is Phase.MAIN_ACTION and action >= Action.BUY_MARKET:
                continue
            for after in _project(world, action):
                me = after.players[actor]
                finishes = [(me.score + card.points, -len(me.purchased) - 1) for card in private_finishes
                            if minimum_payment(card, me.bonuses, me.tokens)[GOLD] <= me.tokens[GOLD]]
                if after.winners is None and finishes and max(finishes) > _opponent_ceiling(
                    after, unseen, None, hidden=True,
                ):
                    return Tactic(action, "forced_two_turns")

    if proven_only:
        return None

    # Only invoke the longer test for a plausible race. Stock cannot affect an
    # already affordable purchase, so two-action collection threats are separate.
    opponent = obs.players[1 - actor]
    if opponent.score < target - max((card.points for card in obs.market if card is not None), default=0) - max(
        (n.points for n in obs.nobles if n is not None), default=0,
    ) and not any(r.card is not None for r in opponent.reserves):
        return None
    turn_limit = 1 if _imminent(obs, _opponent_ceiling(obs, unseen, None, hidden=False)) else 2
    if turn_limit == 2 and (root_solver or not _imminent(
        obs, _opponent_ceiling(obs, unseen, None, hidden=False, turns=2),
    )):
        return None
    # Buy or reserve public targets before considering equivalent gem actions.
    ordered = sorted(actions, key=lambda action: (not Action.BUY_MARKET <= action < Action.RESERVE_DECK, action))
    for action in ordered:
        for after in _project(world, action):
            if root_solver and after.winners == ():
                return Tactic(action, "block_purchase")
            if after.winners is None and not _imminent(after, _opponent_ceiling(
                after, unseen, _refill_slot(obs, action), hidden=root_solver, turns=turn_limit,
            )):
                return Tactic(action, "block_purchase" if turn_limit == 1 else "block_race")
    return None
