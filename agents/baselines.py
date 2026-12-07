"""Deterministic greedy and seeded uniform micro-step policies."""

from random import Random
from typing import Protocol

from engine import Action, ActorObservation, Card, LegalMask, Phase
from engine.actions import TAKE_SETS
from engine.catalog import GOLD
from engine.state import HAND_LIMIT, minimum_payment
from features.entities import purchase_turns, reserve_gold_budget


class Agent(Protocol):
    def select_action(self, obs: ActorObservation, legal_mask: LegalMask) -> int: ...


class RandomAgent:
    def __init__(self, seed: int | None = None) -> None:
        self.rng = Random(seed)

    def select_action(self, obs: ActorObservation, legal_mask: LegalMask) -> int:
        return self.rng.choice(tuple(legal_mask.actions()))


class GreedyAgent:
    def select_action(self, obs: ActorObservation, legal_mask: LegalMask) -> int:
        actions = tuple(legal_mask.actions())
        if len(actions) == 1:
            return actions[0]
        player = obs.players[obs.viewer]
        if obs.phase is Phase.CHOOSE_PAYMENT:
            return Action.CONFIRM_PAYMENT
        if obs.phase is Phase.CHOOSE_NOBLE:
            return max(actions, key=lambda action: obs.nobles[action - Action.CHOOSE_NOBLE].points)

        def card_value(card: Card) -> float:
            noble_points = max((
                noble.points for noble in obs.nobles if noble is not None and all(
                    have + (color == card.color) >= need
                    for color, (have, need) in enumerate(zip(player.bonuses, noble.requirements))
                )
            ), default=0)
            points = card.points + noble_points
            if player.score + points >= obs.rules.target_points:
                return 100.0 + points
            bonus_value = 2.4 / (1 + 0.28 * player.bonuses[card.color])
            return points + bonus_value

        buys = [action for action in actions if Action.BUY_MARKET <= action < Action.RESERVE_MARKET]
        if buys:
            def value(action: int) -> tuple[float, int]:
                card = (obs.market[action - Action.BUY_MARKET] if action < Action.BUY_RESERVED
                        else player.reserves[action - Action.BUY_RESERVED].card)
                return card_value(card), -sum(minimum_payment(card, player.bonuses, player.tokens))

            return max(buys, key=value)

        available = [(card, slot) for slot, card in enumerate(obs.market) if card is not None]
        available.extend((reserve.card, None) for reserve in player.reserves)
        ranked = []
        for card, slot in available:
            budget = reserve_gold_budget(obs, player, exclude_market=slot is not None)
            turns = purchase_turns(card, player, obs.bank, budget)
            if turns is not None:
                ranked.append((card_value(card) / (turns + 0.25) ** 1.5, card, slot))
        if not ranked:
            return actions[0]
        _, target, target_slot = max(ranked, key=lambda entry: (entry[0], -entry[1].id))
        requirements = tuple(max(0, cost - bonus) for cost, bonus in zip(target.cost, player.bonuses))

        def hand_value(tokens: tuple[int, ...] | list[int]) -> tuple[int, int]:
            matches = sum(min(need, have) for need, have in zip(requirements, tokens))
            useful = min(sum(requirements), matches + tokens[GOLD])
            if sum(tokens) > HAND_LIMIT:
                useful = min(useful, HAND_LIMIT)
            return useful, matches

        if obs.phase is Phase.DISCARD_GEMS:
            def discard_value(action: int) -> tuple[int, int, int, int]:
                color = action - Action.DISCARD
                remaining = list(player.tokens)
                remaining[color] -= 1
                useful, matches = hand_value(remaining)
                return useful, color != GOLD, matches, player.tokens[color]

            return max(actions, key=discard_value)

        def collection_value(action: int) -> tuple[int, int, int, int]:
            hand = list(player.tokens)
            if action < Action.TAKE_DOUBLE:
                for color in TAKE_SETS[action]:
                    hand[color] += 1
            elif action < Action.BUY_MARKET:
                hand[action - Action.TAKE_DOUBLE] += 2
            elif obs.bank[GOLD]:
                hand[GOLD] += 1
            useful, matches = hand_value(hand)
            reserve_target = target_slot is not None and action == Action.RESERVE_MARKET + target_slot
            return useful, matches, reserve_target, -max(0, sum(hand) - HAND_LIMIT)

        return max(actions, key=collection_value)
