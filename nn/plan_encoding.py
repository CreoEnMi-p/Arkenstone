"""Plan tensor rows appended to the fixed entity layout."""
from features.plans import MAX_PLAN_CARDS, PLANS_PER_PLAYER, PlanConfig, plan_position
from engine.actions import MARKET_SLOTS, RESERVE_LIMIT

# Use one-based entity and action references, leaving zero for padding.
PLAN_FIRST = 1
PLAN_CARDS = slice(2, 2 + MAX_PLAN_CARDS)
PLAN_FEATURES = slice(PLAN_CARDS.stop, PLAN_CARDS.stop + 16)
PLAN_FEATURE_WIDTH = PLAN_FEATURES.stop - PLAN_FEATURES.start


def plan_rows(obs, mask, config: PlanConfig, width: int, player_start: int):
    rows = []
    for owner, options in enumerate(plan_position(obs, mask, config)):
        for plan in options.candidates:
            route, rival = plan.route, plan.alternative
            seat = obs.viewer if owner == 0 else 1 - obs.viewer
            target = obs.rules.target_points
            def reference(slot):
                return slot + 1 + (RESERVE_LIMIT * owner if slot >= MARKET_SLOTS else 0)

            order = [reference(slot) for slot in route.cards]
            features = (
                route.turns / 20, route.points / target,
                -1.0 if route.hit is None else route.hit / 20, route.savings / 20, plan.conflict,
                -1.0 if plan.removal_turns is None else plan.removal_turns / 20,
                -1.0 if rival is None else rival.turns / 20, 0.0 if rival is None else rival.points / target,
                *(n / 7 for n in route.demand),
                plan.score, obs.players[seat].score / target,
            )
            row = [player_start + owner + 1, (route.first + 1) if route.first is not None and owner == 0 else 0,
                   *order, *([0] * (MAX_PLAN_CARDS - len(order))), *features]
            rows.append(row + [0.0] * (width - len(row)))
        rows.extend([[0.0] * width for _ in range(PLANS_PER_PLAYER - len(options.candidates))])
    return rows
