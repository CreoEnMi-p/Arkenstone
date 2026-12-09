use crate::engine::*;
use crate::gate::{purchase_turns, reserve_gold_budget};
use smallvec::SmallVec;

pub type Tactic = (usize, &'static str);
type Standing = (i64, i64);

fn standing(player: &Player) -> Standing {
    (player.score, -(player.purchased.len() as i64))
}

pub fn noble_gain(catalog: &Catalog, pos: &Position, player: &Player, color: Option<usize>) -> i64 {
    let mut bonuses = player.bonuses;
    if let Some(color) = color {
        bonuses[color] += 1;
    }
    pos.nobles
        .iter()
        .flatten()
        .map(|&id| &catalog.nobles[id])
        .filter(|noble| eligible(noble, &bonuses))
        .map(|noble| noble.points)
        .max()
        .unwrap_or_default()
}

fn affordable(card: &Card, player: &Player) -> bool {
    payment(card, &player.bonuses, &player.tokens)[GOLD] <= player.tokens[GOLD]
}

struct Race<'a> {
    obs: &'a Observation,
    unseen: Unseen,
}

impl Race<'_> {
    fn ceiling(
        &self,
        pos: &Position,
        decks: [usize; 3],
        refill: Option<usize>,
        hidden: bool,
        turns: i64,
    ) -> Standing {
        let opponent = &pos.players[1 - self.obs.viewer];
        let catalog = &self.obs.catalog;
        let best = standing(opponent);
        let gains: Colors =
            std::array::from_fn(|color| noble_gain(catalog, pos, opponent, Some(color)));
        let budget = if turns == 2 {
            reserve_gold_budget(pos, decks, opponent)
        } else {
            0
        };
        let market = pos.market.iter().enumerate().filter_map(|(slot, &card)| {
            if Some(slot) == refill {
                None
            } else {
                card
            }
        });
        // Projected worlds contain sampled private cards. Only public identities
        // are read here, with every possible hidden or replacement card bounded.
        let reserves = opponent
            .reserves
            .iter()
            .filter(|reserve| !reserve.hidden)
            .filter_map(|reserve| reserve.card);
        let unseen = self
            .unseen
            .0
            .iter()
            .enumerate()
            .filter(|&(tier, _)| {
                refill.is_some_and(|slot| pos.market[slot].is_some() && tier == slot / MARKET_WIDTH)
                    || (hidden
                        && opponent
                            .reserves
                            .iter()
                            .any(|r| r.hidden && r.level == tier + 1))
            })
            .flat_map(|(_, deck)| deck.iter().copied());
        let buys = market
            .chain(reserves)
            .chain(unseen)
            .filter_map(|id| {
                let card = &catalog.cards[id];
                (affordable(card, opponent)
                    || (turns == 2 && purchase_turns(card, opponent, &pos.bank, budget) == Some(2)))
                .then_some((opponent.score + card.points + gains[card.color], best.1 - 1))
            })
            .max();
        let reserve_open = opponent.reserves.len() < RESERVE_LIMIT
            && (pos.market.iter().any(Option::is_some) || decks.iter().any(|&size| size != 0));
        let mut wait = best;
        if hidden
            || pos.bank[..GOLD].iter().any(|&count| count != 0)
            || reserve_open
            || buys.is_none()
        {
            wait.0 += noble_gain(catalog, pos, opponent, None);
        }
        wait.max(buys.unwrap_or(best))
    }

    fn imminent(&self, pos: &Position, reply: Standing) -> bool {
        reply.0 >= pos.target && reply > standing(&pos.players[self.obs.viewer])
    }
}

fn refill_slot(pos: &Position, action: usize) -> Option<usize> {
    let action = pos.payment.map_or(action, |payment| payment.action);
    if !matches!(pos.phase, Phase::Main | Phase::Payment) {
        return None;
    }
    if (BUY_MARKET..BUY_RESERVED).contains(&action) {
        Some(action - BUY_MARKET)
    } else if (RESERVE_MARKET..RESERVE_DECK).contains(&action) {
        Some(action - RESERVE_MARKET)
    } else {
        None
    }
}

fn finish(
    mut world: World,
    turn: usize,
    discard_first: usize,
    check: &mut impl FnMut(&World) -> bool,
) -> bool {
    let pos = &world.position;
    if pos.winners.is_some() || pos.turn != turn {
        return check(&world);
    }
    if pos.phase == Phase::Payment {
        world.step_legal(CONFIRM_PAYMENT);
        return finish(world, turn, discard_first, check);
    }
    actions(world.legal_mask())
        .filter(|&action| pos.phase != Phase::Discard || action >= discard_first)
        .any(|action| {
            let mut child = world.clone();
            child.step_legal(action);
            finish(child, turn, action, check)
        })
}

fn project(world: &World, action: usize, mut check: impl FnMut(&World) -> bool) -> bool {
    let mut child = world.clone();
    child.step_legal(action);
    finish(child, world.position.turn, DISCARD, &mut check)
}

fn private_finish_cards(obs: &Observation) -> impl Iterator<Item = &Card> {
    let pos = &obs.position;
    let player = &pos.players[obs.viewer];
    player
        .reserves
        .iter()
        .filter_map(|reserve| reserve.card.map(|id| &obs.catalog.cards[id]))
        .filter(|card| obs.viewer != pos.first && player.score + card.points >= pos.target)
}

pub fn has_private_finish(obs: &Observation) -> bool {
    private_finish_cards(obs).next().is_some()
}

fn candidate(obs: &Observation) -> bool {
    obs.position
        .players
        .iter()
        .any(|player| player.score >= obs.position.target - 3)
}

pub fn solve(
    obs: &Observation,
    mask: Mask,
    proven_only: bool,
) -> Result<Option<Tactic>, &'static str> {
    solve_with_mode(obs, mask, proven_only, false)
}

pub fn root_tactic(obs: &Observation, mask: Mask) -> Result<(bool, Option<Tactic>), &'static str> {
    if !candidate(obs) {
        return Ok((false, None));
    }
    Ok((true, solve_with_mode(obs, mask, false, true)?))
}

fn solve_with_mode(
    obs: &Observation,
    mask: Mask,
    proven_only: bool,
    root_solver: bool,
) -> Result<Option<Tactic>, &'static str> {
    let actor = obs.viewer;
    let pos = &obs.position;
    let player = &pos.players[actor];
    let catalog = &obs.catalog;
    let race = Race {
        obs,
        unseen: obs.unseen(),
    };
    let world = World::sample_lazy(obs, &race.unseen, 0)?;
    if mask & !world.legal_mask() != 0 {
        return Err("endgame mask contains an illegal action");
    }
    let can_score_noble = player.score + noble_gain(catalog, pos, player, None) >= pos.target;
    let mut best_win = None;
    for action in actions(mask) {
        if pos.phase == Phase::Main
            && !can_score_noble
            && !(BUY_MARKET..RESERVE_MARKET).contains(&action)
        {
            continue;
        }
        let mut action_win = None;
        project(&world, action, |after| {
            let pos_after = &after.position;
            let me = standing(&pos_after.players[actor]);
            let win = if let Some(winners) = &pos_after.winners {
                winners.as_slice() == [actor] && (me.0 >= pos.target || !root_solver)
            } else {
                me.0 >= pos.target
                    && actor == pos.first
                    && me
                        > race.ceiling(
                            pos_after,
                            after.deck_sizes(),
                            refill_slot(pos, action),
                            true,
                            1,
                        )
            };
            if win {
                let candidate = (me, std::cmp::Reverse(action));
                action_win = Some(action_win.map_or(candidate, |current| candidate.max(current)));
            }
            win && !root_solver
        });
        if let Some(win) = action_win {
            if !root_solver {
                return Ok(Some((action, "forced_win")));
            }
            best_win = Some(best_win.map_or(win, |current| win.max(current)));
        }
    }
    if let Some((_, std::cmp::Reverse(action))) = best_win {
        return Ok(Some((action, "forced_win")));
    }

    let private: SmallVec<[_; RESERVE_LIMIT]> = private_finish_cards(obs).collect();
    if !private.is_empty() && matches!(pos.phase, Phase::Main | Phase::Discard | Phase::Noble) {
        for action in
            actions(mask).filter(|&action| pos.phase != Phase::Main || action < BUY_MARKET)
        {
            if project(&world, action, |after| {
                let after_pos = &after.position;
                if after_pos.winners.is_some() {
                    return false;
                }
                let me = &after_pos.players[actor];
                let best = private
                    .iter()
                    .filter(|card| affordable(card, me))
                    .map(|card| (me.score + card.points, -(me.purchased.len() as i64) - 1))
                    .max();
                best.is_some_and(|finish| {
                    finish > race.ceiling(after_pos, after.deck_sizes(), None, true, 1)
                })
            }) {
                return Ok(Some((action, "forced_two_turns")));
            }
        }
    }
    if proven_only {
        return Ok(None);
    }

    let opponent = &pos.players[1 - actor];
    let market_points = pos
        .market
        .iter()
        .flatten()
        .map(|&id| catalog.cards[id].points)
        .max()
        .unwrap_or_default();
    let noble_points = pos
        .nobles
        .iter()
        .flatten()
        .map(|&id| catalog.nobles[id].points)
        .max()
        .unwrap_or_default();
    if opponent.score < pos.target - market_points - noble_points
        && !opponent.reserves.iter().any(|r| !r.hidden)
    {
        return Ok(None);
    }
    let turns = if race.imminent(pos, race.ceiling(pos, obs.deck_sizes, None, false, 1)) {
        1
    } else if !root_solver && race.imminent(pos, race.ceiling(pos, obs.deck_sizes, None, false, 2))
    {
        2
    } else {
        return Ok(None);
    };
    let public_cards = bit(RESERVE_DECK) - bit(BUY_MARKET);
    for action in actions(mask & public_cards).chain(actions(mask & !public_cards)) {
        if project(&world, action, |after| {
            (root_solver && after.position.winners.as_deref() == Some(&[]))
                || (after.position.winners.is_none()
                    && !race.imminent(
                        &after.position,
                        race.ceiling(
                            &after.position,
                            after.deck_sizes(),
                            refill_slot(pos, action),
                            root_solver,
                            turns,
                        ),
                    ))
        }) {
            return Ok(Some((
                action,
                if turns == 1 {
                    "block_purchase"
                } else {
                    "block_race"
                },
            )));
        }
    }
    Ok(None)
}

pub fn proven_candidate(obs: &Observation) -> bool {
    let pos = &obs.position;
    let player = &pos.players[obs.viewer];
    let reserved = player
        .reserves
        .iter()
        .filter_map(|r| r.card)
        .map(|card| obs.catalog.cards[card].points);
    let market = pos
        .market
        .iter()
        .flatten()
        .map(|&card| obs.catalog.cards[card].points);
    let card_points = market.chain(reserved.clone()).max().unwrap_or_default();
    let noble_points = pos
        .nobles
        .iter()
        .flatten()
        .map(|&noble| obs.catalog.nobles[noble].points)
        .max()
        .unwrap_or_default();
    player.score + card_points + noble_points >= pos.target
        || (obs.viewer != pos.first
            && reserved
                .into_iter()
                .any(|points| player.score + points >= pos.target))
}
