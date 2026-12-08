use crate::acquisition::minimum_turns;
use crate::endgame::noble_gain;
use crate::engine::*;

pub fn reserve_gold_budget(pos: &Position, deck_sizes: [usize; 3], player: &Player) -> i64 {
    let sources = pos.market.iter().flatten().count() + deck_sizes.iter().sum::<usize>();
    pos.bank[GOLD]
        .min((RESERVE_LIMIT - player.reserves.len()) as i64)
        .min(sources as i64)
}

pub fn purchase_turns(card: &Card, player: &Player, bank: &Gems, budget: i64) -> Option<i64> {
    minimum_turns(
        &card.cost,
        &player.bonuses,
        player.tokens.first_chunk().unwrap(),
        bank.first_chunk().unwrap(),
        player.tokens[GOLD],
        budget,
    )
}

fn best_action<Key: PartialOrd>(mask: Mask, key: impl Fn(usize) -> Key) -> usize {
    actions(mask)
        .map(|action| (action, key(action)))
        .reduce(|best, candidate| {
            if candidate.1 > best.1 {
                candidate
            } else {
                best
            }
        })
        .unwrap()
        .0
}

pub fn greedy(obs: &Observation, mask: Mask) -> usize {
    let pos = &obs.position;
    let player = &pos.players[obs.viewer];
    if mask.count_ones() == 1 {
        return actions(mask).next().unwrap();
    }
    if pos.phase == Phase::Payment {
        return CONFIRM_PAYMENT;
    }
    if pos.phase == Phase::Noble {
        return best_action(mask, |action| {
            obs.catalog.nobles[pos.nobles[action - CHOOSE_NOBLE].unwrap()].points
        });
    }
    let value = |card: &Card| {
        let points = card.points + noble_gain(&obs.catalog, pos, player, Some(card.color));
        if player.score + points >= pos.target {
            100.0 + points as f64
        } else {
            points as f64 + 2.4 / (1.0 + 0.28 * player.bonuses[card.color] as f64)
        }
    };
    let buys = mask & (bit(RESERVE_MARKET) - bit(BUY_MARKET));
    if buys != 0 {
        return best_action(buys, |action| {
            let id = if action < BUY_RESERVED {
                pos.market[action - BUY_MARKET].unwrap()
            } else {
                player.reserves[action - BUY_RESERVED].card.unwrap()
            };
            let card = &obs.catalog.cards[id];
            (
                value(card),
                -payment(card, &player.bonuses, &player.tokens)
                    .iter()
                    .sum::<i64>(),
            )
        });
    }
    let available = pos
        .market
        .iter()
        .enumerate()
        .filter_map(|(slot, id)| id.map(|id| (id, Some(slot))))
        .chain(
            player
                .reserves
                .iter()
                .filter_map(|reserve| reserve.card.map(|id| (id, None))),
        );
    let budget = reserve_gold_budget(pos, obs.deck_sizes, player);
    let target = available
        .filter_map(|(id, slot)| {
            let card = &obs.catalog.cards[id];
            purchase_turns(card, player, &pos.bank, budget)
                .map(|turns| (value(card) / (turns as f64 + 0.25).powf(1.5), card, slot))
        })
        .reduce(|best, candidate| {
            if candidate.0 > best.0 || (candidate.0 == best.0 && candidate.1.id < best.1.id) {
                candidate
            } else {
                best
            }
        });
    let Some((_, card, slot)) = target else {
        return actions(mask).next().unwrap();
    };
    let needs: Colors =
        std::array::from_fn(|color| (card.cost[color] - player.bonuses[color]).max(0));
    let total_need: i64 = needs.iter().sum();
    let hand_value = |hand: Gems| {
        let matches: i64 = needs
            .into_iter()
            .zip(hand)
            .map(|(need, held)| need.min(held))
            .sum();
        let mut useful = total_need.min(matches + hand[GOLD]);
        if hand.iter().sum::<i64>() > HAND_LIMIT {
            useful = useful.min(HAND_LIMIT);
        }
        (useful, matches)
    };
    if pos.phase == Phase::Discard {
        return best_action(mask, |action| {
            let color = action - DISCARD;
            let mut hand = player.tokens;
            hand[color] -= 1;
            let (useful, matches) = hand_value(hand);
            (useful, color != GOLD, matches, player.tokens[color])
        });
    }
    best_action(mask, |action| {
        let mut hand = player.tokens;
        if action < TAKE_DOUBLE {
            for &color in take_colors(action) {
                hand[color] += 1;
            }
        } else if action < BUY_MARKET {
            hand[action - TAKE_DOUBLE] += 2;
        } else if pos.bank[GOLD] != 0 {
            hand[GOLD] += 1;
        }
        let reserve_target = slot.is_some_and(|slot| action == RESERVE_MARKET + slot);
        let (useful, matches) = hand_value(hand);
        (
            useful,
            matches,
            reserve_target,
            -(hand.iter().sum::<i64>() - HAND_LIMIT).max(0),
        )
    })
}

pub struct Config {
    pub entropy: f64,
    pub confidence: f64,
    pub threat_score: i64,
    pub threat_probability: f64,
    pub disagreement: f64,
}

pub fn near_endgame(
    obs: &Observation,
    horizon: [f64; 2],
    threat_score: i64,
    threat_probability: f64,
) -> bool {
    obs.position
        .players
        .iter()
        .any(|player| player.score >= threat_score)
        || horizon
            .iter()
            .any(|&probability| probability >= threat_probability)
}

pub fn reasons(
    obs: &Observation,
    mask: Mask,
    policy: &[f64],
    entropy: f64,
    opponent_horizon: f64,
    config: &Config,
) -> Vec<&'static str> {
    let count = mask.count_ones();
    if count < 2 {
        return Vec::new();
    }
    let top = best_action(mask, |action| policy[action]);
    let confidence = policy[top];
    let mut reasons = Vec::new();
    if entropy / f64::from(count).ln() > config.entropy || confidence < config.confidence {
        reasons.push("uncertainty");
    }
    if obs.position.players[1 - obs.viewer].score >= config.threat_score
        || opponent_horizon >= config.threat_probability
    {
        reasons.push("opponent_threat");
    }
    if confidence < 1.0 {
        let prior = greedy(obs, mask);
        if prior != top && confidence - policy[prior] <= config.disagreement {
            reasons.push("disagreement");
        }
    }
    reasons
}
