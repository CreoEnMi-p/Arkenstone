use crate::acquisition::minimum_turns;
use crate::engine::*;
use rustc_hash::FxHasher;
use smallvec::SmallVec;
use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Weak};

pub const RAW: usize = 32;
pub const WIDTH: usize = RAW + 10;
const OWN: usize = MARKET;
const OPP: usize = OWN + RESERVE_LIMIT;
pub(crate) const NOBLES: usize = OPP + RESERVE_LIMIT;
pub(crate) const PLAYERS: usize = NOBLES + MAX_NOBLES;
const BANK: usize = PLAYERS + 2;
pub const ROWS: usize = BANK + 1;
const COLOR_START: usize = ROWS;
const HIGH_POINTS_START: usize = 25;
const COLOR_SUPPLY_START: usize = 17;
const COLOR_COST_START: usize = COLOR_SUPPLY_START + 3;
pub const COLOR_ROWS: usize = COLOR_START + COLORS;
const CANDIDATES: usize = MARKET + RESERVE_LIMIT;

pub(crate) fn visible_ownership_ids(obs: &Observation) -> [Option<usize>; PLAYERS] {
    let pos = &obs.position;
    let mut ids = [None; PLAYERS];
    ids[..OWN].copy_from_slice(&pos.market);
    for (seat, start) in [(obs.viewer, OWN), (1 - obs.viewer, OPP)] {
        for (index, reserve) in pos.players[seat].reserves.iter().enumerate() {
            ids[start + index] = reserve.card;
        }
    }
    ids[NOBLES..NOBLES + pos.nobles.len()].copy_from_slice(&pos.nobles);
    ids
}

thread_local! {
    static DECK_TOTALS: RefCell<DeckTotals> = RefCell::new(DeckTotals::default());
    static PLANS: RefCell<Vec<Plan>> = RefCell::new(Vec::with_capacity(CANDIDATES * CANDIDATES));
}

#[derive(Clone, Copy)]
struct Candidate {
    id: usize,
    market: bool,
    turns: Option<i64>,
}

#[derive(Clone, Copy)]
struct Plan {
    turns: i64,
    points: i64,
    first: u64,
    second: Option<u64>,
}

impl Plan {
    fn rank(self, gap: i64) -> (i64, u64, Option<u64>) {
        let turns = if self.points >= gap {
            self.turns
        } else {
            (self.turns * gap + self.points - 1) / self.points
        };
        (turns, self.first, self.second)
    }

    fn has(self, id: u64) -> bool {
        self.first == id || self.second == Some(id)
    }
}

#[derive(Clone, Debug)]
pub struct Clock {
    pub lower: Option<i64>,
    pub projected: Option<i64>,
    pub gap: i64,
    pub frontier: Vec<(i64, i64)>,
}

#[derive(Clone)]
pub struct Physics {
    pub clock: Clock,
    pub market_turns: [Option<i64>; MARKET],
    pub reserved_turns: [Option<i64>; RESERVE_LIMIT],
    pub blocks: [Option<i64>; MARKET],
}

fn second_leg(card: &Card, bonus: &Colors, held: &Gems, bank: &Gems, reserve: i64) -> Option<i64> {
    let (mut cost, mut shortfall, mut stock_gap, mut slowest) = (0, 0, 0, 0);
    let gold = held[GOLD];
    for i in 0..COLORS {
        let price = (card.cost[i] - bonus[i]).max(0);
        cost += price;
        let need = (price - held[i]).max(0);
        shortfall += need;
        stock_gap += (need - bank[i]).max(0);
        let after_gold = need - gold;
        if after_gold > slowest {
            let doubles = ((bank[i] - DOUBLE_STOCK).div_euclid(2) + 1).max(0);
            slowest = slowest.max(after_gold - (after_gold / 2).min(doubles));
        }
    }
    if cost > HAND_LIMIT || stock_gap > gold + reserve {
        return None;
    }
    Some(
        1 + slowest
            .max((shortfall - gold + DISTINCT_LIMIT - 1).div_euclid(DISTINCT_LIMIT))
            .max(stock_gap - gold),
    )
}

pub fn physics(obs: &Observation, seat: usize, with_frontier: bool) -> Physics {
    PLANS.with_borrow_mut(|plans| {
        plans.clear();
        physics_with_plans(obs, seat, with_frontier, plans)
    })
}

// Payment adjustments and many parent/child transitions leave a seat's
// physics inputs unchanged. Match the complete dependency set, even on a
// hash collision, and omit turn, actor, phase, and the other seat's hand.
#[derive(Eq, Hash, PartialEq)]
struct PhysicsKey {
    catalog: usize,
    target: i64,
    market: [Option<usize>; MARKET],
    nobles: SmallVec<[Option<usize>; MAX_NOBLES]>,
    reserve_sources: usize,
    reserved: SmallVec<[Option<usize>; RESERVE_LIMIT]>,
    bank: Gems,
    held: Gems,
    bonus: Colors,
    score: i64,
}

struct PhysicsEntry {
    key: PhysicsKey,
    _catalog: Arc<Catalog>,
    value: Physics,
}

thread_local! {
    static PHYSICS_CACHE: std::cell::RefCell<[Option<PhysicsEntry>; 32]> = std::cell::RefCell::new(
        std::array::from_fn(|_| None),
    );
    static TURN_CACHE: std::cell::RefCell<[(u64, i8); 1024]> = const {
        std::cell::RefCell::new([(u64::MAX, -1); 1024])
    };
}

fn cached_physics(obs: &Observation, seat: usize) -> Physics {
    let pos = &obs.position;
    let player = &pos.players[seat];
    let key = PhysicsKey {
        catalog: Arc::as_ptr(&obs.catalog) as usize,
        target: pos.target,
        market: pos.market,
        nobles: pos.nobles.clone(),
        reserve_sources: obs.deck_sizes.iter().sum(),
        reserved: player.reserves.iter().map(|r| r.card).collect(),
        bank: pos.bank,
        held: player.tokens,
        bonus: player.bonuses,
        score: player.score,
    };
    let mut hash = FxHasher::default();
    key.hash(&mut hash);
    PHYSICS_CACHE.with_borrow_mut(|cache| {
        let entry = &mut cache[hash.finish() as usize & 31];
        if let Some(previous) = entry.as_ref().filter(|previous| previous.key == key) {
            return previous.value.clone();
        }
        let value = physics(obs, seat, false);
        *entry = Some(PhysicsEntry {
            key,
            _catalog: Arc::clone(&obs.catalog),
            value: value.clone(),
        });
        value
    })
}

fn cached_turns(
    cost: &Colors,
    bonuses: &Colors,
    held: &Gems,
    bank: &Gems,
    reserve: i64,
) -> Option<i64> {
    let net: Colors = std::array::from_fn(|color| (cost[color] - bonuses[color]).max(0));
    let colored = &held[..GOLD];
    let stock = &bank[..GOLD];
    let compute = || {
        minimum_turns(
            &net,
            &[0; COLORS],
            colored.try_into().unwrap(),
            stock.try_into().unwrap(),
            held[GOLD],
            reserve,
        )
    };
    let mut key = 0_u64;
    for (&value, bits) in net
        .iter()
        .chain(colored)
        .zip(std::iter::repeat_n(4, 2 * COLORS))
        .chain(
            stock
                .iter()
                .chain([&held[GOLD], &reserve])
                .zip(std::iter::repeat_n(3, COLORS + 2)),
        )
    {
        if !(0..1_i64 << bits).contains(&value) {
            return compute();
        }
        key = (key << bits) | value as u64;
    }
    let slot = crate::random::mix64(key) as usize & 1023;
    TURN_CACHE.with_borrow_mut(|cache| {
        let (old_key, value) = &mut cache[slot];
        if *old_key != key {
            *value = compute().map_or(-1, |value| value as i8);
            *old_key = key;
        }
        (*value >= 0).then_some(i64::from(*value))
    })
}

type SecondLegs = (Gems, i64, [Option<i64>; CANDIDATES]);

fn physics_with_plans(
    obs: &Observation,
    seat: usize,
    with_frontier: bool,
    plans: &mut Vec<Plan>,
) -> Physics {
    let pos = &obs.position;
    let player = &pos.players[seat];
    let market_count = pos.market.iter().flatten().count();
    let sources = (market_count + obs.deck_sizes.iter().sum::<usize>()) as i64;
    let reserve = pos.bank[GOLD]
        .min((RESERVE_LIMIT - player.reserves.len()) as i64)
        .min(sources);
    let costs = |id: usize| {
        cached_turns(
            &obs.catalog.cards[id].cost,
            &player.bonuses,
            &player.tokens,
            &pos.bank,
            reserve,
        )
    };
    let mut candidates = SmallVec::<[Candidate; CANDIDATES]>::new();
    let mut market_turns = [None; MARKET];
    let mut reserved_turns = [None; RESERVE_LIMIT];
    for (slot, card) in pos.market.iter().enumerate() {
        if let Some(id) = card {
            let turns = costs(*id);
            market_turns[slot] = turns;
            candidates.push(Candidate {
                id: *id,
                market: true,
                turns,
            });
        }
    }
    for (slot, reserve) in player.reserves.iter().enumerate() {
        if let Some(id) = reserve.card {
            let turns = costs(id);
            reserved_turns[slot] = turns;
            candidates.push(Candidate {
                id,
                market: false,
                turns,
            });
        }
    }

    let mut nobles: SmallVec<[_; MAX_NOBLES]> = pos
        .nobles
        .iter()
        .flatten()
        .map(|&id| &obs.catalog.nobles[id])
        .collect();
    nobles.sort_unstable_by_key(|noble| (std::cmp::Reverse(noble.points), noble.id));
    let ceiling = obs.catalog.max_points + nobles.first().map_or(0, |noble| noble.points);
    let gap = (pos.target - player.score).max(0);
    let lower = if gap == 0 {
        Some(0)
    } else if ceiling > 0 {
        Some(1 + (gap - 1) / ceiling)
    } else {
        None
    };

    // All cards of the same first color share the hypothetical bonus and noble awards.
    let gains: [(Colors, i64, [i64; COLORS]); COLORS] = std::array::from_fn(|color| {
        let mut bonus = player.bonuses;
        bonus[color] += 1;
        let first = nobles.iter().position(|noble| eligible(noble, &bonus));
        let next = std::array::from_fn(|second| {
            let mut bonus = bonus;
            bonus[second] += 1;
            nobles
                .iter()
                .enumerate()
                .find(|(index, noble)| Some(*index) != first && eligible(noble, &bonus))
                .map_or(0, |(_, noble)| noble.points)
        });
        (bonus, first.map_or(0, |index| nobles[index].points), next)
    });
    let mut second_legs: [Option<SecondLegs>; COLORS] = [None; COLORS];
    for first in candidates.iter().filter(|card| card.turns.is_some()) {
        let card = &obs.catalog.cards[first.id];
        let turns = first.turns.unwrap();
        let (bonus, first_gain, next_gains) = &gains[card.color];
        let points = card.points + first_gain;
        plans.push(Plan {
            turns,
            points,
            first: card.id,
            second: None,
        });
        let paid = payment(card, &player.bonuses, &player.tokens);
        let spent: Gems = std::array::from_fn(|i| paid[i].min(player.tokens[i]));
        let held = std::array::from_fn(|i| player.tokens[i] - spent[i]);
        let bank: Gems = std::array::from_fn(|i| pos.bank[i] + spent[i]);
        let slots = player.reserves.len() - usize::from(!first.market);
        let reserve = bank[GOLD]
            .min((RESERVE_LIMIT - slots) as i64)
            .min(sources - i64::from(first.market));
        // After the bonus, the remaining hand and bank only depend on spent
        // tokens. Equal first-leg resources share all second-leg estimates.
        let cached = &mut second_legs[card.color];
        if cached.as_ref().is_none_or(|(last_spent, last_reserve, _)| {
            *last_spent != spent || *last_reserve != reserve
        }) {
            let mut times = [None; CANDIDATES];
            for (time, candidate) in times.iter_mut().zip(&candidates) {
                *time = second_leg(
                    &obs.catalog.cards[candidate.id],
                    bonus,
                    &held,
                    &bank,
                    reserve,
                );
            }
            *cached = Some((spent, reserve, times));
        }
        let (_, _, times) = cached.as_ref().unwrap();
        for (candidate, next) in candidates.iter().zip(times) {
            if let Some(next) = next.filter(|_| candidate.id != first.id) {
                let second = &obs.catalog.cards[candidate.id];
                plans.push(Plan {
                    turns: turns + next,
                    points: points + second.points + next_gains[second.color],
                    first: card.id,
                    second: Some(second.id),
                });
            }
        }
    }
    let mut blocks = [None; MARKET];
    let projected = if gap == 0 {
        blocks.fill(Some(0));
        Some(0)
    } else {
        let best = plans
            .iter()
            .copied()
            .filter(|plan| plan.points > 0)
            .min_by_key(|plan| plan.rank(gap));
        best.map(|best| {
            let base = best.rank(gap).0;
            for (slot, &card) in pos.market.iter().enumerate() {
                if let Some(card) = card {
                    let id = obs.catalog.cards[card].id;
                    blocks[slot] = if best.has(id) {
                        plans
                            .iter()
                            .copied()
                            .filter(|plan| plan.points > 0 && !plan.has(id))
                            .map(|plan| plan.rank(gap).0 - base)
                            .min()
                    } else {
                        Some(0)
                    };
                }
            }
            base
        })
    };
    let mut frontier = Vec::new();
    if with_frontier {
        frontier.push((0, 0));
        let size = plans
            .iter()
            .map(|plan| plan.turns)
            .max()
            .unwrap_or_default() as usize
            + 1;
        let mut by_turn = vec![0; size];
        for plan in &*plans {
            by_turn[plan.turns as usize] = by_turn[plan.turns as usize].max(plan.points);
        }
        for (turn, points) in by_turn.into_iter().enumerate() {
            if points > frontier.last().unwrap().1 {
                frontier.push((turn as i64, points));
            }
        }
    }
    Physics {
        clock: Clock {
            lower,
            projected,
            gap,
            frontier,
        },
        market_turns,
        reserved_turns,
        blocks,
    }
}

fn scale(value: i64, denominator: i64) -> f32 {
    (value as f64 / denominator as f64) as f32
}
fn estimated(value: Option<i64>) -> f32 {
    value.map_or(-1.0, |v| scale(v, 10))
}

fn row(tokens: &mut [f32], slot: usize) -> &mut [f32] {
    let row = &mut tokens[slot * WIDTH..(slot + 1) * WIDTH];
    row[0] = 1.0;
    row
}

fn card_row(row: &mut [f32], card: Option<&Card>, reserve: &Reserve, pending: bool, target: i64) {
    row[reserve.level] = 1.0;
    row[4] = indicator(card.is_some());
    row[5] = indicator(reserve.hidden);
    row[6] = indicator(pending);
    if let Some(card) = card {
        row[7] = scale(card.points, target);
        row[8 + card.color] = 1.0;
        for (i, cost) in card.cost.into_iter().enumerate() {
            row[13 + i] = scale(cost, 10);
        }
    }
}

pub fn encode(
    obs: &Observation,
    mask: Mask,
    domain: bool,
    color_entities: bool,
    tokens: &mut [f32],
    legal: &mut [bool],
) {
    let pos = &obs.position;
    let viewer = obs.viewer;
    let seats = [viewer, 1 - viewer];
    let target = pos.target;
    for action in actions(mask) {
        legal[action] = true;
    }
    let prior = domain.then(|| seats.map(|seat| cached_physics(obs, seat)));
    let pending = pos.payment.map(|payment| payment.action);
    for (slot, id) in pos.market.iter().enumerate() {
        if let Some(id) = *id {
            let card = &obs.catalog.cards[id];
            let row = row(tokens, slot);
            card_row(
                row,
                Some(card),
                &Reserve {
                    card: Some(id),
                    level: card.level,
                    hidden: false,
                },
                pending == Some(BUY_MARKET + slot),
                target,
            );
            if let Some(prior) = &prior {
                for (i, feature) in prior.iter().enumerate() {
                    row[RAW + i] = estimated(feature.market_turns[slot]);
                    row[RAW + 2 + i] = estimated(feature.blocks[slot]);
                }
            }
        }
    }
    for (relative, seat) in seats.into_iter().enumerate() {
        let player = &pos.players[seat];
        for (slot, reserve) in player.reserves.iter().enumerate() {
            let row = row(
                tokens,
                if relative == 0 {
                    OWN + slot
                } else {
                    OPP + slot
                },
            );
            card_row(
                row,
                reserve.card.map(|id| &obs.catalog.cards[id]),
                reserve,
                relative == 0 && pending == Some(BUY_RESERVED + slot),
                target,
            );
            if let Some(prior) = &prior {
                row[RAW..RAW + 4].fill(-1.0);
                row[RAW + relative] = estimated(prior[relative].reserved_turns[slot]);
            }
        }
        let row = row(tokens, PLAYERS + relative);
        for (i, &count) in player.tokens.iter().chain(&player.bonuses).enumerate() {
            row[i + 1] = scale(count, 10);
        }
        row[12] = scale(player.score, target);
        row[13] = scale(player.purchased.len() as i64, 20);
        row[14] = scale(player.reserves.len() as i64, RESERVE_LIMIT as i64);
        row[15] = scale(player.nobles.len() as i64, MAX_NOBLES as i64);
        if let Some(prior) = &prior {
            let clock = &prior[relative].clock;
            let progress = clock
                .projected
                .zip(prior[0].clock.projected)
                .map(|(theirs, own)| theirs - own);
            row[RAW] = estimated(clock.lower);
            row[RAW + 1] = estimated(clock.projected);
            row[RAW + 2] = scale(clock.gap, target);
            row[RAW + 3] = estimated(progress);
            row[RAW + 4] = indicator(progress.is_some());
        }
    }
    for (slot, id) in pos.nobles.iter().enumerate() {
        if let Some(id) = *id {
            let noble = &obs.catalog.nobles[id];
            let row = row(tokens, NOBLES + slot);
            row[1] = scale(noble.points, target);
            for (color, need) in noble.requirements.into_iter().enumerate() {
                row[2 + color] = scale(need, 5);
                if domain {
                    for (i, seat) in seats.into_iter().enumerate() {
                        row[RAW + i * COLORS + color] =
                            scale((need - pos.players[seat].bonuses[color]).max(0), 5);
                    }
                }
            }
        }
    }
    let row = row(tokens, BANK);
    for (i, count) in pos.bank.into_iter().enumerate() {
        row[1 + i] = scale(count, 7);
    }
    for (i, count) in obs.deck_sizes.into_iter().enumerate() {
        row[7 + i] = scale(count as i64, 40);
    }
    row[10 + pos.phase as usize] = 1.0;
    row[15] = scale(pos.turn as i64, 100);
    row[16] = indicator(viewer == pos.first);
    row[17] = scale(target, 15);
    row[18] = scale(pos.passes as i64, 2);
    if let Some(payment) = pos.payment {
        for (i, count) in payment.tokens.into_iter().enumerate() {
            row[19 + i] = scale(count, 10);
        }
    }
    if color_entities {
        public_tier_and_color_rows(obs, seats, tokens);
    }
}

#[derive(Clone, Copy, Default)]
struct Tier {
    count: i64,
    by_color: Colors,
    high_points: i64,
    costs: Colors,
}

impl Tier {
    fn count_card(&mut self, card: &Card, direction: i64) {
        self.count += direction;
        self.by_color[card.color] += direction;
        self.high_points += direction * i64::from(card.points >= 3);
        for (sum, cost) in self.costs.iter_mut().zip(card.cost) {
            *sum += direction * cost;
        }
    }
}

#[derive(Default)]
struct DeckTotals {
    catalog: Weak<Catalog>,
    tiers: [Tier; 3],
}

fn unseen_tiers(obs: &Observation) -> [Tier; 3] {
    let mut tiers = DECK_TOTALS.with_borrow_mut(|cache| {
        if cache.catalog.as_ptr() != Arc::as_ptr(&obs.catalog) {
            cache.catalog = Arc::downgrade(&obs.catalog);
            cache.tiers = [Tier::default(); 3];
            for card in &obs.catalog.cards {
                cache.tiers[card.level - 1].count_card(card, 1);
            }
        }
        cache.tiers
    });
    let cards = &obs.catalog.cards;
    let mut seen: SmallVec<[u64; 2]> = smallvec::smallvec![0; cards.len().div_ceil(64)];
    let mut reveal = |id: usize| {
        let word = &mut seen[id / 64];
        let bit = 1 << (id % 64);
        if *word & bit == 0 {
            *word |= bit;
            let card = &cards[id];
            tiers[card.level - 1].count_card(card, -1);
        }
    };
    for &id in obs.position.market.iter().flatten() {
        reveal(id);
    }
    for player in &obs.position.players {
        for &id in &player.purchased {
            reveal(id);
        }
        for reserve in &player.reserves {
            if let Some(id) = reserve.card.filter(|_| !reserve.hidden) {
                reveal(id);
            }
        }
    }
    for (tier, size) in tiers.iter_mut().zip(obs.deck_sizes) {
        if size == 0 {
            *tier = Tier::default();
        }
    }
    tiers
}

fn public_tier_and_color_rows(obs: &Observation, seats: [usize; 2], tokens: &mut [f32]) {
    let pos = &obs.position;
    let cards = &obs.catalog.cards;
    let tiers = unseen_tiers(obs);
    let bank = row(tokens, BANK);
    for (i, tier) in tiers.iter().enumerate() {
        bank[HIGH_POINTS_START + i] = scale(tier.high_points, tier.count.max(1));
    }
    let market_scale = 10 * pos.market.iter().flatten().count().max(1) as i64;
    let noble_scale = 5 * pos.nobles.iter().flatten().count().max(1) as i64;
    for color in 0..COLORS {
        let row = row(tokens, COLOR_START + color);
        row[1 + color] = 1.0;
        row[6] = scale(pos.bank[color], 7);
        let market = || pos.market.iter().flatten().map(|&id| cards[id].cost[color]);
        let nobles = || {
            pos.nobles
                .iter()
                .flatten()
                .map(|&id| obs.catalog.nobles[id].requirements[color])
        };
        row[11] = scale(market().sum(), market_scale);
        row[14] = scale(nobles().sum(), noble_scale);
        for (relative, seat) in seats.into_iter().enumerate() {
            let player = &pos.players[seat];
            let held = player.tokens[color];
            let bonus = player.bonuses[color];
            row[7 + relative] = scale(held, 10);
            row[9 + relative] = scale(bonus, 10);
            row[12 + relative] = scale(
                market().map(|cost| (cost - bonus - held).max(0)).sum(),
                market_scale,
            );
            row[15 + relative] = scale(
                nobles().map(|cost| (cost - bonus).max(0)).sum(),
                noble_scale,
            );
        }
        for (i, tier) in tiers.iter().enumerate() {
            let count = tier.count.max(1);
            row[COLOR_SUPPLY_START + i] = scale(tier.by_color[color], count);
            row[COLOR_COST_START + i] = scale(tier.costs[color], 10 * count);
        }
    }
}

fn indicator(value: bool) -> f32 {
    u8::from(value) as f32
}

// Compact observation ABI shared with nn/compact.py. Indices are one-based,
// zero denotes absence. Physics uses signed little-endian integers before
// normalization; public unseen-tier sums use unsigned little-endian integers.
const CARD_SLOTS: usize = MARKET + 2 * RESERVE_LIMIT;
const PLAYER_BYTES: usize = 15;
const BANK_BYTES: usize = 20;
const NOBLE_OFFSET: usize = 2 * CARD_SLOTS;
const PLAYER_OFFSET: usize = NOBLE_OFFSET + MAX_NOBLES;
const BANK_OFFSET: usize = PLAYER_OFFSET + 2 * PLAYER_BYTES;
const PHYSICS_OFFSET: usize = BANK_OFFSET + BANK_BYTES;
const CLOCK_OFFSET: usize = PHYSICS_OFFSET + CARD_SLOTS * 16;
const TIER_OFFSET: usize = CLOCK_OFFSET + 24;
pub const COMPACT_BYTES: usize = TIER_OFFSET + 72;

pub fn validate_compact(catalog: &Catalog) -> Result<(), &'static str> {
    if catalog.cards.len() > 254
        || catalog.nobles.len() > 254
        || catalog
            .cards
            .iter()
            .any(|c| !(0..=15).contains(&c.points) || c.cost.iter().any(|x| !(0..=15).contains(x)))
        || catalog.nobles.iter().any(|n| {
            !(0..=15).contains(&n.points) || n.requirements.iter().any(|x| !(0..=15).contains(x))
        })
    {
        return Err("compact observations require at most 254 cards and nobles, with points and costs within 0..15");
    }
    Ok(())
}

pub fn encode_compact(
    obs: &Observation,
    mask: Mask,
    domain: bool,
    color: bool,
    out: &mut [u8],
    legal: &mut [bool],
) {
    let pos = &obs.position;
    let seats = [obs.viewer, 1 - obs.viewer];
    let pending = pos.payment.map(|payment| payment.action);
    let prior = domain.then(|| seats.map(|seat| cached_physics(obs, seat)));
    out.fill(0);
    legal.fill(false);
    for action in actions(mask) {
        legal[action] = true;
    }
    let id = |index: Option<usize>| index.map_or(0, |index| (index + 1) as u8);
    let estimates = |slot: usize, values: [Option<i64>; 4], out: &mut [u8]| {
        let mut offset = PHYSICS_OFFSET + slot * 16;
        for value in values {
            write_estimate(out, &mut offset, value);
        }
    };
    for (slot, &index) in pos.market.iter().enumerate() {
        if let Some(index) = index {
            out[slot] = id(Some(index));
            out[CARD_SLOTS + slot] = obs.catalog.cards[index].level as u8
                | (u8::from(pending == Some(BUY_MARKET + slot)) << 3);
            if let Some([own, other]) = &prior {
                estimates(
                    slot,
                    [
                        own.market_turns[slot],
                        other.market_turns[slot],
                        own.blocks[slot],
                        other.blocks[slot],
                    ],
                    out,
                );
            }
        }
    }
    for (relative, seat) in seats.into_iter().enumerate() {
        let player = &pos.players[seat];
        for (index, reserve) in player.reserves.iter().enumerate() {
            let slot = (if relative == 0 { OWN } else { OPP }) + index;
            out[slot] = id(reserve.card);
            out[CARD_SLOTS + slot] = reserve.level as u8
                | (u8::from(reserve.hidden) << 2)
                | (u8::from(relative == 0 && pending == Some(BUY_RESERVED + index)) << 3);
            if let Some(prior) = &prior {
                let mut values = [None; 4];
                values[relative] = prior[relative].reserved_turns[index];
                estimates(slot, values, out);
            }
        }
        let row = &mut out[PLAYER_OFFSET + relative * PLAYER_BYTES..][..PLAYER_BYTES];
        for (cell, &count) in row
            .iter_mut()
            .zip(player.tokens.iter().chain(&player.bonuses))
        {
            *cell = count as u8;
        }
        row[11] = player.score as u8;
        row[12] = player.purchased.len() as u8;
        row[13] = player.reserves.len() as u8;
        row[14] = player.nobles.len() as u8;
        if let Some(prior) = &prior {
            let clock = &prior[relative].clock;
            let progress = clock
                .projected
                .zip(prior[0].clock.projected)
                .map(|(theirs, own)| theirs - own);
            let mut offset = CLOCK_OFFSET + relative * 12;
            for value in [clock.lower, clock.projected, progress] {
                write_estimate(out, &mut offset, value);
            }
        }
    }
    for (cell, &index) in out[NOBLE_OFFSET..PLAYER_OFFSET].iter_mut().zip(&pos.nobles) {
        *cell = id(index);
    }
    let bank = &mut out[BANK_OFFSET..PHYSICS_OFFSET];
    for (cell, count) in bank.iter_mut().zip(pos.bank) {
        *cell = count as u8;
    }
    for (cell, count) in bank[6..].iter_mut().zip(obs.deck_sizes) {
        *cell = count as u8;
    }
    bank[9] = pos.phase as u8;
    bank[10..12].copy_from_slice(&(pos.turn as u16).to_le_bytes());
    bank[12] = u8::from(obs.viewer == pos.first);
    bank[13] = pos.passes as u8;
    if let Some(payment) = pos.payment {
        for (cell, count) in bank[14..].iter_mut().zip(payment.tokens) {
            *cell = count as u8;
        }
    }
    if color {
        let tiers = unseen_tiers(obs);
        for (row, tier) in out[TIER_OFFSET..]
            .as_chunks_mut::<24>()
            .0
            .iter_mut()
            .zip(tiers)
        {
            for (cell, value) in row.as_chunks_mut::<2>().0.iter_mut().zip(
                [tier.count, tier.high_points]
                    .into_iter()
                    .chain(tier.by_color)
                    .chain(tier.costs),
            ) {
                cell.copy_from_slice(&(value as u16).to_le_bytes());
            }
        }
    }
}

fn write_estimate(out: &mut [u8], offset: &mut usize, value: Option<i64>) {
    out[*offset..*offset + 4].copy_from_slice(&(value.unwrap_or(-10) as i32).to_le_bytes());
    *offset += 4;
}
