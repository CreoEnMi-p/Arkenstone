use crate::random::{Random, Xoshiro};
use smallvec::{smallvec, SmallVec};
use std::sync::{Arc, LazyLock};

pub const COLORS: usize = 5;
pub const GOLD: usize = COLORS;
pub const MARKET_WIDTH: usize = 4;
pub const MARKET: usize = 3 * MARKET_WIDTH;
pub const RESERVE_LIMIT: usize = 3;
pub const MAX_NOBLES: usize = 5;
pub const HAND_LIMIT: i64 = 10;
pub const DISTINCT_LIMIT: i64 = 3;
pub const DOUBLE_STOCK: i64 = 4;
pub const TAKE_DOUBLE: usize = 25;
pub const BUY_MARKET: usize = TAKE_DOUBLE + COLORS;
pub const BUY_RESERVED: usize = BUY_MARKET + MARKET;
pub const RESERVE_MARKET: usize = BUY_RESERVED + RESERVE_LIMIT;
pub const RESERVE_DECK: usize = RESERVE_MARKET + MARKET;
pub const PASS: usize = RESERVE_DECK + 3;
pub const DISCARD: usize = PASS + 1;
pub const CHOOSE_NOBLE: usize = DISCARD + COLORS + 1;
pub const USE_GOLD: usize = CHOOSE_NOBLE + MAX_NOBLES;
pub const CONFIRM_PAYMENT: usize = USE_GOLD + COLORS;
pub const ACTIONS: usize = CONFIRM_PAYMENT + 1;

pub type Gems = [i64; COLORS + 1];
pub type Colors = [i64; COLORS];
pub type Mask = u128;
// Keep the largest standard tier inline. SmallVec spills for larger custom tiers.
type Deck = SmallVec<[usize; 40]>;
pub fn bit(action: usize) -> Mask {
    1_u128 << action
}
pub fn actions(mut mask: Mask) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let action = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(action)
    })
}

static TAKES: LazyLock<Vec<Vec<usize>>> = LazyLock::new(|| {
    let mut takes = Vec::new();
    for first in 0..COLORS {
        takes.push(vec![first]);
    }
    for first in 0..COLORS {
        for second in first + 1..COLORS {
            takes.push(vec![first, second]);
        }
    }
    for first in 0..COLORS {
        for second in first + 1..COLORS {
            for third in second + 1..COLORS {
                takes.push(vec![first, second, third]);
            }
        }
    }
    takes
});
static TAKE_MASKS: LazyLock<[Mask; 1 << COLORS]> = LazyLock::new(|| {
    std::array::from_fn(|stock| {
        let count = (stock.count_ones() as usize).min(DISTINCT_LIMIT as usize);
        TAKES
            .iter()
            .enumerate()
            .filter(|(_, colors)| {
                colors.len() == count && colors.iter().all(|color| stock & (1 << color) != 0)
            })
            .map(|(action, _)| bit(action))
            .sum()
    })
});

#[derive(Clone, Debug)]
pub struct Card {
    pub id: u64,
    pub level: usize,
    pub points: i64,
    pub color: usize,
    pub cost: Colors,
}

#[derive(Clone, Debug)]
pub struct Noble {
    pub id: u64,
    pub points: i64,
    pub requirements: Colors,
}

#[derive(Debug)]
pub struct Catalog {
    pub cards: Vec<Card>,
    pub nobles: Vec<Noble>,
    pub levels: [Vec<usize>; 3],
    pub max_points: i64,
}

impl Catalog {
    pub fn new(cards: Vec<Card>, nobles: Vec<Noble>) -> Result<Self, &'static str> {
        let mut levels = std::array::from_fn(|_| Vec::new());
        for (index, card) in cards.iter().enumerate() {
            if !(1..=3).contains(&card.level) || card.color >= COLORS {
                return Err("invalid card level or color");
            }
            levels[card.level - 1].push(index);
        }
        let max_points = cards
            .iter()
            .map(|card| card.points)
            .max()
            .unwrap_or_default();
        Ok(Self {
            cards,
            nobles,
            levels,
            max_points,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum Phase {
    Main,
    Payment,
    Discard,
    Noble,
    Terminal,
}

impl TryFrom<usize> for Phase {
    type Error = &'static str;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        [
            Self::Main,
            Self::Payment,
            Self::Discard,
            Self::Noble,
            Self::Terminal,
        ]
        .get(value)
        .copied()
        .ok_or("unknown phase")
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Reserve {
    pub level: usize,
    pub card: Option<usize>,
    pub hidden: bool,
}

#[derive(Clone, Debug, Default, Eq, Hash, PartialEq)]
pub struct Player {
    pub tokens: Gems,
    pub bonuses: Colors,
    pub purchased: SmallVec<[usize; 8]>,
    pub reserves: SmallVec<[Reserve; RESERVE_LIMIT]>,
    pub nobles: SmallVec<[usize; MAX_NOBLES]>,
    pub score: i64,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Payment {
    pub action: usize,
    pub tokens: Gems,
}

// World positions hold every reserve. An Observation uses the same layout with
// other players' hidden identities erased. Deck orders only exist in World.
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct Position {
    pub target: i64,
    pub bank: Gems,
    pub market: [Option<usize>; MARKET],
    pub nobles: SmallVec<[Option<usize>; MAX_NOBLES]>,
    pub players: SmallVec<[Player; 2]>,
    pub first: usize,
    pub active: usize,
    pub turn: usize,
    pub phase: Phase,
    pub payment: Option<Payment>,
    pub passes: usize,
    pub winners: Option<Vec<usize>>,
}

impl Position {
    fn eligible_nobles<'a>(&'a self, catalog: &'a Catalog) -> impl Iterator<Item = usize> + 'a {
        let bonus = &self.players[self.active].bonuses;
        self.nobles
            .iter()
            .enumerate()
            .filter_map(move |(slot, card)| {
                card.filter(|&noble| eligible(&catalog.nobles[noble], bonus))
                    .map(|_| slot)
            })
    }

    pub fn legal_mask(&self, catalog: &Catalog, decks: [usize; 3]) -> Mask {
        let pos = self;
        let player = &pos.players[pos.active];
        match pos.phase {
            Phase::Main => {
                let mut bits = 0;
                let mut stock = 0;
                for (color, &count) in pos.bank[..GOLD].iter().enumerate() {
                    if count != 0 {
                        stock |= 1 << color;
                    }
                    if count >= DOUBLE_STOCK {
                        bits |= bit(TAKE_DOUBLE + color);
                    }
                }
                bits |= TAKE_MASKS[stock];
                let can_reserve = player.reserves.len() < RESERVE_LIMIT;
                let can_pay = |card: usize| {
                    payment(&catalog.cards[card], &player.bonuses, &player.tokens)[GOLD]
                        <= player.tokens[GOLD]
                };
                for (slot, card) in pos
                    .market
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, card)| card.map(|card| (slot, card)))
                {
                    if can_reserve {
                        bits |= bit(RESERVE_MARKET + slot);
                    }
                    if can_pay(card) {
                        bits |= bit(BUY_MARKET + slot);
                    }
                }
                for (slot, reserve) in player.reserves.iter().enumerate() {
                    if can_pay(reserve.card.unwrap()) {
                        bits |= bit(BUY_RESERVED + slot);
                    }
                }
                if can_reserve {
                    for (level, size) in decks.into_iter().enumerate() {
                        if size != 0 {
                            bits |= bit(RESERVE_DECK + level);
                        }
                    }
                }
                if bits == 0 {
                    bit(PASS)
                } else {
                    bits
                }
            }
            Phase::Discard => player
                .tokens
                .iter()
                .enumerate()
                .filter(|(_, count)| **count != 0)
                .map(|(color, _)| bit(DISCARD + color))
                .sum(),
            Phase::Noble => self
                .eligible_nobles(catalog)
                .map(|slot| bit(CHOOSE_NOBLE + slot))
                .sum(),
            Phase::Payment => {
                let paid = pos.payment.unwrap().tokens;
                let mut bits = bit(CONFIRM_PAYMENT);
                if player.tokens[GOLD] > paid[GOLD] {
                    for (color, &count) in paid[..GOLD].iter().enumerate() {
                        if count != 0 {
                            bits |= bit(USE_GOLD + color);
                        }
                    }
                }
                bits
            }
            Phase::Terminal => 0,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Observation {
    pub catalog: Arc<Catalog>,
    pub position: Position,
    pub deck_sizes: [usize; 3],
    pub viewer: usize,
}

#[derive(Clone, Debug)]
pub struct World {
    pub catalog: Arc<Catalog>,
    pub position: Position,
    pub decks: [Deck; 3],
    draw_rngs: Option<[Xoshiro; 3]>,
}

pub struct Unseen(pub [Deck; 3]);

impl Observation {
    pub fn unseen(&self) -> Unseen {
        let mut known: SmallVec<[bool; 128]> = smallvec![false; self.catalog.cards.len()];
        for &card in self.position.market.iter().flatten() {
            known[card] = true;
        }
        for player in &self.position.players {
            for card in player
                .purchased
                .iter()
                .copied()
                .chain(player.reserves.iter().filter_map(|r| r.card))
            {
                known[card] = true;
            }
        }
        Unseen(std::array::from_fn(|tier| {
            self.catalog.levels[tier]
                .iter()
                .copied()
                .filter(|&card| !known[card])
                .collect()
        }))
    }
}

pub fn take_colors(action: usize) -> &'static [usize] {
    &TAKES[action]
}

pub fn payment(card: &Card, bonuses: &Colors, tokens: &Gems) -> Gems {
    let mut paid = [0; COLORS + 1];
    for color in 0..COLORS {
        let price = (card.cost[color] - bonuses[color]).max(0);
        paid[color] = price.min(tokens[color]);
        paid[GOLD] += price - paid[color];
    }
    paid
}

pub fn eligible(noble: &Noble, bonuses: &Colors) -> bool {
    bonuses
        .iter()
        .zip(noble.requirements)
        .all(|(&have, need)| have >= need)
}

impl World {
    pub fn inventory_is_valid(&self) -> bool {
        let mut counts: SmallVec<[u8; 128]> = smallvec![0_u8; self.catalog.cards.len()];
        for &card in self
            .position
            .market
            .iter()
            .flatten()
            .chain(self.decks.iter().flatten())
        {
            counts[card] = counts[card].saturating_add(1);
        }
        for player in &self.position.players {
            for card in player
                .purchased
                .iter()
                .copied()
                .chain(player.reserves.iter().filter_map(|r| r.card))
            {
                counts[card] = counts[card].saturating_add(1);
            }
        }
        let count = self.position.players.len();
        let colored = [4, 5, 7][count - 2];
        counts.into_iter().all(|count| count == 1)
            && self.position.bank.iter().enumerate().all(|(i, stock)| {
                stock
                    + self
                        .position
                        .players
                        .iter()
                        .map(|player| player.tokens[i])
                        .sum::<i64>()
                    == if i == GOLD { 5 } else { colored }
            })
    }

    pub fn new(
        catalog: Arc<Catalog>,
        count: usize,
        target: i64,
        first: usize,
        rng: &mut Random,
    ) -> Result<Self, &'static str> {
        if !(2..=4).contains(&count) || target < 1 || first >= count {
            return Err("invalid table rules or starting seat");
        }
        let mut decks: [Deck; 3] =
            std::array::from_fn(|level| Deck::from_slice(&catalog.levels[level]));
        let mut market = [None; MARKET];
        for (deck, slots) in decks
            .iter_mut()
            .zip(market.as_chunks_mut::<MARKET_WIDTH>().0)
        {
            rng.shuffle(deck);
            for slot in slots {
                *slot = deck.pop();
            }
        }
        let nobles = rng
            .sample_indices(catalog.nobles.len(), catalog.nobles.len().min(count + 1))
            .into_iter()
            .map(Some)
            .collect();
        let mut bank = [[4, 5, 7][count - 2]; COLORS + 1];
        bank[GOLD] = 5;
        let position = Position {
            target,
            bank,
            market,
            nobles,
            players: smallvec![Player::default(); count],
            first,
            active: first,
            turn: 0,
            phase: Phase::Main,
            payment: None,
            passes: 0,
            winners: None,
        };
        Ok(Self {
            catalog,
            position,
            decks,
            draw_rngs: None,
        })
    }

    pub fn observation(&self, viewer: usize) -> Observation {
        let mut position = self.position.clone();
        for (seat, player) in position.players.iter_mut().enumerate() {
            if seat != viewer {
                for reserve in &mut player.reserves {
                    if reserve.hidden {
                        reserve.card = None;
                    }
                }
            }
        }
        Observation {
            catalog: Arc::clone(&self.catalog),
            position,
            deck_sizes: self.deck_sizes(),
            viewer,
        }
    }

    pub fn sample(obs: &Observation, rng: &mut Random) -> Result<Self, &'static str> {
        Self::sample_compatible(obs, &obs.unseen(), rng)
    }

    pub fn sample_compatible(
        obs: &Observation,
        unseen: &Unseen,
        rng: &mut Random,
    ) -> Result<Self, &'static str> {
        let mut decks = unseen.0.clone();
        for deck in &mut decks {
            rng.shuffle(deck);
        }
        Self::determinize(obs, decks, None)
    }

    pub fn sample_lazy(
        obs: &Observation,
        unseen: &Unseen,
        seed: u64,
    ) -> Result<Self, &'static str> {
        let mut rng = Xoshiro::new(seed);
        // Independent tier streams make cloned pooled worlds share the same
        // draw order even when candidate actions draw from different tiers.
        let draw_rngs = std::array::from_fn(|_| Xoshiro::new(rng.next()));
        Self::determinize(obs, unseen.0.clone(), Some(draw_rngs))
    }

    fn determinize(
        obs: &Observation,
        decks: [Deck; 3],
        draw_rngs: Option<[Xoshiro; 3]>,
    ) -> Result<Self, &'static str> {
        let mut world = Self {
            catalog: Arc::clone(&obs.catalog),
            position: obs.position.clone(),
            decks,
            draw_rngs,
        };
        for player in &mut world.position.players {
            for reserve in &mut player.reserves {
                if reserve.card.is_none() {
                    reserve.card = Some(
                        Self::draw(&mut world.decks, &mut world.draw_rngs, reserve.level - 1)
                            .ok_or("inconsistent hidden reserves")?,
                    );
                }
            }
        }
        if world.deck_sizes() != obs.deck_sizes {
            return Err("observation and catalog disagree on unseen cards");
        }
        Ok(world)
    }

    pub fn deck_sizes(&self) -> [usize; 3] {
        std::array::from_fn(|tier| self.decks[tier].len())
    }

    fn draw(decks: &mut [Deck; 3], rngs: &mut Option<[Xoshiro; 3]>, tier: usize) -> Option<usize> {
        let deck = &mut decks[tier];
        if let Some(rngs) = rngs {
            if !deck.is_empty() {
                return Some(deck.swap_remove(rngs[tier].below(deck.len())));
            }
        }
        deck.pop()
    }

    pub fn legal_mask(&self) -> Mask {
        self.position.legal_mask(&self.catalog, self.deck_sizes())
    }

    pub fn step(&mut self, action: usize) -> Result<(), &'static str> {
        if action >= ACTIONS || self.legal_mask() & bit(action) == 0 {
            return Err("illegal action");
        }
        self.step_legal(action);
        Ok(())
    }

    pub fn step_legal(&mut self, action: usize) {
        let pos = &mut self.position;
        match pos.phase {
            Phase::Main => self.main_action(action),
            Phase::Discard => {
                let color = action - DISCARD;
                pos.players[pos.active].tokens[color] -= 1;
                pos.bank[color] += 1;
                self.after_action();
            }
            Phase::Noble => {
                self.award_noble(action - CHOOSE_NOBLE);
                self.end_turn();
            }
            Phase::Payment if action == CONFIRM_PAYMENT => self.complete_purchase(),
            Phase::Payment => {
                let paid = &mut pos.payment.as_mut().unwrap().tokens;
                paid[action - USE_GOLD] -= 1;
                paid[GOLD] += 1;
            }
            Phase::Terminal => unreachable!("terminal positions have no legal moves"),
        }
    }

    fn remove_market(&mut self, slot: usize) -> usize {
        let refill = Self::draw(&mut self.decks, &mut self.draw_rngs, slot / MARKET_WIDTH);
        std::mem::replace(&mut self.position.market[slot], refill).unwrap()
    }

    fn main_action(&mut self, action: usize) {
        let pos = &mut self.position;
        pos.passes = if action == PASS { pos.passes + 1 } else { 0 };
        let player = &mut pos.players[pos.active];
        if action < TAKE_DOUBLE {
            for &color in &TAKES[action] {
                pos.bank[color] -= 1;
                player.tokens[color] += 1;
            }
        } else if action < BUY_MARKET {
            let color = action - TAKE_DOUBLE;
            pos.bank[color] -= 2;
            player.tokens[color] += 2;
        } else if action < RESERVE_MARKET {
            self.start_purchase(action);
            return;
        } else if action < PASS {
            let hidden = action >= RESERVE_DECK;
            let card = if hidden {
                Self::draw(&mut self.decks, &mut self.draw_rngs, action - RESERVE_DECK).unwrap()
            } else {
                self.remove_market(action - RESERVE_MARKET)
            };
            let pos = &mut self.position;
            let player = &mut pos.players[pos.active];
            player.reserves.push(Reserve {
                level: self.catalog.cards[card].level,
                card: Some(card),
                hidden,
            });
            if pos.bank[GOLD] != 0 {
                pos.bank[GOLD] -= 1;
                player.tokens[GOLD] += 1;
            }
        }
        self.after_action();
    }

    fn start_purchase(&mut self, action: usize) {
        let pos = &mut self.position;
        let player = &mut pos.players[pos.active];
        let card = if action < BUY_RESERVED {
            pos.market[action - BUY_MARKET].unwrap()
        } else {
            let reserve = &mut player.reserves[action - BUY_RESERVED];
            reserve.hidden = false;
            reserve.card.unwrap()
        };
        let tokens = payment(&self.catalog.cards[card], &player.bonuses, &player.tokens);
        pos.payment = Some(Payment { action, tokens });
        if tokens[GOLD] < player.tokens[GOLD] && tokens[..GOLD].iter().any(|&count| count != 0) {
            pos.phase = Phase::Payment;
        } else {
            self.complete_purchase();
        }
    }

    fn complete_purchase(&mut self) {
        let pos = &mut self.position;
        let paid = pos.payment.take().unwrap();
        let card = if paid.action < BUY_RESERVED {
            self.remove_market(paid.action - BUY_MARKET)
        } else {
            pos.players[pos.active]
                .reserves
                .remove(paid.action - BUY_RESERVED)
                .card
                .unwrap()
        };
        let pos = &mut self.position;
        let player = &mut pos.players[pos.active];
        for (color, count) in paid.tokens.into_iter().enumerate() {
            player.tokens[color] -= count;
            pos.bank[color] += count;
        }
        player.purchased.push(card);
        player.bonuses[self.catalog.cards[card].color] += 1;
        player.score += self.catalog.cards[card].points;
        self.after_action();
    }

    fn after_action(&mut self) {
        if self.position.players[self.position.active]
            .tokens
            .iter()
            .sum::<i64>()
            > HAND_LIMIT
        {
            self.position.phase = Phase::Discard;
            return;
        }
        let (first, multiple) = {
            let mut eligible = self.position.eligible_nobles(&self.catalog);
            (eligible.next(), eligible.next().is_some())
        };
        if multiple {
            self.position.phase = Phase::Noble;
            return;
        }
        if let Some(slot) = first {
            self.award_noble(slot);
        }
        self.end_turn();
    }

    fn award_noble(&mut self, slot: usize) {
        let pos = &mut self.position;
        let noble = pos.nobles[slot].take().unwrap();
        let player = &mut pos.players[pos.active];
        player.nobles.push(noble);
        player.score += self.catalog.nobles[noble].points;
        pos.passes = 0;
    }

    fn end_turn(&mut self) {
        let pos = &mut self.position;
        pos.turn += 1;
        pos.active = (pos.active + 1) % pos.players.len();
        let any_reached =
            pos.active == pos.first && pos.players.iter().any(|player| player.score >= pos.target);
        if any_reached || pos.passes == pos.players.len() {
            let key = |player: &Player| (player.score, std::cmp::Reverse(player.purchased.len()));
            let best = pos.players.iter().map(key).max().unwrap();
            let mut winners: Vec<_> = pos
                .players
                .iter()
                .enumerate()
                .filter(|(_, player)| key(player) == best)
                .map(|(seat, _)| seat)
                .collect();
            if winners.len() != 1 {
                winners.clear();
            }
            pos.winners = Some(winners);
            pos.phase = Phase::Terminal;
        } else {
            pos.phase = Phase::Main;
        }
    }
}
