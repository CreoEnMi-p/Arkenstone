use crate::endgame::{self, Tactic};
use crate::engine::{
    actions, Catalog, Mask, Observation, Phase, Position, Unseen, World, ACTIONS, BUY_RESERVED,
    RESERVE_LIMIT, RESERVE_MARKET,
};
use crate::random::{mix64, Random, Xoshiro};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

type BaseConfigWire = (
    usize,
    Option<usize>,
    Option<usize>,
    f64,
    f64,
    bool,
    Option<usize>,
    f64,
    f64,
    bool,
    usize,
);

#[derive(pyo3::FromPyObject)]
pub enum ConfigWire {
    Advanced((BaseConfigWire, bool, bool)),
    Base(BaseConfigWire),
}

#[derive(Clone, Copy)]
pub struct Config {
    pub simulations: usize,
    depth: Option<usize>,
    candidates: Option<usize>,
    value_weight: f64,
    gumbel_scale: f64,
    minmax: bool,
    turn_depth: Option<usize>,
    c_visit: f64,
    c_scale: f64,
    auto_candidates: bool,
    determinization_pool: usize,
    progressive_widening: bool,
    pub endgame_solver: bool,
}

impl TryFrom<ConfigWire> for Config {
    type Error = &'static str;

    fn try_from(wire: ConfigWire) -> Result<Self, Self::Error> {
        let (wire, progressive_widening, endgame_solver) = match wire {
            ConfigWire::Advanced(advanced) => advanced,
            ConfigWire::Base(base) => (base, false, false),
        };
        let (
            simulations,
            depth,
            candidates,
            value_weight,
            gumbel_scale,
            minmax,
            turn_depth,
            c_visit,
            c_scale,
            auto_candidates,
            determinization_pool,
        ) = wire;
        if simulations == 0
            || [depth, candidates, turn_depth]
                .into_iter()
                .flatten()
                .any(|n| n == 0)
        {
            return Err("search budgets and caps must be positive");
        }
        if value_weight == 0.0
            || [value_weight, gumbel_scale, c_visit, c_scale]
                .into_iter()
                .any(|weight| !weight.is_finite() || weight < 0.0)
        {
            return Err("invalid search weight");
        }
        if progressive_widening && determinization_pool == 0 {
            return Err("progressive widening requires a positive determinization pool");
        }
        Ok(Self {
            simulations,
            depth,
            candidates,
            value_weight,
            gumbel_scale,
            minmax,
            turn_depth,
            c_visit,
            c_scale,
            auto_candidates,
            determinization_pool,
            progressive_widening,
            endgame_solver,
        })
    }
}

impl Config {
    pub fn with_simulations(self, simulations: usize) -> Self {
        Self {
            simulations,
            ..self
        }
    }

    fn candidate_cap(self) -> Option<usize> {
        self.candidates.or_else(|| {
            self.auto_candidates
                .then(|| 2 * (self.simulations.ilog2() as usize).saturating_sub(1).max(1))
        })
    }
}

#[derive(Clone)]
struct Edge {
    action: usize,
    prior: f64,
    logit: f64,
    visits: usize,
    total: f64,
    pending: usize,
    carried: (usize, f64),
}

impl Edge {
    fn new(action: usize, prior: f64, logit: f64) -> Self {
        Self {
            action,
            prior,
            logit,
            visits: 0,
            total: 0.0,
            pending: 0,
            carried: (0, 0.0),
        }
    }
    fn q(&self, fallback: f64) -> f64 {
        if self.count() > 0 {
            self.sum() / self.count() as f64
        } else {
            fallback
        }
    }
    fn count(&self) -> usize {
        self.visits + self.carried.0
    }

    fn sum(&self) -> f64 {
        self.total + self.carried.1
    }
}

struct Node {
    actor: usize,
    value: f64,
    edges: Range<usize>,
}

fn softmax(values: &mut [f64]) {
    let maximum = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = values
        .iter_mut()
        .map(|value| {
            *value = (*value - maximum).exp();
            *value
        })
        .sum();
    for value in values {
        *value /= sum;
    }
}

fn min_budget(width: usize) -> usize {
    if width <= 2 {
        width
    } else {
        width + min_budget(width.div_ceil(2))
    }
}

fn bounded_value(value: f64) -> Result<f64, &'static str> {
    if !value.is_finite() {
        return Err("search value must be finite");
    }
    Ok(value.clamp(-1.0, 1.0))
}

impl Node {
    fn completed<'a>(&self, edges: &'a [Edge]) -> impl Iterator<Item = f64> + 'a {
        let mut visits = 0;
        let mut weight = 0.0;
        let mut weighted = 0.0;
        let mut total = 0.0;
        for edge in edges {
            if edge.count() > 0 {
                visits += edge.count();
                weight += edge.prior;
                weighted += edge.prior * edge.q(self.value);
                total += edge.sum();
            }
        }
        let mixed = if visits == 0 {
            self.value
        } else {
            let mean = if weight > 0.0 {
                weighted / weight
            } else {
                total / visits as f64
            };
            (self.value + visits as f64 * mean) / (1.0 + visits as f64)
        };
        edges.iter().map(move |edge| edge.q(mixed))
    }

    fn scaled(&self, config: Config, edges: &[Edge], values: &mut [f64]) {
        let mut low = f64::INFINITY;
        let mut high = f64::NEG_INFINITY;
        let mut most = 0;
        for ((target, q), edge) in values.iter_mut().zip(self.completed(edges)).zip(edges) {
            *target = q;
            low = low.min(q);
            high = high.max(q);
            most = most.max(edge.count());
        }
        let multiplier = config.value_weight * config.c_scale * (config.c_visit + most as f64);
        if config.minmax {
            let center = (low + high) / 2.0;
            let spread = (high - low).max(0.05);
            values
                .iter_mut()
                .for_each(|q| *q = multiplier * (2.0 * (*q - center) / spread));
        } else {
            values.iter_mut().for_each(|q| *q *= multiplier);
        }
    }

    fn select(&self, config: Config, edges: &[Edge]) -> usize {
        let mut buffer = [0.0; ACTIONS];
        let values = &mut buffer[..edges.len()];
        self.scaled(config, edges, values);
        let mut count = 1;
        for (value, edge) in values.iter_mut().zip(edges) {
            *value += edge.logit;
            count += edge.count() + edge.pending;
        }
        softmax(values);
        let mut best = (0, f64::NEG_INFINITY);
        for (index, (&value, edge)) in values.iter().zip(edges).enumerate() {
            let score = value - (edge.count() + edge.pending) as f64 / count as f64;
            if score > best.1 {
                best = (index, score);
            }
        }
        best.0
    }

    fn expand(
        &mut self,
        arena: &mut Vec<Edge>,
        mask: Mask,
        logits: &[f32],
        value: f32,
    ) -> Result<(), &'static str> {
        let high = actions(mask)
            .map(|action| logits[action] as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut buffer = [0.0; ACTIONS];
        let weights = &mut buffer[..mask.count_ones() as usize];
        for (weight, action) in weights.iter_mut().zip(actions(mask)) {
            *weight = (logits[action] as f64 - high).max(-70.0);
        }
        softmax(weights);
        self.value = bounded_value(value as f64)?;
        let first = arena.len();
        arena.extend(actions(mask).zip(weights).map(|(action, weight)| {
            Edge::new(action, *weight, (logits[action] as f64 - high).max(-70.0))
        }));
        self.edges = first..arena.len();
        Ok(())
    }
}

// Prefix IDs preserve every publicly visible transition. The byte key stores
// exact fields in a self-delimiting layout, including the order of public lists.
#[derive(Clone, Eq, PartialEq)]
struct PublicBranch {
    previous: usize,
    action: usize,
    packed: SmallVec<[u8; 128]>,
    zobrist: u64,
}

type PrivateCards = [usize; RESERVE_LIMIT];

impl Hash for PublicBranch {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.zobrist);
    }
}

impl PublicBranch {
    fn new(
        previous: usize,
        action: usize,
        pos: &Position,
        decks: [usize; 3],
    ) -> (Self, PrivateCards) {
        let mut branch = Self {
            previous,
            action,
            packed: SmallVec::new(),
            zobrist: 0,
        };
        let mut hidden = [0; RESERVE_LIMIT];
        // Target, starting seat and player count are fixed per root, and
        // terminal positions never enter the table.
        branch.put(pos.active as u64);
        branch.put(pos.turn as u64);
        branch.put(pos.phase as u64);
        branch.put(pos.passes as u64);
        branch.signed(&pos.bank);
        for card in pos.market {
            branch.put(card_code(card) as u64);
        }
        for size in decks {
            branch.put(size as u64);
        }
        branch.put(pos.nobles.len() as u64);
        for &noble in &pos.nobles {
            branch.put(card_code(noble) as u64);
        }
        if let Some(payment) = &pos.payment {
            branch.put(payment.action as u64);
            branch.signed(&payment.tokens);
        }
        for (seat, player) in pos.players.iter().enumerate() {
            branch.signed(&player.tokens);
            branch.signed(&player.bonuses);
            branch.signed(&[player.score]);
            branch.ids(&player.purchased);
            branch.ids(&player.nobles);
            branch.put(player.reserves.len() as u64);
            for (slot, reserve) in player.reserves.iter().enumerate() {
                branch.put((reserve.level as u64) * 2 + u64::from(reserve.hidden));
                if reserve.hidden {
                    if seat == pos.active {
                        hidden[slot] = card_code(reserve.card);
                    }
                } else {
                    branch.put(card_code(reserve.card) as u64);
                }
            }
        }
        // Generate the Zobrist contribution for each (slot, word) on demand.
        // Length delimits the zero-padded last word.
        let (words, tail) = branch.packed.as_chunks::<8>();
        let mut hash = mix64(previous as u64)
            ^ mix64((action as u64) << 32)
            ^ mix64((branch.packed.len() as u64) << 48);
        for (slot, word) in words.iter().enumerate() {
            hash ^= mix64(u64::from_le_bytes(*word) ^ mix64(slot as u64 + 1));
        }
        if !tail.is_empty() {
            let mut word = [0; 8];
            word[..tail.len()].copy_from_slice(tail);
            hash ^= mix64(u64::from_le_bytes(word) ^ mix64(words.len() as u64 + 1));
        }
        branch.zobrist = hash;
        (branch, hidden)
    }

    fn put(&mut self, mut value: u64) {
        while value >= 128 {
            self.packed.push(value as u8 | 128);
            value >>= 7;
        }
        self.packed.push(value as u8);
    }

    fn signed(&mut self, values: &[i64]) {
        for &value in values {
            self.put(((value as u64) << 1) ^ ((value >> 63) as u64));
        }
    }

    fn ids(&mut self, ids: &[usize]) {
        self.put(ids.len() as u64);
        for &id in ids {
            self.put(id as u64);
        }
    }
}

fn card_code(card: Option<usize>) -> usize {
    card.map_or(0, |id| id + 1)
}

pub struct Leaf {
    node: usize,
    persist: bool,
    pub observation: Observation,
    pub mask: Mask,
}

struct Path {
    edges: SmallVec<[(usize, usize); 8]>,
    outcome: Outcome,
}

enum Outcome {
    Leaf(usize),
    Terminal(f64),
}

pub enum SearchRng {
    Compatible(Box<Random>),
    Lazy(Xoshiro),
}

impl From<Random> for SearchRng {
    fn from(rng: Random) -> Self {
        Self::Compatible(Box::new(rng))
    }
}

impl SearchRng {
    pub fn uniform(&mut self) -> f64 {
        match self {
            Self::Compatible(rng) => rng.uniform(),
            Self::Lazy(rng) => rng.uniform(),
        }
    }

    fn state(&self) -> Vec<u32> {
        match self {
            Self::Compatible(rng) => rng.state(),
            Self::Lazy(_) => Vec::new(),
        }
    }
}

type Trail = SmallVec<[usize; 8]>;
type ReuseKey = (Trail, PublicBranch, PrivateCards);
type Counts = Vec<(usize, usize, f64)>;

// A seat's session stores public prefixes and only its own edge statistics.
// Simulation worlds, deck order and opposing information sets die with Root.
pub struct ReuseTree {
    catalog: Arc<Catalog>,
    actor: usize,
    first: usize,
    target: i64,
    branches: FxHashMap<ReuseKey, Counts>,
}

#[derive(Default)]
struct Reuse {
    prior: FxHashMap<ReuseKey, Counts>,
    nodes: FxHashMap<ReuseKey, usize>,
    pending: FxHashMap<usize, Counts>,
    hit: bool,
}

impl Reuse {
    fn key(trail: Trail, position: &Position, decks: [usize; 3]) -> ReuseKey {
        let (branch, own) = PublicBranch::new(0, 0, position, decks);
        (trail, branch, own)
    }

    fn restore(edges: &mut [Edge], counts: &Counts) -> bool {
        let mut hit = false;
        for edge in edges {
            if let Ok(i) = counts.binary_search_by_key(&edge.action, |row| row.0) {
                edge.carried = (counts[i].1, counts[i].2);
                hit = true;
            }
        }
        hit
    }
}

pub struct Root {
    observation: Observation,
    rng: SearchRng,
    unseen: Unseen,
    config: Config,
    worlds: Vec<World>,
    nodes: Vec<Node>,
    edges: Vec<Edge>,
    public: FxHashMap<PublicBranch, usize>,
    information_sets: FxHashMap<(usize, PrivateCards), usize>,
    active: Vec<usize>,
    perturbed: Vec<f64>,
    remaining: usize,
    in_round: usize,
    paths: Vec<Path>,
    max_depth: usize,
    depth_total: usize,
    profile_ns: Option<[u64; 3]>,
    wave_samples: usize,
    stop_when_dominant: bool,
    refills: FxHashMap<(usize, usize), SmallVec<[usize; 4]>>,
    reuse: Option<Reuse>,
    solver_attempted: bool,
    tactic: Option<Tactic>,
}

pub type SearchResult = (usize, Vec<f64>, f64, Vec<usize>, usize, f64, Vec<u32>);

impl Root {
    pub fn new(
        observation: Observation,
        mask: Mask,
        policy: &[f64],
        value: f64,
        rng: impl Into<SearchRng>,
        config: Config,
    ) -> Result<Self, &'static str> {
        if mask == 0
            || mask >> ACTIONS != 0
            || policy.len() != ACTIONS
            || observation.position.players.len() != 2
            || observation.viewer != observation.position.active
        {
            return Err("search requires an active, nonterminal two-player observation");
        }
        let unseen = observation.unseen();
        let legal = observation
            .position
            .legal_mask(&observation.catalog, observation.deck_sizes);
        if mask & !legal != 0 {
            return Err("search mask contains an illegal action");
        }
        let solver_attempted = config.endgame_solver && endgame::candidate(&observation);
        let tactic = if solver_attempted {
            endgame::solve_root(&observation, mask)?
        } else {
            None
        };
        let mut rng = rng.into();
        let edges: Vec<_> = actions(mask)
            .map(|action| Edge::new(action, policy[action], policy[action].max(1e-30).ln()))
            .collect();
        let perturbed: Vec<_> = edges
            .iter()
            .map(|edge| {
                if config.gumbel_scale == 0.0 || tactic.is_some() {
                    edge.logit
                } else {
                    let uniform = rng.uniform();
                    edge.logit - config.gumbel_scale * (-uniform.max(1e-30).ln()).ln()
                }
            })
            .collect();
        let mut width = config
            .candidate_cap()
            .unwrap_or(edges.len())
            .min(edges.len())
            .min(config.simulations);
        while min_budget(width) > config.simulations {
            width -= 1;
        }
        let mut active: Vec<_> = (0..edges.len()).collect();
        active.sort_by(|&a, &b| perturbed[b].partial_cmp(&perturbed[a]).unwrap());
        active.truncate(width);
        let root = Node {
            actor: observation.viewer,
            edges: 0..edges.len(),
            value: bounded_value(value)?,
        };
        Ok(Self {
            observation,
            rng,
            unseen,
            config,
            worlds: Vec::new(),
            nodes: vec![root],
            edges,
            public: FxHashMap::default(),
            information_sets: FxHashMap::default(),
            active,
            perturbed,
            remaining: if tactic.is_some() {
                0
            } else {
                config.simulations
            },
            in_round: 0,
            paths: Vec::new(),
            max_depth: 0,
            depth_total: 0,
            profile_ns: None,
            wave_samples: 1,
            stop_when_dominant: false,
            refills: FxHashMap::default(),
            reuse: None,
            solver_attempted,
            tactic,
        })
    }

    pub fn enable_reuse(&mut self, prior: Option<&ReuseTree>, played: &[usize]) {
        let mut reuse = Reuse::default();
        let obs = &self.observation;
        if let Some(prior) = prior.filter(|prior| {
            !played.is_empty()
                && prior.actor == obs.viewer
                && prior.first == obs.position.first
                && prior.target == obs.position.target
                && Arc::ptr_eq(&prior.catalog, &obs.catalog)
        }) {
            let mut key = Reuse::key(Trail::from_slice(played), &obs.position, obs.deck_sizes);
            if let Some(counts) = prior.branches.get(&key) {
                reuse.hit = Reuse::restore(&mut self.edges, counts);
                if reuse.hit {
                    for ((trail, board, own), counts) in &prior.branches {
                        if trail.starts_with(played) && trail.len() > played.len() {
                            key = (
                                Trail::from_slice(&trail[played.len()..]),
                                board.clone(),
                                *own,
                            );
                            reuse.prior.insert(key, counts.clone());
                        }
                    }
                }
            }
        }
        self.reuse = Some(reuse);
    }

    pub fn tuning(&self) -> (bool, Option<&'static str>, bool) {
        (
            self.solver_attempted,
            self.tactic.map(|(_, reason)| reason),
            self.reuse.as_ref().is_some_and(|reuse| reuse.hit),
        )
    }

    pub fn take_reuse(&mut self) -> Option<ReuseTree> {
        let reuse = self.reuse.take()?;
        let winner = self.edges[self.active[0]].action;
        let branches = reuse
            .nodes
            .into_iter()
            .filter_map(|(key, node)| {
                if key.0.first() != Some(&winner) {
                    return None;
                }
                let counts: Counts = self.edges[self.nodes[node].edges.clone()]
                    .iter()
                    .filter(|edge| edge.count() > 0)
                    .map(|edge| {
                        let count = edge.count().min(8);
                        (edge.action, count, edge.q(0.0) * count as f64)
                    })
                    .collect();
                (!counts.is_empty()).then_some((key, counts))
            })
            .collect();
        Some(ReuseTree {
            catalog: self.observation.catalog.clone(),
            actor: self.observation.viewer,
            first: self.observation.position.first,
            target: self.observation.position.target,
            branches,
        })
    }

    pub fn set_schedule(
        &mut self,
        wave_samples: usize,
        stop_when_dominant: bool,
    ) -> Result<(), &'static str> {
        if wave_samples == 0 || (stop_when_dominant && self.config.gumbel_scale != 0.0) {
            return Err("dominance requires unperturbed search and a positive wave size");
        }
        self.wave_samples = wave_samples;
        self.stop_when_dominant = stop_when_dominant;
        Ok(())
    }

    pub fn into_rng(self) -> SearchRng {
        self.rng
    }

    // A future round can add at most all remaining backed-up values to
    // either edge. Compare score differences so min-max normalization's
    // shared center cancels. Keep a rounding margin at the decision boundary.
    fn dominant(&self) -> Option<usize> {
        if self.active.len() == 1 {
            return self.active.first().copied();
        }
        let future = self.remaining as f64;
        let edges = &self.edges[self.nodes[0].edges.clone()];
        let most = edges.iter().map(Edge::count).max().unwrap_or(0) as f64;
        let scale = self.config.value_weight * self.config.c_scale;
        let low_scale = scale * (self.config.c_visit + most);
        let high_scale = scale
            * (self.config.c_visit + most + future)
            * if self.config.minmax { 40.0 } else { 1.0 };
        let low = |edge: &Edge| (edge.sum() - future) / (edge.count() as f64 + future);
        let high = |edge: &Edge| (edge.sum() + future) / (edge.count() as f64 + future);
        self.active.iter().copied().find(|&candidate| {
            self.active
                .iter()
                .copied()
                .filter(|&other| other != candidate)
                .all(|other| {
                    let prior = self.perturbed[candidate] - self.perturbed[other];
                    let gap = low(&edges[candidate]) - high(&edges[other]);
                    let multiplier = if gap >= 0.0 { low_scale } else { high_scale };
                    prior + multiplier * gap > 1e-12 * (1.0 + prior.abs() + high_scale)
                })
        })
    }

    pub fn enable_profiling(&mut self) {
        self.profile_ns = Some([0; 3]);
    }

    pub fn timings(&self) -> [u64; 3] {
        self.profile_ns.unwrap_or_default()
    }

    fn finish_round(&mut self) {
        if self.active.len() <= 1 {
            return;
        }
        let mut q = [0.0; ACTIONS];
        let root = &self.nodes[0];
        root.scaled(
            self.config,
            &self.edges[root.edges.clone()],
            &mut q[..root.edges.len()],
        );
        let score = |index| self.perturbed[index] + q[index];
        self.active
            .sort_by(|&a, &b| f64::partial_cmp(&score(b), &score(a)).unwrap());
        self.active.truncate(self.active.len().div_ceil(2));
    }

    // Pending edges account for virtual visits inside each wave. A wave
    // ends at a halving boundary even when its per-action quota is larger.
    pub fn prepare(&mut self) -> Result<Vec<Leaf>, &'static str> {
        let mut leaves = Vec::new();
        if self.remaining == 0 {
            return Ok(leaves);
        }
        if self.stop_when_dominant {
            if let Some(winner) = self.dominant() {
                self.active.clear();
                self.active.push(winner);
                self.remaining = 0;
                return Ok(leaves);
            }
        }
        if self.in_round == 0 {
            let count = self.active.len();
            let next = count.div_ceil(2);
            let rounds = usize::BITS as usize - (count - 1).leading_zeros() as usize;
            let reserve = if count > 2 { min_budget(next) } else { 0 };
            self.in_round = if count == 1 {
                self.remaining
            } else {
                ((self.remaining - reserve) / count).min((self.remaining / (count * rounds)).max(1))
            };
        }
        let samples = self.wave_samples.min(self.in_round);
        for _ in 0..samples {
            for index in 0..self.active.len() {
                self.simulate(self.active[index], &mut leaves)?;
            }
        }
        self.in_round -= samples;
        self.remaining -= self.active.len() * samples;
        Ok(leaves)
    }

    fn sample(&mut self) -> Result<World, &'static str> {
        match &mut self.rng {
            SearchRng::Lazy(rng) => World::sample_lazy(&self.observation, &self.unseen, rng.next()),
            SearchRng::Compatible(rng) => {
                World::sample_compatible(&self.observation, &self.unseen, rng)
            }
        }
    }

    fn simulate(&mut self, index: usize, leaves: &mut Vec<Leaf>) -> Result<(), &'static str> {
        let profiling = self.profile_ns.is_some();
        let sampling = profiling.then(Instant::now);
        let mut world = if self.config.determinization_pool == 0 {
            self.sample()?
        } else {
            // Equal-visit root comparisons use the same sequence of worlds.
            let edge = &self.edges[index];
            let slot = (edge.visits + edge.pending) % self.config.determinization_pool;
            if slot == self.worlds.len() {
                let sample = self.sample()?;
                self.worlds.push(sample);
            }
            self.worlds[slot].clone()
        };
        let mut timings = [0; 3];
        if let Some(start) = sampling {
            timings[0] += start.elapsed().as_nanos() as u64;
        }
        let mut edges = SmallVec::new();
        let mut node = 0;
        let mut index = index;
        let mut history = 0;
        let mut trail = self.reuse.as_ref().map(|_| Trail::new());
        let outcome = loop {
            let edge_index = self.nodes[node].edges.start + index;
            let edge = &mut self.edges[edge_index];
            let action = edge.action;
            edges.push((node, index));
            edge.pending += 1;
            let stepping = profiling.then(Instant::now);
            let market = self
                .config
                .progressive_widening
                .then_some(world.position.market);
            let decks_before = trail.as_ref().map(|_| world.deck_sizes());
            let pos = &world.position;
            if trail.is_some()
                && pos.active != self.observation.viewer
                && pos.phase == Phase::Main
                && (BUY_RESERVED..RESERVE_MARKET).contains(&action)
                && pos.players[pos.active].reserves[action - BUY_RESERVED].hidden
            {
                trail = None;
            }
            world.step_legal(action);
            let decks = world.deck_sizes();
            if decks_before.is_some_and(|before| before != decks) {
                trail = None;
            }
            if let Some(trail) = &mut trail {
                trail.push(action);
            }
            if let Some(start) = stepping {
                timings[1] += start.elapsed().as_nanos() as u64;
            }
            if let Some(winners) = &world.position.winners {
                let value = if winners.is_empty() {
                    0.0
                } else if winners.contains(&self.observation.viewer) {
                    1.0
                } else {
                    -1.0
                };
                break Outcome::Terminal(value);
            }

            // Build a public history independently of both actors' private cards.
            // At a fixed public history, the active player's hidden reserves are
            // the only fields that can distinguish two of that player's observations.
            let indexing = profiling.then(Instant::now);
            let actor = world.position.active;
            let refill = market.and_then(|before| {
                before
                    .iter()
                    .zip(world.position.market)
                    .find_map(|(&old, card)| (old != card).then_some(card).flatten())
            });
            let persist = refill.is_none_or(|card| {
                let outcomes = self.refills.entry((node, index)).or_default();
                if outcomes.contains(&card) {
                    return true;
                }
                let admit = outcomes.len() < (edge.visits + edge.pending).isqrt();
                if admit {
                    outcomes.push(card);
                }
                admit
            });
            let mut infoset = None;
            if persist {
                let (branch, hidden) = PublicBranch::new(history, action, &world.position, decks);
                let next = self.public.len() + 1;
                history = *self.public.entry(branch).or_insert(next);
                infoset = Some((history, hidden));
            }
            if let Some(&existing) = infoset
                .as_ref()
                .and_then(|key| self.information_sets.get(key))
            {
                node = existing;
            } else {
                node = self.nodes.len();
                if let Some(key) = infoset {
                    self.information_sets.insert(key, node);
                    if let Some((reuse, trail)) = self
                        .reuse
                        .as_mut()
                        .zip(trail.as_ref())
                        .filter(|_| actor == self.observation.viewer)
                    {
                        let key = Reuse::key(trail.clone(), &world.position, decks);
                        if let Some(counts) = reuse.prior.remove(&key) {
                            reuse.pending.insert(node, counts);
                        }
                        reuse.nodes.insert(key, node);
                    }
                }
                self.nodes.push(Node {
                    actor,
                    value: 0.0,
                    edges: 0..0,
                });
                leaves.push(Leaf {
                    node,
                    persist,
                    observation: world.observation(actor),
                    mask: world.legal_mask(),
                });
            }
            if let Some(start) = indexing {
                timings[2] += start.elapsed().as_nanos() as u64;
            }
            let depth = edges.len();
            let turns = world.position.turn - self.observation.position.turn;
            let child = &self.nodes[node];
            if child.edges.is_empty()
                || self.config.depth == Some(depth)
                || self.config.turn_depth == Some(turns)
            {
                break Outcome::Leaf(node);
            }
            index = child.select(self.config, &self.edges[child.edges.clone()]);
        };
        self.max_depth = self.max_depth.max(edges.len());
        self.depth_total += edges.len();
        self.paths.push(Path { edges, outcome });
        if let Some(total) = &mut self.profile_ns {
            for (total, time) in total.iter_mut().zip(timings) {
                *total += time;
            }
        }
        Ok(())
    }

    pub fn update(
        &mut self,
        leaves: &[Leaf],
        logits: &[f32],
        values: &[f32],
    ) -> Result<(), &'static str> {
        for ((leaf, logits), &value) in leaves
            .iter()
            .zip(logits.as_chunks::<ACTIONS>().0)
            .zip(values)
        {
            let node = &mut self.nodes[leaf.node];
            if leaf.persist {
                node.expand(&mut self.edges, leaf.mask, logits, value)?;
                if let Some(counts) = self
                    .reuse
                    .as_mut()
                    .and_then(|reuse| reuse.pending.remove(&leaf.node))
                {
                    Reuse::restore(&mut self.edges[node.edges.clone()], &counts);
                }
            } else {
                node.value = bounded_value(value as f64)?;
            }
        }
        let root_actor = self.observation.viewer;
        for path in self.paths.drain(..) {
            let (actor, value) = match path.outcome {
                Outcome::Leaf(node) => (self.nodes[node].actor, self.nodes[node].value),
                Outcome::Terminal(value) => (root_actor, value),
            };
            for (node, index) in path.edges {
                let parent = &self.nodes[node];
                let edge = &mut self.edges[parent.edges.start + index];
                edge.visits += 1;
                edge.pending -= 1;
                edge.total += if actor == parent.actor { value } else { -value };
            }
        }
        if self.in_round == 0 {
            self.finish_round();
        }
        Ok(())
    }

    pub fn done(&self) -> bool {
        self.remaining == 0 && self.paths.is_empty()
    }

    pub fn result(&self) -> Result<SearchResult, &'static str> {
        self.result_with_state(true)
    }

    pub fn result_with_state(&self, include_rng: bool) -> Result<SearchResult, &'static str> {
        if !self.done() {
            return Err("search is still running");
        }
        if let Some((action, reason)) = self.tactic {
            let mut policy = vec![0.0; ACTIONS];
            policy[action] = 1.0;
            let value = if reason.starts_with("forced") {
                1.0
            } else {
                self.nodes[0].value
            };
            return Ok((
                action,
                policy,
                value,
                vec![0; ACTIONS],
                0,
                0.0,
                if include_rng {
                    self.rng.state()
                } else {
                    Vec::new()
                },
            ));
        }
        let root = &self.nodes[0];
        let edges = &self.edges[root.edges.clone()];
        let winner = &edges[self.active[0]];
        let mut buffer = [0.0; ACTIONS];
        let logits = &mut buffer[..root.edges.len()];
        root.scaled(self.config, edges, logits);
        for (logit, edge) in logits.iter_mut().zip(edges) {
            *logit += edge.logit;
        }
        softmax(logits);
        let mut policy = vec![0.0; ACTIONS];
        let mut visits = vec![0; ACTIONS];
        for (edge, &probability) in edges.iter().zip(logits.iter()) {
            policy[edge.action] = probability;
            visits[edge.action] = edge.visits;
        }
        let simulations = visits.iter().sum::<usize>();
        Ok((
            winner.action,
            policy,
            winner.q(root.value),
            visits,
            self.max_depth,
            self.depth_total as f64 / simulations.max(1) as f64,
            if include_rng {
                self.rng.state()
            } else {
                Vec::new()
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{bit, Card, Catalog, Reserve, BUY_MARKET, BUY_RESERVED, GOLD, TAKE_DOUBLE};
    use std::sync::Arc;

    fn random() -> Random {
        let mut state = (0_u32..624)
            .map(|x| x.wrapping_mul(0x9e37_79b9))
            .collect::<Vec<_>>();
        state.push(624);
        Random::from_state(state).unwrap()
    }

    fn settings(sims: usize, scale: f64) -> Config {
        Config::try_from(ConfigWire::Base((
            sims, None, None, 1.0, 0.0, false, None, 50.0, scale, false, 0,
        )))
        .unwrap()
    }

    fn finish_wave(root: &mut Root, leaves: &[Leaf], value: f32) {
        let logits: Vec<_> = leaves
            .iter()
            .flat_map(|leaf| {
                let mut logits = [f32::NEG_INFINITY; ACTIONS];
                logits[actions(leaf.mask).next().unwrap()] = 0.0;
                logits
            })
            .collect();
        root.update(leaves, &logits, &vec![value; leaves.len()])
            .unwrap();
    }

    fn run(mut root: Root, value: f32) -> SearchResult {
        while !root.done() {
            let leaves = root.prepare().unwrap();
            finish_wave(&mut root, &leaves, value);
        }
        root.result().unwrap()
    }

    fn winning_purchase() -> (World, usize) {
        let cards = (0..12)
            .map(|id| Card {
                id: id as u64,
                level: id / 4 + 1,
                color: id % 5,
                points: 1,
                cost: if id == 0 { [0; 5] } else { [4; 5] },
            })
            .collect();
        let catalog = Arc::new(Catalog::new(cards, vec![]).unwrap());
        let mut world = World::new(catalog, 2, 1, 1, &mut random()).unwrap();
        world.step(TAKE_DOUBLE + 4).unwrap();
        let winning = BUY_MARKET
            + world
                .position
                .market
                .iter()
                .position(|&c| c == Some(0))
                .unwrap();
        (world, winning)
    }

    fn discard_position() -> (World, usize) {
        let card = Card {
            id: 1,
            level: 1,
            color: 0,
            points: 1,
            cost: [0; 5],
        };
        let catalog = Arc::new(Catalog::new(vec![card], vec![]).unwrap());
        let mut world = World::new(catalog, 2, 15, 0, &mut random()).unwrap();
        world.position.players[0].tokens[..GOLD].fill(2);
        world.position.bank[..GOLD].fill(2);
        let action = actions(world.legal_mask()).next().unwrap();
        (world, action)
    }

    #[test]
    fn full_root_coverage_finds_the_low_prior_terminal_win() {
        let (world, winning) = winning_purchase();
        let mask = world.legal_mask();
        let mut policy = [0.0; ACTIONS];
        for action in actions(mask) {
            policy[action] = 1.0 / (mask.count_ones() - 1) as f64;
        }
        policy[winning] = 1e-10;
        for simulations in [16, 32, 128, 256, 512, 1024] {
            let mut config = settings(simulations, 1.0);
            config.depth = Some(1);
            let root =
                Root::new(world.observation(0), mask, &policy, 0.0, random(), config).unwrap();
            // The sole winning purchase ends the game (+1). Other moves hand
            // the reply to the opponent, whose scripted leaf value is +1.
            let (action, _, value, visits, _, _, _) = run(root, 1.0);
            assert_eq!(visits.iter().sum::<usize>(), simulations);
            if simulations >= 128 {
                assert!(actions(mask).all(|action| visits[action] > 0));
                assert_eq!((action, value), (winning, 1.0));
            } else {
                assert_eq!(visits[winning], 0);
            }
        }
    }

    #[test]
    fn budget_cap_limits_root_width_unless_an_explicit_cap_is_set() {
        let (world, _) = winning_purchase();
        let mask = world.legal_mask();
        let policy = [1.0 / mask.count_ones() as f64; ACTIONS];
        for (simulations, cap) in [(16, 6), (128, 12)] {
            let mut config = settings(simulations, 0.2);
            config.auto_candidates = true;
            assert_eq!(config.candidate_cap(), Some(cap));
            for explicit in [None, Some(3)] {
                config.candidates = explicit;
                let root =
                    Root::new(world.observation(0), mask, &policy, 0.0, random(), config).unwrap();
                assert_eq!(root.active.len(), explicit.unwrap_or(cap));
            }
        }
    }

    #[test]
    fn odd_budget_compares_equal_visits_then_spends_the_remainder_on_the_winner() {
        let (world, light) = winning_purchase();
        let heavy = TAKE_DOUBLE;
        let mut policy = [0.0; ACTIONS];
        policy[heavy] = 0.55;
        policy[light] = 0.45;
        let mut config = settings(17, 1.0);
        config.depth = Some(1);
        let mut root = Root::new(
            world.observation(0),
            bit(heavy) | bit(light),
            &policy,
            0.0,
            random(),
            config,
        )
        .unwrap();
        for _ in 0..8 {
            let leaves = root.prepare().unwrap();
            finish_wave(&mut root, &leaves, 1.0);
        }
        assert_eq!(root.remaining, 1);
        assert!(root.edges[root.nodes[0].edges.clone()]
            .iter()
            .all(|edge| edge.visits == 8));
        let (action, distribution, _, visits, _, _, _) = run(root, 1.0);
        assert_eq!((action, visits[heavy], visits[light]), (light, 8, 9));
        assert!(distribution[light] > distribution[heavy]);
    }

    #[test]
    fn value_backup_keeps_its_sign_through_same_player_discards() {
        let (world, action) = discard_position();
        let mut policy = [0.0; ACTIONS];
        policy[action] = 1.0;
        let mut root = Root::new(
            world.observation(0),
            bit(action),
            &policy,
            0.0,
            random(),
            settings(5, 0.0),
        )
        .unwrap();
        for _ in 0..4 {
            let leaves = root.prepare().unwrap();
            finish_wave(&mut root, &leaves, 0.5);
        }
        let leaves = root.prepare().unwrap();
        assert_eq!(leaves.len(), 1);
        assert_eq!(leaves[0].observation.viewer, 0);
        let path = root.paths[0].edges.clone();
        let actors: Vec<_> = path
            .iter()
            .map(|&(node, _)| root.nodes[node].actor)
            .collect();
        assert_eq!(actors, [0, 0, 0, 0, 1]);
        let before: Vec<_> = path
            .iter()
            .map(|&(node, index)| {
                let edge = &root.edges[root.nodes[node].edges.start + index];
                assert_eq!(edge.pending, 1);
                (edge.visits, edge.total)
            })
            .collect();
        finish_wave(&mut root, &leaves, 0.5);
        for (((node, index), actor), (visits, total)) in path.into_iter().zip(actors).zip(before) {
            let edge = &root.edges[root.nodes[node].edges.start + index];
            assert_eq!(edge.visits, visits + 1);
            assert_eq!(edge.pending, 0);
            assert_eq!(edge.total - total, if actor == 0 { 0.5 } else { -0.5 });
        }
    }

    #[test]
    fn full_turn_depth_counts_discards_as_part_of_one_turn() {
        let (world, action) = discard_position();
        let mut policy = [0.0; ACTIONS];
        policy[action] = 1.0;
        let unlimited = settings(128, 0.0);
        let depth = |config| {
            let root = Root::new(
                world.observation(0),
                bit(action),
                &policy,
                0.0,
                random(),
                config,
            )
            .unwrap();
            run(root, 0.5).4
        };
        assert_eq!(
            depth(Config {
                turn_depth: Some(1),
                ..unlimited
            }),
            4
        );
        assert_eq!(
            depth(Config {
                depth: Some(3),
                ..unlimited
            }),
            3
        );
        assert!(depth(unlimited) > 4);
    }

    #[test]
    fn completed_q_mixes_the_visited_prior_with_the_parent_value() {
        let mut first = Edge::new(0, 0.6, 0.0);
        first.visits = 1;
        first.total = 1.0;
        let mut second = Edge::new(1, 0.2, 0.0);
        second.visits = 3;
        second.total = -3.0;
        let edges = [first, second, Edge::new(2, 0.2, 0.0)];
        let node = Node {
            actor: 0,
            value: -0.5,
            edges: 0..edges.len(),
        };
        let completed: Vec<_> = node.completed(&edges).collect();
        assert_eq!(&completed[..2], &[1.0, -1.0]);
        assert!((completed[2] - 0.3).abs() < 1e-12);
        let mut scaled = [0.0; 3];
        node.scaled(settings(16, 0.5), &edges, &mut scaled);
        assert!((scaled[2] - 7.95).abs() < 1e-12);
    }

    #[test]
    fn compact_public_keys_compare_full_history_and_payload_on_collision() {
        let (mut world, action) = winning_purchase();
        let original = PublicBranch::new(0, action, &world.position, world.deck_sizes()).0;
        let mut other_prefix = PublicBranch::new(1, action, &world.position, world.deck_sizes()).0;
        other_prefix.zobrist = original.zobrist;
        world.position.bank[GOLD] -= 1;
        let mut other_bank = PublicBranch::new(0, action, &world.position, world.deck_sizes()).0;
        other_bank.zobrist = original.zobrist;
        let table: FxHashMap<_, _> = [(original, 0), (other_prefix, 1), (other_bank, 2)]
            .into_iter()
            .collect();
        assert_eq!(table.len(), 3);
    }

    #[test]
    fn widening_backs_up_fresh_refills_without_retaining_drawn_cards_between_roots() {
        let catalog = Arc::new(
            Catalog::new(
                (0..20)
                    .map(|id| Card {
                        id,
                        level: 1,
                        color: 0,
                        points: 0,
                        cost: [0; 5],
                    })
                    .collect(),
                vec![],
            )
            .unwrap(),
        );
        let world = World::new(catalog, 2, 15, 0, &mut random()).unwrap();
        let mut config = settings(32, 1.0);
        config.progressive_widening = true;
        config.determinization_pool = 16;
        config.depth = Some(3);
        let mut policy = [0.0; ACTIONS];
        policy[BUY_MARKET] = 1.0;
        let mut root = Root::new(
            world.observation(0),
            bit(BUY_MARKET),
            &policy,
            0.0,
            random(),
            config,
        )
        .unwrap();
        root.enable_reuse(None, &[]);
        let mut transient = 0;
        while !root.done() {
            let leaves = root.prepare().unwrap();
            transient += leaves.iter().filter(|leaf| !leaf.persist).count();
            finish_wave(&mut root, &leaves, 0.5);
        }
        assert!(
            transient > 0,
            "overflow refills still receive leaf evaluation"
        );
        assert!(root.refills[&(0, 0)].len() <= 32_usize.isqrt());
        let (action, distribution, _, visits, _, _, _) = root.result().unwrap();
        assert_eq!(action, BUY_MARKET);
        assert_eq!(visits[action], 32);
        assert_eq!(distribution[action], 1.0);
        assert!(root.take_reuse().unwrap().branches.is_empty());
    }

    #[test]
    fn shared_public_history_rejoins_hidden_assignments_and_keeps_private_legality() {
        let catalog = Arc::new(
            Catalog::new(
                vec![
                    Card {
                        id: 1,
                        level: 1,
                        points: 1,
                        color: 0,
                        cost: [0; 5],
                    },
                    Card {
                        id: 2,
                        level: 1,
                        points: 1,
                        color: 0,
                        cost: [4; 5],
                    },
                ],
                vec![],
            )
            .unwrap(),
        );
        let mut world = World::new(catalog, 2, 15, 0, &mut random()).unwrap();
        world.position.market.fill(None);
        world.position.players[1].reserves.push(Reserve {
            level: 1,
            card: Some(0),
            hidden: true,
        });
        world.decks[0].clear();
        world.decks[0].push(1);
        let root_action = TAKE_DOUBLE;
        let reply = TAKE_DOUBLE + 1;
        let continuation = TAKE_DOUBLE + 2;
        let mut policy = [0.0; ACTIONS];
        policy[root_action] = 1.0;
        let mut root = Root::new(
            world.observation(0),
            bit(root_action),
            &policy,
            0.0,
            random(),
            settings(32, 0.0),
        )
        .unwrap();
        root.enable_reuse(None, &[]);
        while !root.done() {
            let leaves = root.prepare().unwrap();
            let rows: Vec<_> = leaves
                .iter()
                .flat_map(|leaf| {
                    let mut logits = [f32::NEG_INFINITY; ACTIONS];
                    let action = if leaf.observation.viewer == 0 {
                        continuation
                    } else {
                        reply
                    };
                    logits[if leaf.mask & bit(action) != 0 {
                        action
                    } else {
                        actions(leaf.mask).next().unwrap()
                    }] = 0.0;
                    logits
                })
                .collect();
            root.update(&leaves, &rows, &vec![0.5; leaves.len()])
                .unwrap();
        }

        let first = root
            .public
            .iter()
            .filter(|(branch, _)| branch.previous == 0 && branch.action == root_action)
            .map(|(_, &history)| history)
            .collect::<Vec<_>>();
        assert_eq!(first.len(), 1);
        let nodes = |history| {
            root.information_sets
                .iter()
                .filter(move |((public, _), _)| *public == history)
                .map(|(_, &index)| &root.nodes[index])
                .collect::<Vec<_>>()
        };
        let opponent = nodes(first[0]);
        assert_eq!(opponent.len(), 2);
        assert_eq!(
            opponent
                .iter()
                .filter(|node| root.edges[node.edges.clone()]
                    .iter()
                    .any(|edge| edge.action == BUY_RESERVED))
                .count(),
            1
        );
        let next = root
            .public
            .iter()
            .filter(|(branch, _)| branch.previous == first[0] && branch.action == reply)
            .map(|(_, &history)| history)
            .collect::<Vec<_>>();
        assert_eq!(next.len(), 1);
        let shared = nodes(next[0]);
        assert_eq!(shared.len(), 1);
        let edge = root.edges[shared[0].edges.clone()]
            .iter()
            .find(|edge| edge.action == continuation)
            .unwrap();
        assert!(edge.visits > 1);
        assert_eq!(edge.pending, 0);
        assert_eq!(root.result().unwrap().3[root_action], 32);

        let prior = root.take_reuse().unwrap();
        assert!(prior
            .branches
            .keys()
            .all(|(_, _, own)| *own == [0; RESERVE_LIMIT]));
        assert!(prior.branches.keys().all(|(trail, _, _)| trail.len() >= 2));
        assert!(prior
            .branches
            .keys()
            .all(|(trail, _, _)| !trail.contains(&BUY_RESERVED)));
        world.step(root_action).unwrap();
        let mut different_move = world.clone();
        different_move.step(TAKE_DOUBLE + 3).unwrap();
        world.step(reply).unwrap();
        let mut changed = world.clone();
        let reserve = &mut changed.position.players[1].reserves[0];
        std::mem::swap(reserve.card.as_mut().unwrap(), &mut changed.decks[0][0]);
        let follow = |world: &World, played: &[usize]| {
            let mut root = Root::new(
                world.observation(0),
                world.legal_mask(),
                &[1.0 / ACTIONS as f64; ACTIONS],
                0.0,
                random(),
                settings(32, 0.2),
            )
            .unwrap();
            root.enable_reuse(Some(&prior), played);
            let hit = root.tuning().2;
            let result = run(root, 0.5);
            assert_eq!(result.3.iter().sum::<usize>(), 32);
            assert_ne!(world.legal_mask() & bit(result.0), 0);
            assert!(result
                .3
                .iter()
                .enumerate()
                .all(|(i, &count)| count == 0 || world.legal_mask() & bit(i) != 0));
            (hit, result)
        };
        let played = [root_action, reply];
        let original = follow(&world, &played);
        assert!(original.0, "exact public continuation must reuse visits");
        assert_eq!(original, follow(&changed, &played));
        assert!(
            !follow(&different_move, &played).0,
            "a mismatched board invalidates the subtree"
        );
        assert!(
            !follow(&world, &[root_action, TAKE_DOUBLE + 3]).0,
            "a different action trace invalidates the subtree"
        );
    }
}
