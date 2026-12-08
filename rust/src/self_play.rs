//! A slot owns its world, RNG streams, search, and completed-game replay.
use crate::random::Random;
use crate::search::{Config, ConfigWire, Leaf, Root, SearchRng};
use crate::{
    encode_into, encoding, endgame, engine::*, invalid, pool, token_rows, validate_buffers,
    NativeCatalog,
};
use numpy::{
    PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray2, PyReadwriteArray3,
};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::sync::Arc;

type Seed = (u64, u64, u64);
type SettingsWire = (
    usize,
    usize,
    ConfigWire,
    f64,
    usize,
    usize,
    bool,
    bool,
    bool,
);
type CompletedWire = (usize, usize, usize, f64, usize, usize, Option<Py<PyBytes>>);

#[derive(Clone, Copy)]
struct Settings {
    fast: Config,
    deep: Config,
    deep_fraction: f64,
    wave_samples: usize,
    limit: usize,
    endgame: bool,
    physics: bool,
    color: bool,
    record_ownership: bool,
    record_search_values: bool,
    record_fast_policy: bool,
}

const OWNERSHIP_FIELD: u8 = 1;
const SEARCH_VALUE_FIELD: u8 = 2;
const IGNORE_OWNERSHIP: i8 = -100;

fn root_priors(mask: Mask, logits: &[f32]) -> Result<[f64; ACTIONS], &'static str> {
    let top = actions(mask)
        .map(|action| logits[action])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut policy = [0.0; ACTIONS];
    let mut sum = 0.0;
    for action in actions(mask) {
        policy[action] = (f64::from(logits[action]) - f64::from(top)).exp();
        sum += policy[action];
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err("self-play root logits have no finite mass");
    }
    policy.iter_mut().for_each(|prior| *prior /= sum);
    Ok(policy)
}

#[pyfunction]
pub(crate) fn self_play_root_priors(
    logits: PyReadonlyArray2<'_, f32>,
    masks: Vec<Mask>,
) -> PyResult<Vec<Vec<f64>>> {
    if logits.as_array().dim() != (masks.len(), ACTIONS) {
        return Err(invalid("root logits shape does not match masks"));
    }
    let logits = logits
        .as_slice()
        .map_err(|_| invalid("root logits must be contiguous"))?;
    masks
        .into_iter()
        .zip(logits.as_chunks::<ACTIONS>().0)
        .map(|(mask, row)| {
            if mask >> ACTIONS != 0 {
                return Err(invalid("invalid root action mask"));
            }
            root_priors(mask, row)
                .map(|policy| policy.to_vec())
                .map_err(invalid)
        })
        .collect()
}

impl Settings {
    fn cells(self) -> usize {
        token_rows(self.color) * encoding::WIDTH
    }
}

struct Frame {
    mask: Mask,
    seat: usize,
    completed: [u16; 2],
    reached: u8,
    action: usize,
    deep: bool,
    policy: Vec<f64>,
    search_value: f32,
}

struct Completed {
    id: usize,
    positions: usize,
    sims: usize,
    depth_sum: f64,
    max_depth: usize,
    deep: usize,
    replay: Option<Vec<u8>>,
}

struct Game {
    id: usize,
    world: World,
    rng: [Option<SearchRng>; 2],
    completed: [u16; 2],
    hit: [u16; 2],
    frames: Vec<Frame>,
    visible_entities: Vec<[Option<usize>; encoding::PLAYERS]>,
    tokens: Vec<f32>,
    deep: bool,
    search: Option<Root>,
    root: Option<(Observation, Mask)>,
    leaves: Vec<Leaf>,
    leaf_logits: Vec<f32>,
    leaf_values: Vec<f32>,
    issued: usize,
    sims: usize,
    depth_sum: f64,
    max_depth: usize,
}

impl Game {
    fn new(id: usize, catalog: Arc<Catalog>, seed: Seed) -> Result<Self, &'static str> {
        let world = World::new(catalog, 2, 15, 0, &mut Random::from_seed(seed.0))?;
        Ok(Self {
            id,
            world,
            rng: [
                Some(Random::from_seed(seed.1).into()),
                Some(Random::from_seed(seed.2).into()),
            ],
            completed: [0; 2],
            hit: [u16::MAX; 2],
            frames: Vec::new(),
            visible_entities: Vec::new(),
            tokens: Vec::new(),
            deep: false,
            search: None,
            root: None,
            leaves: Vec::new(),
            leaf_logits: Vec::new(),
            leaf_values: Vec::new(),
            issued: 0,
            sims: 0,
            depth_sum: 0.0,
            max_depth: 0,
        })
    }

    fn record(&mut self, obs: &Observation, mask: Mask, tokens: &[f32], settings: Settings) {
        self.tokens.extend_from_slice(tokens);
        if settings.record_ownership {
            self.visible_entities
                .push(encoding::visible_ownership_ids(obs));
        }
        let pos = &obs.position;
        let reached = u8::from(pos.players[0].score >= pos.target)
            | (u8::from(pos.players[1].score >= pos.target) << 1);
        self.frames.push(Frame {
            mask,
            seat: pos.active,
            completed: self.completed,
            reached,
            action: 0,
            deep: self.deep,
            policy: Vec::new(),
            search_value: f32::NAN,
        });
    }

    fn step(
        &mut self,
        action: usize,
        policy: Vec<f64>,
        search_value: f32,
        settings: Settings,
    ) -> Result<(), &'static str> {
        let frame = self.frames.last_mut().ok_or("missing replay frame")?;
        frame.action = action;
        if frame.deep || settings.record_fast_policy {
            frame.policy = policy;
        }
        if settings.record_search_values {
            frame.search_value = search_value;
        }
        let actor = self.world.position.active;
        let turn = self.world.position.turn;
        self.world.step(action)?;
        if !self.world.inventory_is_valid() {
            return Err("self-play inventory is invalid");
        }
        let pos = &self.world.position;
        if self.hit[actor] == u16::MAX && pos.players[actor].score >= pos.target {
            self.hit[actor] = self.completed[actor] + 1;
        }
        if pos.turn != turn {
            self.completed[actor] += 1;
        }
        Ok(())
    }

    fn ownership(&self, row: usize, actor: usize) -> impl Iterator<Item = i8> + '_ {
        self.visible_entities[row]
            .iter()
            .enumerate()
            .map(move |(index, id)| {
                let Some(id) = id else {
                    return IGNORE_OWNERSHIP;
                };
                self.world
                    .position
                    .players
                    .iter()
                    .position(|player| {
                        if index < encoding::NOBLES {
                            player.purchased.contains(id)
                        } else {
                            player.nobles.contains(id)
                        }
                    })
                    .map_or(2, |owner| i8::from(owner != actor))
            })
    }

    fn finish(&self, settings: Settings) -> Completed {
        let pos = &self.world.position;
        let replay = pos.winners.as_ref().map(|winners| {
            // Header: magic, completed turns, first hits (65535 if censored),
            // signed score difference, winner bit mask and optional replay fields.
            let cells = settings.cells();
            let fields = (u8::from(settings.record_ownership) * OWNERSHIP_FIELD)
                | (u8::from(settings.record_search_values) * SEARCH_VALUE_FIELD);
            let row_bytes = cells * 4
                + ACTIONS * 5
                + 8
                + usize::from(settings.record_ownership) * encoding::PLAYERS
                + usize::from(settings.record_search_values) * 4;
            let mut wire = Vec::with_capacity(22 + self.frames.len() * row_bytes);
            wire.extend_from_slice(b"ASP2");
            for value in self.completed.into_iter().chain(self.hit) {
                wire.extend_from_slice(&value.to_le_bytes());
            }
            wire.extend_from_slice(&(pos.players[0].score - pos.players[1].score).to_le_bytes());
            wire.push(winners.iter().map(|&seat| 1 << seat).sum());
            wire.push(fields);
            for (row, (frame, tokens)) in self
                .frames
                .iter()
                .zip(self.tokens.chunks_exact(cells))
                .enumerate()
            {
                for &token in tokens {
                    wire.extend_from_slice(&token.to_le_bytes());
                }
                wire.extend((0..ACTIONS).map(|action| u8::from(frame.mask & bit(action) != 0)));
                for action in 0..ACTIONS {
                    let one_hot = f64::from(action == frame.action);
                    let value = if frame.deep || settings.record_fast_policy {
                        frame.policy.get(action).copied().unwrap_or(one_hot)
                    } else {
                        0.0
                    };
                    wire.extend_from_slice(&(value as f32).to_le_bytes());
                }
                wire.extend_from_slice(&[
                    frame.action as u8,
                    frame.seat as u8,
                    frame.reached,
                    u8::from(frame.deep),
                ]);
                for value in frame.completed {
                    wire.extend_from_slice(&value.to_le_bytes());
                }
                if settings.record_ownership {
                    wire.extend(self.ownership(row, frame.seat).map(|label| label as u8));
                }
                if settings.record_search_values {
                    wire.extend_from_slice(&frame.search_value.to_le_bytes());
                }
            }
            wire
        });
        Completed {
            id: self.id,
            positions: self.frames.len(),
            sims: self.sims,
            depth_sum: self.depth_sum,
            max_depth: self.max_depth,
            deep: self.frames.iter().filter(|frame| frame.deep).count(),
            replay,
        }
    }

    fn advance(&mut self, settings: Settings) -> Result<Option<Completed>, &'static str> {
        if self.root.is_some() || !self.leaves.is_empty() {
            return Ok(None);
        }
        loop {
            if let Some(search) = &mut self.search {
                if !search.done() {
                    self.leaves = search.prepare()?;
                    if !self.leaves.is_empty() {
                        return Ok(None);
                    }
                    search.update(&[], &[], &[])?;
                    continue;
                }
                let search = self.search.take().unwrap();
                let (action, policy, value, visits, max_depth, mean_depth, _) =
                    search.result_with_state(false)?;
                let sims = visits.iter().sum::<usize>();
                self.sims += sims;
                self.depth_sum += mean_depth * sims as f64;
                self.max_depth = self.max_depth.max(max_depth);
                self.rng[self.world.position.active] = Some(search.into_rng());
                self.step(action, policy, value as f32, settings)?;
                continue;
            }
            if self.world.position.winners.is_some() || self.frames.len() >= settings.limit {
                return Ok(Some(self.finish(settings)));
            }
            let actor = self.world.position.active;
            let obs = self.world.observation(actor);
            let mask = self.world.legal_mask();
            self.deep = self.rng[actor].as_mut().unwrap().uniform() < settings.deep_fraction;
            let tactic = if mask.count_ones() == 1 {
                actions(mask).next()
            } else if settings.endgame && endgame::proven_candidate(&obs) {
                endgame::solve(&obs, mask, true)?.map(|(action, _)| action)
            } else {
                None
            };
            if let Some(action) = tactic {
                let mut tokens = [0.0; encoding::COLOR_ROWS * encoding::WIDTH];
                let mut masks = [false; ACTIONS];
                let tokens = &mut tokens[..settings.cells()];
                encoding::encode(
                    &obs,
                    mask,
                    settings.physics,
                    settings.color,
                    tokens,
                    &mut masks,
                );
                self.record(&obs, mask, tokens, settings);
                self.step(action, Vec::new(), f32::NAN, settings)?;
            } else {
                self.root = Some((obs, mask));
                return Ok(None);
            }
        }
    }

    fn start_search(
        &mut self,
        settings: Settings,
        tokens: &[f32],
        logits: &[f32],
        value: f32,
    ) -> Result<(), &'static str> {
        let (obs, mask) = self.root.take().unwrap();
        self.issued = 0;
        self.record(&obs, mask, tokens, settings);
        let policy = root_priors(mask, logits)?;
        let rng = self.rng[obs.viewer].take().unwrap();
        let config = if self.deep {
            settings.deep
        } else {
            settings.fast
        };
        let mut search = Root::new(obs, mask, &policy, f64::from(value), rng, config)?;
        search.set_schedule(settings.wave_samples, false)?;
        self.search = Some(search);
        Ok(())
    }

    fn submit_leaf(&mut self, logits: &[f32], value: f32) -> Result<(), &'static str> {
        self.leaf_logits.extend_from_slice(logits);
        self.leaf_values.push(value);
        if self.leaf_values.len() == self.leaves.len() {
            self.search.as_mut().unwrap().update(
                &self.leaves,
                &self.leaf_logits,
                &self.leaf_values,
            )?;
            self.leaves.clear();
            self.leaf_logits.clear();
            self.leaf_values.clear();
            self.issued = 0;
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Row {
    slot: usize,
    leaf: Option<usize>,
}

#[pyclass(module = "_arkenstone_native")]
pub struct SelfPlayPool {
    catalog: Arc<Catalog>,
    seeds: Vec<Seed>,
    started: usize,
    slots: Vec<Option<Game>>,
    settings: Settings,
    completed: Vec<Completed>,
    pending: Vec<Row>,
    cursor: usize,
}

impl SelfPlayPool {
    fn fill(&mut self) -> Result<bool, &'static str> {
        let previous = self.started;
        for slot in &mut self.slots {
            if slot.is_none() && self.started < self.seeds.len() {
                *slot = Some(Game::new(
                    self.started,
                    Arc::clone(&self.catalog),
                    self.seeds[self.started],
                )?);
                self.started += 1;
            }
        }
        Ok(previous != self.started)
    }

    fn advance(&mut self) -> Result<(), &'static str> {
        let settings = self.settings;
        let finished = pool().install(|| {
            self.slots
                .par_iter_mut()
                .map(|slot| {
                    let Some(game) = slot else {
                        return Ok(None);
                    };
                    let result = game.advance(settings)?;
                    if result.is_some() {
                        *slot = None;
                    }
                    Ok(result)
                })
                .collect::<Result<Vec<_>, &'static str>>()
        })?;
        self.completed.extend(finished.into_iter().flatten());
        Ok(())
    }

    fn prepare(
        &mut self,
        capacity: usize,
        tokens: &mut [f32],
        masks: &mut [bool],
    ) -> Result<usize, &'static str> {
        if !self.pending.is_empty() {
            return Err("submit inference before advancing the self-play pool");
        }
        self.fill()?;
        self.advance()?;
        if self.fill()? {
            // A replacement can request its first root in this very batch.
            self.advance()?;
        }

        let slots = self.slots.len();
        while self.pending.len() < capacity {
            let mut added = false;
            for _ in 0..slots {
                let slot = self.cursor;
                self.cursor = (slot + 1) % slots;
                let Some(game) = &mut self.slots[slot] else {
                    continue;
                };
                if game.root.is_some() && game.issued == 0 {
                    self.pending.push(Row { slot, leaf: None });
                } else if game.issued < game.leaves.len() {
                    self.pending.push(Row {
                        slot,
                        leaf: Some(game.issued),
                    });
                } else {
                    continue;
                }
                game.issued += 1;
                added = true;
                if self.pending.len() == capacity {
                    break;
                }
            }
            if !added {
                break;
            }
        }
        let rows: Vec<_> = self
            .pending
            .iter()
            .map(|row| {
                let game = self.slots[row.slot].as_ref().unwrap();
                if let Some(index) = row.leaf {
                    let leaf = &game.leaves[index];
                    (&leaf.observation, leaf.mask)
                } else {
                    let (obs, mask) = game.root.as_ref().unwrap();
                    (obs, *mask)
                }
            })
            .collect();
        encode_into(
            &rows,
            self.settings.physics,
            self.settings.color,
            tokens,
            masks,
        );
        Ok(self.pending.len())
    }
}

#[pymethods]
impl SelfPlayPool {
    #[new]
    #[pyo3(signature = (catalog, seeds, settings, *, record_ownership=false, record_search_values=false, record_fast_policy=false))]
    fn new(
        catalog: &NativeCatalog,
        seeds: Vec<Seed>,
        settings: SettingsWire,
        record_ownership: bool,
        record_search_values: bool,
        record_fast_policy: bool,
    ) -> PyResult<Self> {
        let (slots, fast, deep, deep_fraction, wave_samples, limit, endgame, physics, color) =
            settings;
        if slots == 0
            || fast == 0
            || wave_samples == 0
            || !(1..u16::MAX as usize - 1).contains(&limit)
            || !(0.0..=1.0).contains(&deep_fraction)
            || seeds.is_empty()
        {
            return Err(invalid("invalid self-play pool settings"));
        }
        let deep = Config::try_from(deep).map_err(invalid)?;
        Ok(Self {
            catalog: Arc::clone(&catalog.0),
            slots: std::iter::repeat_with(|| None)
                .take(slots.min(seeds.len()))
                .collect(),
            seeds,
            started: 0,
            completed: Vec::new(),
            pending: Vec::new(),
            cursor: 0,
            settings: Settings {
                fast: deep.with_simulations(fast),
                deep,
                deep_fraction,
                wave_samples,
                limit,
                endgame,
                physics,
                color,
                record_ownership,
                record_search_values,
                record_fast_policy,
            },
        })
    }

    fn next_into(
        &mut self,
        py: Python<'_>,
        mut tokens: PyReadwriteArray3<'_, f32>,
        mut masks: PyReadwriteArray2<'_, bool>,
    ) -> PyResult<usize> {
        let capacity = validate_buffers(&tokens, &masks, self.settings.color)?;
        let tokens = tokens
            .as_slice_mut()
            .map_err(|_| invalid("tokens must be contiguous"))?;
        let masks = masks
            .as_slice_mut()
            .map_err(|_| invalid("masks must be contiguous"))?;
        py.allow_threads(|| self.prepare(capacity, tokens, masks))
            .map_err(invalid)
    }

    fn submit(
        &mut self,
        py: Python<'_>,
        tokens: PyReadonlyArray3<'_, f32>,
        logits: PyReadonlyArray2<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<usize> {
        let count = self.pending.len();
        let cells = self.settings.cells();
        let (rows, entities, width) = tokens.as_array().dim();
        if count == 0
            || rows < count
            || entities * width != cells
            || logits.as_array().dim() != (count, ACTIONS)
            || values.as_array().len() != count
        {
            return Err(invalid(
                "inference output does not match self-play requests",
            ));
        }
        let tokens = tokens
            .as_slice()
            .map_err(|_| invalid("tokens must be contiguous"))?;
        let logits = logits
            .as_slice()
            .map_err(|_| invalid("logits must be contiguous"))?;
        let values = values
            .as_slice()
            .map_err(|_| invalid("values must be contiguous"))?;
        py.allow_threads(|| -> Result<usize, &'static str> {
            let mut leaves = 0;
            for (index, row) in self.pending.drain(..).enumerate() {
                let game = self.slots[row.slot].as_mut().unwrap();
                let logits = &logits[index * ACTIONS..][..ACTIONS];
                if row.leaf.is_some() {
                    game.submit_leaf(logits, values[index])?;
                    leaves += 1;
                } else {
                    game.start_search(
                        self.settings,
                        &tokens[index * cells..][..cells],
                        logits,
                        values[index],
                    )?;
                }
            }
            Ok(leaves)
        })
        .map_err(invalid)
    }

    fn done(&self) -> bool {
        self.started == self.seeds.len() && self.slots.iter().all(Option::is_none)
    }

    fn take_completed(&mut self, py: Python<'_>) -> Vec<CompletedWire> {
        self.completed
            .drain(..)
            .map(|game| {
                (
                    game.id,
                    game.positions,
                    game.sims,
                    game.depth_sum,
                    game.max_depth,
                    game.deep,
                    game.replay.map(|rows| PyBytes::new(py, &rows).unbind()),
                )
            })
            .collect()
    }
}
