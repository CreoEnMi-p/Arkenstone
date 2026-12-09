mod acquisition;
mod encoding;
mod endgame;
mod engine;
mod gate;
mod random;
mod search;
mod self_play;

use engine::*;
use numpy::ndarray::{Array2, Array3};
use numpy::{
    IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray2,
    PyReadwriteArray3,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use random::{Random, Xoshiro};
use rayon::prelude::*;
use search::{Config, ConfigWire, Leaf, ReuseTree, Root, SearchResult, SearchRng};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

fn invalid(message: &'static str) -> PyErr {
    PyValueError::new_err(message)
}

static POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

fn pool() -> &'static rayon::ThreadPool {
    POOL.get_or_init(|| rayon::ThreadPoolBuilder::new().build().expect("Rayon pool"))
}

#[pyfunction]
fn configure_threads(threads: usize) -> PyResult<usize> {
    if threads == 0 {
        return Err(invalid("Rust thread count must be positive"));
    }
    if POOL.get().is_none() {
        let configured = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let _ = POOL.set(configured);
    }
    let active = pool().current_num_threads();
    if active != threads {
        return Err(PyRuntimeError::new_err(format!(
            "Rust pool already uses {active} threads"
        )));
    }
    Ok(active)
}

#[pyfunction]
fn rust_threads() -> usize {
    pool().current_num_threads()
}

type CardWire = (u64, usize, i64, usize, Colors);
type NobleWire = (u64, i64, Colors);
type ReserveWire = (usize, Option<usize>, bool);
type PlayerWire = (Gems, Colors, Vec<usize>, Vec<ReserveWire>, Vec<usize>, i64);
type BoardWire = (
    i64,
    Gems,
    [Option<usize>; MARKET],
    [usize; 3],
    Vec<Option<usize>>,
    (usize, usize, usize, usize),
    usize,
    Option<(usize, Gems)>,
    usize,
    Option<Vec<usize>>,
);
type ObservationWire = (BoardWire, Vec<PlayerWire>);

#[pyclass(frozen, module = "_arkenstone_native")]
struct NativeCatalog(Arc<Catalog>);

#[pymethods]
impl NativeCatalog {
    #[new]
    fn new(cards: Vec<CardWire>, nobles: Vec<NobleWire>) -> PyResult<Self> {
        let cards = cards
            .into_iter()
            .map(|(id, level, points, color, cost)| Card {
                id,
                level,
                points,
                color,
                cost,
            })
            .collect();
        let nobles = nobles
            .into_iter()
            .map(|(id, points, requirements)| Noble {
                id,
                points,
                requirements,
            })
            .collect();
        Ok(Self(Arc::new(
            Catalog::new(cards, nobles).map_err(invalid)?,
        )))
    }
}

#[pyclass(frozen, module = "_arkenstone_native")]
struct NativeObservation(Observation);

impl NativeObservation {
    fn policy_observation(&self) -> PyResult<&Observation> {
        let obs = &self.0;
        if obs.position.players.len() != 2 || obs.viewer != obs.position.active {
            return Err(invalid("policy requires an active two-player observation"));
        }
        Ok(obs)
    }

    fn policy_mask(&self, mask: Mask) -> PyResult<&Observation> {
        let obs = self.policy_observation()?;
        if mask == 0 || mask & !obs.position.legal_mask(&obs.catalog, obs.deck_sizes) != 0 {
            return Err(invalid(
                "policy mask contains no actions or an illegal action",
            ));
        }
        Ok(obs)
    }

    fn wire(&self) -> ObservationWire {
        let obs = &self.0;
        let pos = &obs.position;
        let board = (
            pos.target,
            pos.bank,
            pos.market,
            obs.deck_sizes,
            pos.nobles.to_vec(),
            (obs.viewer, pos.first, pos.active, pos.turn),
            pos.phase as usize,
            pos.payment.map(|payment| (payment.action, payment.tokens)),
            pos.passes,
            pos.winners.clone(),
        );
        let players = pos
            .players
            .iter()
            .map(|player| {
                let reserves = player
                    .reserves
                    .iter()
                    .map(|r| (r.level, r.card, r.hidden))
                    .collect();
                (
                    player.tokens,
                    player.bonuses,
                    player.purchased.to_vec(),
                    reserves,
                    player.nobles.to_vec(),
                    player.score,
                )
            })
            .collect();
        (board, players)
    }
}

type PhysicsWire = (
    Option<i64>,
    Option<i64>,
    i64,
    Vec<(i64, i64)>,
    [Option<i64>; MARKET],
    [Option<i64>; RESERVE_LIMIT],
    [Option<i64>; MARKET],
);

#[pymethods]
impl NativeObservation {
    #[new]
    fn new(catalog: &NativeCatalog, wire: ObservationWire) -> PyResult<Self> {
        let (
            (
                target,
                bank,
                market,
                deck_sizes,
                nobles,
                (viewer, first, active, turn),
                phase,
                payment,
                passes,
                winners,
            ),
            players,
        ) = wire;
        let count = players.len();
        let card_ok = |id| id < catalog.0.cards.len();
        let noble_ok = |id| id < catalog.0.nobles.len();
        if !(2..=4).contains(&count)
            || target < 1
            || viewer >= count
            || first >= count
            || active >= count
            || nobles.len() > MAX_NOBLES
            || !market.into_iter().flatten().all(card_ok)
            || !nobles.iter().flatten().copied().all(noble_ok)
        {
            return Err(invalid("invalid public observation"));
        }
        let mut checked = Vec::with_capacity(count);
        for (seat, (tokens, bonuses, purchased, reserves, nobles, score)) in
            players.into_iter().enumerate()
        {
            if reserves.len() > RESERVE_LIMIT
                || !purchased.iter().copied().all(card_ok)
                || !nobles.iter().copied().all(noble_ok)
                || reserves.iter().any(|&(level, card, hidden)| {
                    let restricted = hidden && seat != viewer;
                    match card {
                        Some(id) => {
                            restricted || !card_ok(id) || catalog.0.cards[id].level != level
                        }
                        None => !restricted || !(1..=3).contains(&level),
                    }
                })
            {
                return Err(invalid("invalid reserve or player observation"));
            }
            let reserves = reserves
                .into_iter()
                .map(|(level, card, hidden)| Reserve {
                    level,
                    card,
                    hidden,
                })
                .collect();
            checked.push(Player {
                tokens,
                bonuses,
                purchased: purchased.into(),
                reserves,
                nobles: nobles.into(),
                score,
            });
        }
        let phase = Phase::try_from(phase).map_err(invalid)?;
        if (phase == Phase::Payment) != payment.is_some()
            || (phase == Phase::Terminal) != winners.is_some()
        {
            return Err(invalid("observation phase and payload disagree"));
        }
        let position = Position {
            target,
            bank,
            market,
            nobles: nobles.into(),
            players: checked.into(),
            first,
            active,
            turn,
            phase,
            payment: payment.map(|(action, tokens)| Payment { action, tokens }),
            passes,
            winners,
        };
        Ok(Self(Observation {
            catalog: Arc::clone(&catalog.0),
            position,
            deck_sizes,
            viewer,
        }))
    }

    fn to_wire(&self) -> ObservationWire {
        self.wire()
    }

    #[getter]
    fn target_points(&self) -> i64 {
        self.0.position.target
    }

    fn proven_win_candidate(&self) -> bool {
        endgame::proven_candidate(&self.0)
    }

    fn greedy_action(&self, mask: Mask) -> PyResult<usize> {
        Ok(gate::greedy(self.policy_mask(mask)?, mask))
    }

    fn root_tactic(&self, mask: Mask) -> PyResult<(bool, Option<endgame::Tactic>)> {
        let obs = self.policy_mask(mask)?;
        endgame::root_tactic(obs, mask).map_err(invalid)
    }

    fn endgame_candidate(
        &self,
        horizon: [f64; 2],
        threat_score: i64,
        threat_probability: f64,
    ) -> PyResult<bool> {
        let obs = self.policy_observation()?;
        Ok(
            gate::near_endgame(obs, horizon, threat_score, threat_probability)
                || endgame::has_private_finish(obs),
        )
    }

    #[pyo3(signature = (mask, proven_only=false))]
    fn solve_endgame(&self, mask: Mask, proven_only: bool) -> PyResult<Option<endgame::Tactic>> {
        endgame::solve(self.policy_observation()?, mask, proven_only).map_err(invalid)
    }

    fn gate_reasons(
        &self,
        mask: Mask,
        policy: Vec<f64>,
        entropy: f64,
        horizon: f64,
        config: (f64, f64, i64, f64, f64),
    ) -> PyResult<Vec<&'static str>> {
        if policy.len() != ACTIONS {
            return Err(invalid("gate requires a probability for each action"));
        }
        let (entropy_threshold, confidence, threat_score, threat_probability, disagreement) =
            config;
        Ok(gate::reasons(
            self.policy_mask(mask)?,
            mask,
            &policy,
            entropy,
            horizon,
            &gate::Config {
                entropy: entropy_threshold,
                confidence,
                threat_score,
                threat_probability,
                disagreement,
            },
        ))
    }

    fn sample_lazy(&self, seed: u64) -> PyResult<NativeWorld> {
        Ok(NativeWorld(
            World::sample_lazy(&self.0, &self.0.unseen(), seed).map_err(invalid)?,
        ))
    }

    fn sample(&self, random_state: Vec<u32>) -> PyResult<(NativeWorld, Vec<u32>)> {
        let mut random = Random::from_state(random_state).map_err(invalid)?;
        let world = World::sample(&self.0, &mut random).map_err(invalid)?;
        Ok((NativeWorld(world), random.state()))
    }

    fn physics(&self, seat: usize) -> PyResult<PhysicsWire> {
        if seat >= self.0.position.players.len() {
            return Err(invalid("seat is outside the table"));
        }
        let features = encoding::physics(&self.0, seat, true);
        let clock = features.clock;
        Ok((
            clock.lower,
            clock.projected,
            clock.gap,
            clock.frontier,
            features.market_turns,
            features.reserved_turns,
            features.blocks,
        ))
    }
}

#[pyclass(module = "_arkenstone_native")]
struct NativeWorld(World);

#[pymethods]
impl NativeWorld {
    #[new]
    #[pyo3(signature = (catalog, random_state, count=2, target=15, first=0))]
    fn new(
        catalog: &NativeCatalog,
        random_state: Vec<u32>,
        count: usize,
        target: i64,
        first: usize,
    ) -> PyResult<Self> {
        let random = &mut Random::from_state(random_state).map_err(invalid)?;
        Ok(Self(
            World::new(Arc::clone(&catalog.0), count, target, first, random).map_err(invalid)?,
        ))
    }

    #[getter]
    fn active_player(&self) -> usize {
        self.0.position.active
    }

    #[getter]
    fn turn(&self) -> usize {
        self.0.position.turn
    }

    #[getter]
    fn winners(&self) -> Option<Vec<usize>> {
        self.0.position.winners.clone()
    }

    #[getter]
    fn scores(&self) -> Vec<i64> {
        self.0
            .position
            .players
            .iter()
            .map(|player| player.score)
            .collect()
    }

    fn legal_mask(&self) -> Mask {
        self.0.legal_mask()
    }

    fn inventory_is_valid(&self) -> bool {
        self.0.inventory_is_valid()
    }

    #[pyo3(signature = (viewer=None))]
    fn observation(&self, viewer: Option<usize>) -> PyResult<NativeObservation> {
        let viewer = viewer.unwrap_or(self.0.position.active);
        if viewer >= self.0.position.players.len() {
            return Err(invalid("viewer is outside the table"));
        }
        Ok(NativeObservation(self.0.observation(viewer)))
    }

    fn step(&mut self, action: usize) -> PyResult<()> {
        self.0.step(action).map_err(invalid)
    }
}

type BatchArrays<'py> = (Bound<'py, PyArray3<f32>>, Bound<'py, PyArray2<bool>>);
type EncodedBatch = (Array3<f32>, Array2<bool>);
type EncodingRow<'a> = (&'a Observation, Mask);

fn token_rows(color_entities: bool) -> usize {
    if color_entities {
        encoding::COLOR_ROWS
    } else {
        encoding::ROWS
    }
}

fn encode_into(
    rows: &[EncodingRow<'_>],
    physics: bool,
    color_entities: bool,
    tokens: &mut [f32],
    masks: &mut [bool],
) {
    let cells = token_rows(color_entities) * encoding::WIDTH;
    if rows.len() >= 4 {
        pool().install(|| {
            tokens
                .par_chunks_mut(cells)
                .zip(masks.par_chunks_mut(ACTIONS))
                .zip(rows.par_iter())
                .for_each(|((tokens, masks), &(obs, mask))| {
                    tokens.fill(0.0);
                    masks.fill(false);
                    encoding::encode(obs, mask, physics, color_entities, tokens, masks);
                })
        });
    } else {
        for ((tokens, masks), &(obs, mask)) in tokens
            .chunks_mut(cells)
            .zip(masks.chunks_mut(ACTIONS))
            .zip(rows)
        {
            tokens.fill(0.0);
            masks.fill(false);
            encoding::encode(obs, mask, physics, color_entities, tokens, masks);
        }
    }
}

fn encode_rows(rows: &[EncodingRow<'_>], physics: bool, color_entities: bool) -> EncodedBatch {
    let count = rows.len();
    let entities = token_rows(color_entities);
    let mut tokens = vec![0.0; count * entities * encoding::WIDTH];
    let mut masks = vec![false; count * ACTIONS];
    encode_into(rows, physics, color_entities, &mut tokens, &mut masks);
    (
        Array3::from_shape_vec((count, entities, encoding::WIDTH), tokens).unwrap(),
        Array2::from_shape_vec((count, ACTIONS), masks).unwrap(),
    )
}

fn validate_buffers(
    tokens: &PyReadwriteArray3<'_, f32>,
    masks: &PyReadwriteArray2<'_, bool>,
    color_entities: bool,
) -> PyResult<usize> {
    let (count, rows, width) = tokens.as_array().dim();
    if rows != token_rows(color_entities)
        || width != encoding::WIDTH
        || masks.as_array().dim() != (count, ACTIONS)
        || count == 0
    {
        return Err(invalid("encoding buffers have the wrong shape"));
    }
    Ok(count)
}

fn arrays<'py>(py: Python<'py>, arrays: EncodedBatch) -> BatchArrays<'py> {
    (arrays.0.into_pyarray(py), arrays.1.into_pyarray(py))
}

#[pyfunction]
#[pyo3(signature = (positions, physics, color_entities=false))]
fn encode_batch<'py>(
    py: Python<'py>,
    positions: Vec<(Py<NativeObservation>, Mask)>,
    physics: bool,
    color_entities: bool,
) -> PyResult<BatchArrays<'py>> {
    let rows: Vec<_> = positions
        .iter()
        .map(|(obs, mask)| (&obs.get().0, *mask))
        .collect();
    if rows.iter().any(|&(obs, mask)| {
        obs.position.players.len() != 2
            || obs.viewer != obs.position.active
            || mask == 0
            || mask >> ACTIONS != 0
    }) {
        return Err(invalid(
            "encoding requires active observations with nonempty legal masks",
        ));
    }
    Ok(arrays(
        py,
        py.allow_threads(|| encode_rows(&rows, physics, color_entities)),
    ))
}

#[pyfunction]
#[pyo3(signature = (positions, tokens, masks, physics, color_entities=false))]
fn encode_batch_into(
    py: Python<'_>,
    positions: Vec<(Py<NativeObservation>, Mask)>,
    mut tokens: PyReadwriteArray3<'_, f32>,
    mut masks: PyReadwriteArray2<'_, bool>,
    physics: bool,
    color_entities: bool,
) -> PyResult<()> {
    let count = validate_buffers(&tokens, &masks, color_entities)?;
    let rows: Vec<_> = positions
        .iter()
        .map(|(obs, mask)| (&obs.get().0, *mask))
        .collect();
    if rows.len() > count
        || rows.iter().any(|&(obs, mask)| {
            obs.position.players.len() != 2
                || obs.viewer != obs.position.active
                || mask == 0
                || mask >> ACTIONS != 0
        })
    {
        return Err(invalid("encoding requires active observations with nonempty legal masks and sufficient buffer capacity"));
    }
    let tokens = tokens
        .as_slice_mut()
        .map_err(|_| invalid("tokens must be contiguous"))?;
    let masks = masks
        .as_slice_mut()
        .map_err(|_| invalid("masks must be contiguous"))?;
    py.allow_threads(|| encode_into(&rows, physics, color_entities, tokens, masks));
    Ok(())
}

#[derive(FromPyObject)]
enum SearchRandom {
    Mt19937(Vec<u32>),
    Xoshiro(u64),
}

#[pyclass(module = "_arkenstone_native", frozen)]
struct TreeReuse(ReuseTree);

type ReuseWire = Option<(Option<Py<TreeReuse>>, Vec<usize>)>;

type SearchWire = (
    Py<NativeObservation>,
    Mask,
    Vec<f64>,
    f64,
    SearchRandom,
    ConfigWire,
);

#[pyclass(module = "_arkenstone_native")]
struct SearchBatch {
    roots: Vec<Root>,
    leaves: Vec<Vec<Leaf>>,
    physics: bool,
    color_entities: bool,
    encoding_ns: Option<u64>,
}

impl SearchBatch {
    fn prepare(&mut self) -> Result<usize, &'static str> {
        if !self.leaves.is_empty() {
            return Err("submit leaf evaluations before requesting another batch");
        }
        while self.roots.iter().any(|root| !root.done()) {
            self.leaves = if self.roots.len() == 1 {
                vec![self.roots[0].prepare()?]
            } else {
                pool().install(|| {
                    self.roots
                        .par_iter_mut()
                        .map(Root::prepare)
                        .collect::<Result<Vec<_>, _>>()
                })?
            };
            let count = self.leaves.iter().map(Vec::len).sum();
            if count != 0 {
                return Ok(count);
            }
            self.apply(&[], &[])?;
        }
        Ok(0)
    }

    fn encoding_rows(&self) -> Vec<EncodingRow<'_>> {
        self.leaves
            .iter()
            .flatten()
            .map(|leaf| (&leaf.observation, leaf.mask))
            .collect()
    }

    fn apply(&mut self, logits: &[f32], values: &[f32]) -> Result<(), &'static str> {
        let mut offset = 0;
        for (root, leaves) in self.roots.iter_mut().zip(&self.leaves) {
            let end = offset + leaves.len();
            root.update(
                leaves,
                &logits[offset * ACTIONS..end * ACTIONS],
                &values[offset..end],
            )?;
            offset = end;
        }
        self.leaves.clear();
        Ok(())
    }
}

#[pymethods]
impl SearchBatch {
    #[new]
    #[pyo3(signature = (requests, physics, profiling=false, color_entities=false, wave_samples=1, dominant_stop=false, *, reuse=None))]
    fn new(
        requests: Vec<SearchWire>,
        physics: bool,
        profiling: bool,
        color_entities: bool,
        wave_samples: usize,
        dominant_stop: bool,
        reuse: Option<Vec<ReuseWire>>,
    ) -> PyResult<Self> {
        let reuse = reuse.unwrap_or_else(|| (0..requests.len()).map(|_| None).collect());
        if reuse.len() != requests.len() {
            return Err(invalid("tree reuse entries must match the search batch"));
        }
        let mut roots = Vec::with_capacity(requests.len());
        for ((obs, mask, policy, value, random_state, config), reuse) in
            requests.into_iter().zip(reuse)
        {
            let obs = obs.get().0.clone();
            let random = match random_state {
                SearchRandom::Mt19937(state) => {
                    SearchRng::from(Random::from_state(state).map_err(invalid)?)
                }
                SearchRandom::Xoshiro(seed) => SearchRng::Lazy(Xoshiro::new(seed)),
            };
            let config = Config::try_from(config).map_err(invalid)?;
            let mut root = Root::new(obs, mask, &policy, value, random, config).map_err(invalid)?;
            root.set_schedule(wave_samples, dominant_stop)
                .map_err(invalid)?;
            if let Some((prior, played)) = reuse {
                root.enable_reuse(prior.as_ref().map(|tree| &tree.get().0), &played);
            }
            if profiling {
                root.enable_profiling();
            }
            roots.push(root);
        }
        Ok(Self {
            roots,
            leaves: Vec::new(),
            physics,
            color_entities,
            encoding_ns: profiling.then_some(0),
        })
    }

    fn next_batch<'py>(&mut self, py: Python<'py>) -> PyResult<Option<BatchArrays<'py>>> {
        let result = py
            .allow_threads(|| {
                if self.prepare()? == 0 {
                    return Ok(None);
                }
                let start = self.encoding_ns.is_some().then(Instant::now);
                let output = encode_rows(&self.encoding_rows(), self.physics, self.color_entities);
                if let (Some(start), Some(total)) = (start, &mut self.encoding_ns) {
                    *total += start.elapsed().as_nanos() as u64;
                }
                Ok(Some(output))
            })
            .map_err(invalid)?;
        Ok(result.map(|result| arrays(py, result)))
    }

    fn prepare_batch(&mut self, py: Python<'_>) -> PyResult<usize> {
        py.allow_threads(|| self.prepare()).map_err(invalid)
    }

    #[pyo3(signature = (tokens, masks, offset=0))]
    fn encode_pending(
        &mut self,
        py: Python<'_>,
        mut tokens: PyReadwriteArray3<'_, f32>,
        mut masks: PyReadwriteArray2<'_, bool>,
        offset: usize,
    ) -> PyResult<()> {
        let capacity = validate_buffers(&tokens, &masks, self.color_entities)?;
        let rows = self.encoding_rows();
        if offset >= rows.len() {
            return Err(invalid("pending leaves start outside the batch"));
        }
        let rows = &rows[offset..rows.len().min(offset.saturating_add(capacity))];
        let tokens = tokens
            .as_slice_mut()
            .map_err(|_| invalid("tokens must be contiguous"))?;
        let masks = masks
            .as_slice_mut()
            .map_err(|_| invalid("masks must be contiguous"))?;
        let start = self.encoding_ns.is_some().then(Instant::now);
        py.allow_threads(|| encode_into(rows, self.physics, self.color_entities, tokens, masks));
        if let (Some(start), Some(total)) = (start, &mut self.encoding_ns) {
            *total += start.elapsed().as_nanos() as u64;
        }
        Ok(())
    }

    fn submit(
        &mut self,
        logits: PyReadonlyArray2<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        let count: usize = self.leaves.iter().map(Vec::len).sum();
        if count == 0
            || logits.as_array().dim() != (count, ACTIONS)
            || values.as_array().len() != count
        {
            return Err(invalid("evaluation shape does not match pending leaves"));
        }
        let logits = logits
            .as_slice()
            .map_err(|_| invalid("logits must be contiguous"))?;
        let values = values
            .as_slice()
            .map_err(|_| invalid("values must be contiguous"))?;
        self.apply(logits, values).map_err(invalid)
    }

    fn results(&self) -> PyResult<Vec<SearchResult>> {
        self.roots
            .iter()
            .map(|root| root.result().map_err(PyRuntimeError::new_err))
            .collect()
    }

    fn tuning(&self) -> Vec<(bool, Option<&'static str>, bool)> {
        self.roots.iter().map(Root::tuning).collect()
    }

    fn take_reuse(&mut self) -> PyResult<Vec<Option<TreeReuse>>> {
        if self.roots.iter().any(|root| !root.done()) {
            return Err(PyRuntimeError::new_err("search is still running"));
        }
        Ok(self
            .roots
            .iter_mut()
            .map(|root| root.take_reuse().map(TreeReuse))
            .collect())
    }

    fn timings_ns(&self) -> (u64, u64, u64, u64) {
        let mut summed = [0; 3];
        for root in &self.roots {
            for (total, sample) in summed.iter_mut().zip(root.timings()) {
                *total += sample;
            }
        }
        (
            summed[0],
            summed[1],
            summed[2],
            self.encoding_ns.unwrap_or_default(),
        )
    }
}

#[pyfunction]
fn encode_compact_batch_into(
    py: Python<'_>,
    positions: Vec<(Py<NativeObservation>, Mask)>,
    physics: bool,
    color: bool,
    mut tokens: PyReadwriteArray2<'_, u8>,
    mut masks: PyReadwriteArray2<'_, bool>,
) -> PyResult<()> {
    let count = positions.len();
    if tokens.as_array().dim() != (count, encoding::COMPACT_BYTES)
        || masks.as_array().dim() != (count, ACTIONS)
    {
        return Err(invalid("invalid compact encoding buffers"));
    }
    let rows: Vec<_> = positions
        .iter()
        .map(|(obs, mask)| (&obs.get().0, *mask))
        .collect();
    for &(obs, mask) in &rows {
        if obs.position.players.len() != 2
            || obs.viewer != obs.position.active
            || mask == 0
            || mask >> ACTIONS != 0
            || obs.position.target != 15
            || obs.position.turn > u16::MAX as usize
        {
            return Err(invalid(
                "compact encoding requires an active two-player 15-point observation",
            ));
        }
        encoding::validate_compact(&obs.catalog).map_err(invalid)?;
    }
    let tokens = tokens
        .as_slice_mut()
        .map_err(|_| invalid("tokens must be contiguous"))?;
    let masks = masks
        .as_slice_mut()
        .map_err(|_| invalid("masks must be contiguous"))?;
    py.allow_threads(|| {
        pool().install(|| {
            tokens
                .par_chunks_mut(encoding::COMPACT_BYTES)
                .zip(masks.par_chunks_mut(ACTIONS))
                .zip(rows.into_par_iter())
                .for_each(|((out, legal), (obs, mask))| {
                    encoding::encode_compact(obs, mask, physics, color, out, legal);
                })
        })
    });
    Ok(())
}

#[pymodule]
fn _arkenstone_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add("API_VERSION", 3)?;
    module.add("COLOR_ENCODING_VERSION", 1)?;
    module.add("COMPACT_OBSERVATION_BYTES", encoding::COMPACT_BYTES)?;
    module.add_class::<NativeCatalog>()?;
    module.add_class::<NativeObservation>()?;
    module.add_class::<NativeWorld>()?;
    module.add_class::<SearchBatch>()?;
    module.add_class::<TreeReuse>()?;
    module.add_class::<self_play::SelfPlayPool>()?;
    module.add_function(wrap_pyfunction!(self_play::self_play_root_priors, module)?)?;
    module.add_function(wrap_pyfunction!(encode_batch, module)?)?;
    module.add_function(wrap_pyfunction!(encode_batch_into, module)?)?;
    module.add_function(wrap_pyfunction!(encode_compact_batch_into, module)?)?;
    module.add_function(wrap_pyfunction!(configure_threads, module)?)?;
    module.add_function(wrap_pyfunction!(rust_threads, module)?)?;
    Ok(())
}
