"""Audit the continuous native pool, replay ABI, and new inference modes."""

from pathlib import Path
from random import Random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents import GreedyAgent
from agents.neural import NeuralAgent
from engine import ACTION_COUNT, Catalog, WorldState
from engine.native import NativeBackend, load_native
from nn.models import ModelConfig, build_model
from nn.native_inference import LeafEvaluator
from search.gumbel import SearchConfig
from search.gumbel_native import native_config
from train.continuous import replay_columns
from train.data import Batch, EpisodeTrace, Frame
from train.replay import ReplayRing


@pytest.fixture(autouse=True)
def one_thread():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(original)


@pytest.fixture
def backend(catalog):
    native = load_native("auto", color_entities=True)
    if native is None:
        pytest.skip("compatible Rust backend unavailable")
    if not hasattr(native, "SelfPlayPool"):
        pytest.fail("rebuild the Rust extension for continuous-inference tests")
    return NativeBackend(native, catalog)


def _play(backend, seeds, slots, capacity, limit):
    settings = (slots, 4, native_config(SearchConfig(8, depth=2)), 0.25, 3, limit, False, True, True)
    pool = backend.module.SelfPlayPool(backend._catalog, seeds, settings)
    tokens = np.empty((capacity, 31, 42), dtype=np.float32)
    masks = np.empty((capacity, ACTION_COUNT), dtype=np.bool_)
    results = {}
    while not pool.done():
        count = pool.next_into(tokens, masks)
        if count:
            form = np.ascontiguousarray(np.where(masks[:count], np.arange(ACTION_COUNT, dtype=np.float32) * -0.04,
                                                 -np.inf))
            pool.submit(tokens, form, np.zeros(count, dtype=np.float32))
        for row in pool.take_completed():
            assert row[0] not in results
            results[row[0]] = row[1:]
    return results


def test_pool_seeds_and_replay_are_independent_of_slot_and_transfer_counts(backend):
    seeds = [(i, 2**45 + i, 2**63 + i) for i in range(5)]
    expected = _play(backend, seeds, slots=1, capacity=6, limit=1024)
    actual = _play(backend, seeds, slots=3, capacity=2, limit=1024)
    assert actual == expected
    assert all(game[-1] is not None for game in actual.values())

    for index, row in actual.items():
        replay = replay_columns(row[-1], 31)
        trace = EpisodeTrace(WorldState.new(backend.catalog, seed=seeds[index][0]))
        frames = []
        for tokens, mask, action in zip(replay["tokens"], replay["masks"], replay["actions"], strict=True):
            actor = trace.world.active_player
            position = backend.pack(trace.world.get_observation(actor))
            legal = trace.world.legal_mask()
            x, m = backend.encode([position], [legal], True, color_entities=True)
            np.testing.assert_array_equal(tokens, x[0])
            np.testing.assert_array_equal(mask, m[0])
            frames.append(Frame(torch.from_numpy(x[0]), torch.from_numpy(m[0]), int(action), actor, trace.timing()))
            trace.step(int(action))
        batch = Batch.stack([trace.result().example(frame) for frame in frames])
        for name in ("actions", "outcomes", "horizons", "horizon_valid", "score_diffs"):
            np.testing.assert_array_equal(replay[name], getattr(batch, name).numpy())
        with ReplayRing(7) as ring:
            ring.append_columns(replay)
            assert ring.size == min(7, row[0])
            assert ring.cursor == row[0] % 7


def test_continuous_truncation_refills_and_discards_unfinished_replay(backend):
    result = _play(backend, [(i, i, i) for i in range(9)], slots=2, capacity=1, limit=1)
    assert set(result) == set(range(9))
    assert {(row[0], row[-1]) for row in result.values()} == {(1, None)}


def test_native_encoding_writes_only_live_rows(backend):
    world = backend.world(15)
    position, mask = world.position(), world.legal_mask()
    expected = backend.encode([position], [mask], True, color_entities=True)
    tokens = np.full((2, 31, 42), np.nan, np.float32)
    masks = np.zeros((2, ACTION_COUNT), np.bool_)
    backend.module.encode_batch_into([(position, mask.bits)], tokens, masks, True, True)
    np.testing.assert_array_equal(tokens[:1], expected[0])
    np.testing.assert_array_equal(masks[:1], expected[1])
    assert np.isnan(tokens[1]).all() and not masks[1].any()


def _boards(catalog, count):
    rng = Random(811385)
    while count:
        world = WorldState.new(catalog, seed=rng.getrandbits(64))
        while count and world.winners is None:
            mask = world.legal_mask()
            obs = world.get_observation(world.active_player)
            yield obs, mask
            count -= 1
            world.step(GreedyAgent().select_action(obs, mask) if rng.random() < 0.65 else rng.choice(tuple(mask.actions())))


def test_unpadding_matches_dense_on_1000_reachable_positions(catalog):
    standard = Path("local-data")
    if (standard / "cards.json").is_file() and (standard / "nobles.json").is_file():
        catalog = Catalog.load(standard / "cards.json", standard / "nobles.json")
        catalog.validate_standard_counts()
    torch.manual_seed(585)
    agent = NeuralAgent(build_model(ModelConfig("color_attention", d_model=32, n_layers=2)))
    runtime = LeafEvaluator(agent, 32, unpadding=True)
    boards = list(_boards(catalog, 1000))
    for start in range(0, len(boards), 32):
        batch = boards[start:start + 32]
        for index, (obs, mask) in enumerate(batch):
            x, m = agent.encode(obs, mask)
            runtime.tokens[index].copy_(x)
            runtime.masks[index].copy_(m)
        logits, values = runtime.evaluate(len(batch))
        dense = agent.predict_batch(runtime.tokens[:len(batch)], runtime.masks[:len(batch)])
        allowed = runtime.mask_view[:len(batch)]
        assert np.max(np.abs(logits[allowed] - dense.logits.numpy()[allowed])) < 1e-5
        assert np.max(np.abs(values - dense.value.numpy())) < 1e-5
        np.testing.assert_array_equal(np.isneginf(logits), ~allowed)
        np.testing.assert_array_equal(logits.argmax(1), dense.logits.argmax(1).numpy())


def test_dominant_stop_preserves_selected_action_and_virtual_waves_save_rounds(backend):
    state = Random(2026).getstate()[1]

    def run(position, mask, prior, q_norm, wave_samples, stop):
        cfg = SearchConfig(128, c_scale=0.2, depth=6, auto_candidates=True, q_norm=q_norm)
        search = backend.module.SearchBatch(
            [(position, mask.bits, prior, 0.0, state, native_config(cfg))],
            False, color_entities=True, wave_samples=wave_samples, dominant_stop=stop,
        )
        waves = 0
        while (batch := search.next_batch()) is not None:
            _, masks = batch
            search.submit(np.where(masks, 0.0, -np.inf).astype(np.float32), np.zeros(len(masks), np.float32))
            waves += 1
        action, _, _, visits, *_ = search.results()[0]
        return action, sum(visits), waves

    saved = 0
    batched_waves = []
    for index, (obs, mask) in enumerate(_boards(backend.catalog, 40)):
        position = backend.pack(obs)
        high = next(mask.actions())
        prior = tuple((1.0 if a == high else 1e-28) if index % 2 else (1.0 / mask.bits.bit_count() if mask[a] else 0.0)
                      for a in range(ACTION_COUNT))
        for mode in ("none", "minmax"):
            ref = run(position, mask, prior, mode, 1, False)
            stop = run(position, mask, prior, mode, 1, True)
            assert stop[0] == ref[0] and stop[1] <= ref[1]
            saved += ref[1] - stop[1]
            if index % 2 == 0 and mode == "none":
                parallel = run(position, mask, prior, mode, 8, False)
                stopped_parallel = run(position, mask, prior, mode, 8, True)
                assert parallel[1] == ref[1] == 128
                assert stopped_parallel[0] == parallel[0] and stopped_parallel[1] <= parallel[1]
                batched_waves.append((ref[2], parallel[2]))
    assert saved > 0
    assert any(new <= 7 < old for old, new in batched_waves)
