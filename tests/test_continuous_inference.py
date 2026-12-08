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
from train.data import Batch, EpisodeTrace, Frame, entity_ids, next_opponent_actions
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


def _play(backend, seeds, slots, capacity, limit, **replay_fields):
    settings = (slots, 4, native_config(SearchConfig(8, depth=2)), 0.25, 3, limit, False, True, True)
    pool = backend.module.SelfPlayPool(backend._catalog, seeds, settings, **replay_fields)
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


@pytest.mark.parametrize("record_targets", [False, True])
def test_pool_seeds_and_replay_are_independent_of_slot_and_transfer_counts(backend, record_targets):
    seeds = [(i, 2**45 + i, 2**63 + i) for i in range(5)]
    fields = dict(record_ownership=True, record_search_values=True, record_fast_policy=True) if record_targets else {}
    expected = _play(backend, seeds, slots=1, capacity=6, limit=1024, **fields)
    actual = _play(backend, seeds, slots=3, capacity=2, limit=1024, **fields)
    assert actual == expected
    assert all(game[-1] is not None for game in actual.values())

    for index, row in actual.items():
        blob = row[-1]
        assert blob[:4] == (b"ASP2" if record_targets else b"ASP1")
        replay = replay_columns(blob, 31, opp_actions=record_targets)
        trace = EpisodeTrace(WorldState.new(backend.catalog, seed=seeds[index][0]))
        frames = []
        for tokens, mask, action in zip(replay["tokens"], replay["masks"], replay["actions"], strict=True):
            actor = trace.world.active_player
            obs = trace.world.get_observation(actor)
            position = backend.pack(obs)
            legal = trace.world.legal_mask()
            x, m = backend.encode([position], [legal], True, color_entities=True)
            np.testing.assert_array_equal(tokens, x[0])
            np.testing.assert_array_equal(mask, m[0])
            ids = entity_ids(obs) if record_targets else None
            frames.append(Frame(torch.from_numpy(x[0]), torch.from_numpy(m[0]), int(action), actor, trace.timing(), ids))
            trace.step(int(action))
        terminal = trace.result(record_owners=record_targets)
        batch = Batch.stack([terminal.example(frame) for frame in frames])
        for name, target in batch.columns():
            np.testing.assert_array_equal(replay[name], target.numpy())
        if record_targets:
            np.testing.assert_array_equal(replay["opp_actions"], next_opponent_actions(tuple(frames)).numpy())
            np.testing.assert_array_equal(np.isnan(replay["search_values"]), replay["masks"].sum(axis=1) == 1)
            assert (~replay["policy_mask"]).any()
            np.testing.assert_allclose(replay["policy"].sum(axis=1), 1, atol=1e-6)
        else:
            assert not {"ownership", "opp_actions", "search_values"} & replay.keys()
        with ReplayRing(7) as ring:
            ring.append_columns(replay)
            assert ring.size == min(7, row[0])
            assert ring.cursor == row[0] % 7


def test_continuous_training_applies_auxiliary_targets(backend, tmp_path):
    from nn.checkpoints import load_checkpoint
    from train.gumbel_az import main

    main([
        "--smoke", "--backend", "rust", "--device", "cpu", "--arch", "color_attention",
        "--pool-slots", "2", "--inference-batch", "8", "--waves", "1", "--games-per-wave", "2",
        "--warmup-games", "1", "--batch-size", "32", "--fast-simulations", "1", "--deep-simulations", "2",
        "--eval-simulations", "1", "--no-final-eval", "--training-signals", "--opp-policy-weight", "0.1",
        "--fast-policy-weight", "0.1", "--search-value-weight", "0.1", "--output-dir", str(tmp_path),
    ])
    model, metadata = load_checkpoint(tmp_path / "last.pt", load_training_state=True)
    state = metadata["training_state"]
    wave = state["progress"][-1]
    assert model.config.wdl and model.config.hl_gauss
    assert wave["games"] == 2 and wave["optimizer_steps"] > 0
    assert wave["ownership_loss"] > 0 and wave["opp_policy_loss"] > 0
    assert state["replay_seen"] == wave["positions"] and state["ema_weights"]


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
        for packed, padded in zip(runtime.evaluate_root(len(batch)), dense, strict=True):
            torch.testing.assert_close(packed, padded, rtol=0, atol=1e-5)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_quick_eval_unpadding_runs_policy_only_roots(backend, monkeypatch, device):
    from eval.quick_eval import quick_eval

    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("CUDA BF16 unavailable")
    torch.manual_seed(21)
    model = build_model(ModelConfig("color_attention", d_model=32, n_layers=1, wdl=True, hl_gauss=True)).to(device)
    packed_forward = model.forward_unpadded
    shapes = []

    def packed(tokens, masks, indices):
        shapes.append(tuple(indices.shape))
        return packed_forward(tokens, masks, indices)

    def dense(*args, **kwargs):
        pytest.fail("unpadding requested but policy root used dense inference")

    monkeypatch.setattr(model, "forward_unpadded", packed)
    monkeypatch.setattr(model, "forward", dense)
    report = quick_eval(
        backend.catalog, games=2, backend=backend, parallel_games=2, unpadding=True, inference_batch=1,
        contender=lambda seed: NeuralAgent(model, temperature=0.5, seed=seed, amp=device == "cuda"),
        opponent=lambda seed: GreedyAgent(), names=("color_attention", "greedy"),
    )
    assert len(report["game_results"]) == 2
    assert shapes and all(rows == 1 for rows, _ in shapes)
    assert any(entities < model.config.entity_rows for _, entities in shapes)
    assert "mean_leaf_batch" not in report


def test_quick_eval_onnx_reports_native_search_visits(backend, tmp_path, monkeypatch):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from eval.quick_eval import quick_eval
    from nn.export_onnx import export_onnx
    from nn.onnx_inference import OnnxAgent, OnnxCpuEvaluator
    from search import gumbel_native

    torch.manual_seed(21)
    model = build_model(ModelConfig("color_attention", d_model=32, n_layers=1))
    path = tmp_path / "policy.onnx"
    export_onnx(model, path)
    evaluator = OnnxCpuEvaluator(path)
    # One candidate gives a provable action before visiting any leaf.
    configs = iter((SearchConfig(8, depth=3, candidates=1), SearchConfig(8, depth=3, candidates=2)))
    searches = []
    search_batch = gumbel_native.native_search_batch

    def record_search(*args, **kwargs):
        results = search_batch(*args, **kwargs)
        searches.extend(results)
        return results

    monkeypatch.setattr(gumbel_native, "native_search_batch", record_search)
    report = quick_eval(
        backend.catalog, games=2, backend=backend, parallel_games=2,
        contender=lambda seed: OnnxAgent(evaluator, seed=seed, search=next(configs), endgame=True, dominant_stop=True),
        opponent=lambda seed: GreedyAgent(), names=("onnx", "greedy"),
    )
    stats = report["policy_metrics"]["onnx"]
    games = [game for game in report["game_telemetry"] if game["policy"] == "onnx"]
    visits = [sum(result.visits) for result in searches]
    total_visits = sum(visits)
    assert len(games) == 2
    assert 0 in visits and total_visits > 0
    assert sum(game["search_simulations"] for game in games) == total_visits
    decisions = sum(game["decisions"] for game in games)
    assert stats["gumbel_trigger_rate"] == len(searches) / decisions
    assert stats["system2_trigger_rate"] == stats["endgame_trigger_rate"]
    assert stats["trigger_reasons"]["gate:always"] == len(searches)
    assert stats["mean_search_depth"] == pytest.approx(
        sum(result.mean_depth * count for result, count in zip(searches, visits, strict=True)) / total_visits
    )
    assert stats["max_search_depth"] == max(result.max_depth for result in searches) > 0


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
