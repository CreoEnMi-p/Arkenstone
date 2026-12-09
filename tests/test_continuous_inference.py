"""Audit the continuous native pool, replay ABI, and new inference modes."""

from dataclasses import replace
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from agents import GreedyAgent
from agents.neural import NeuralAgent
from engine import ACTION_COUNT, Action, Catalog, WorldState
from engine.native import NativeBackend, load_native
from nn.compact import COMPACT_BYTES, CompactExpansion
from nn.encoding import OPP_RESERVE_START, encode_observation
from nn.models import HORIZONS, ModelConfig, Prediction, build_model
from nn.native_inference import LeafEvaluator, PipelineEvaluator
from search.gumbel import SearchConfig
from search.gumbel_native import native_config
from train.continuous import replay_columns, self_play_pool
from train.data import IGNORE_TARGET, Batch, EpisodeTrace, Frame, entity_ids, next_opponent_actions
from train.gumbel_az import _collect, _game_specs
from train.parallel import NativeGames
from train.replay import ReplayRing
from train.signals import EXPERIMENT, RolloutHeads, Signals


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


def _play(backend, seeds, slots, capacity, limit, *, compact=False, **replay_fields):
    settings = (slots, 4, native_config(SearchConfig(8, depth=2)), 0.25, 3, limit, False, True, True)
    pool = backend.module.SelfPlayPool(backend._catalog, seeds, settings, compact=compact, **replay_fields)
    tokens = (np.empty((capacity, COMPACT_BYTES), dtype=np.uint8) if compact else
              np.empty((capacity, 31, 42), dtype=np.float32))
    prepare = pool.next_compact_into if compact else pool.next_into
    submit = pool.submit_compact if compact else pool.submit
    masks = np.empty((capacity, ACTION_COUNT), dtype=np.bool_)
    results = {}
    while not pool.done():
        count = prepare(tokens, masks)
        if count:
            form = np.ascontiguousarray(np.where(masks[:count], np.arange(ACTION_COUNT, dtype=np.float32) * -0.04,
                                                 -np.inf))
            submit(tokens, form, np.zeros(count, dtype=np.float32))
        for row in pool.take_completed():
            assert row[0] not in results
            results[row[0]] = row[1:]
    return results


@pytest.mark.parametrize("record_targets", [False, True])
def test_pool_seeds_and_replay_are_independent_of_slot_and_transfer_counts(backend, record_targets):
    seeds = [(i, 2**45 + i, 2**63 + i) for i in range(5)]
    fields = dict(record_ownership=True, record_search_values=True, record_fast_policy=True) if record_targets else {}
    signals = Signals(ownership_weight=1, opp_policy_weight=1, search_value_weight=1) if record_targets else Signals()
    expected = _play(backend, seeds, slots=1, capacity=6, limit=1024, **fields)
    actual = _play(backend, seeds, slots=3, capacity=2, limit=1024, **fields)
    assert actual == expected
    assert all(game[-1] is not None for game in actual.values())

    for index, row in actual.items():
        blob = row[-1]
        assert blob[:4] == b"ASP2"
        replay = replay_columns(blob, 31, signals=signals)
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
            assert replay_columns(blob, 31).keys() == replay.keys() - {"ownership", "opp_actions", "search_values"}
            np.testing.assert_array_equal(replay["opp_actions"], next_opponent_actions(tuple(frames)).numpy())
            np.testing.assert_array_equal(np.isnan(replay["search_values"]), replay["masks"].sum(axis=1) == 1)
            assert (~replay["policy_mask"]).any()
            np.testing.assert_allclose(replay["policy"].sum(axis=1), 1, atol=1e-6)
        else:
            assert not {"ownership", "opp_actions", "search_values"} & replay.keys()
            with pytest.raises(ValueError, match="missing ownership targets"):
                replay_columns(blob, 31, signals=EXPERIMENT)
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


def test_pool_replay_matches_synchronous_collector_with_all_signals(backend):
    class DeterministicNetwork(torch.nn.Module):
        config = ModelConfig("color_attention")

        def __init__(self):
            super().__init__()
            logits = torch.arange(ACTION_COUNT, dtype=torch.float32) * -0.04
            logits[Action.BUY_MARKET:Action.RESERVE_MARKET] += 8
            logits[Action.RESERVE_DECK:Action.PASS] += 5
            logits[Action.PASS] = -10
            self.logits = torch.nn.Parameter(logits, requires_grad=False)

        def forward(self, tokens, masks):
            count = len(tokens)
            logits = self.logits.expand(count, -1).masked_fill(~masks, -torch.inf)
            values = tokens.new_full((count,), 0.125)
            return Prediction(logits, values, tokens.new_zeros((count, 2, len(HORIZONS))), tokens.new_zeros(count))

    args = SimpleNamespace(games_per_wave=5, pool_slots=3, fast_simulations=4, deep_fraction=0.25,
                           wave_samples=1, endgame=True, profile=False, amp=False, double_buffer=False)
    signals = replace(EXPERIMENT, opp_policy_weight=0.1, search_value_weight=0.1, fast_policy_weight=0.1)
    search = SearchConfig(8, depth=3, c_scale=0.2, determinization_pool=8)
    model = DeterministicNetwork()
    sync_pool = NativeGames(backend, 2, physics=True, color_entities=True, record_owners=True)
    sync, _ = _collect(sync_pool, model, args, search, Random(582), signals=signals)
    runtime = LeafEvaluator(NeuralAgent(model), 8)
    blobs = {}
    specs = _game_specs(args, Random(582))
    hidden = searched = forced_win = 0
    with ReplayRing(97, window_scale=signals.replay_window_scale, seen=100) as ring:
        report = self_play_pool(backend, runtime, specs, args, search, ring, signals=signals,
                                on_game=lambda index, _positions, blob: blobs.update({index: blob}))
        assert report["games"] == len(specs) and report["truncated_games"] == 0
        assert ring.seen == 100 + report["positions"]
        assert ring.window == min(ring.size, int(signals.replay_window_scale * ring.seen ** 0.75))
    for spec, (batch, policy, policy_mask) in zip(specs, sync, strict=True):
        actual = replay_columns(blobs[spec.index], model.config.entity_rows, signals=signals)
        expected = dict(batch.columns(), policy=policy, policy_mask=policy_mask)
        assert actual.keys() == expected.keys()
        for name, column in expected.items():
            expected_array = column.numpy()
            np.testing.assert_array_equal(actual[name], expected_array, err_msg=name)
            assert actual[name].dtype == expected_array.dtype, name
            assert actual[name].tobytes() == expected_array.tobytes(), name
        world = WorldState.new(backend.catalog, seed=spec.seed)
        for row, action in enumerate(actual["actions"]):
            obs = world.get_observation(world.active_player)
            for index, reserve in enumerate(obs.players[1 - obs.viewer].reserves, OPP_RESERVE_START):
                if reserve.card is None:
                    assert actual["ownership"][row, index] == IGNORE_TARGET
                    hidden += 1
            if np.isfinite(actual["search_values"][row]):
                searched += 1
            elif actual["masks"][row].sum() > 1:
                forced_win += 1
            world.step(int(action))
    assert hidden and searched and forced_win


@pytest.fixture
def cuda_compile():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")
    pytest.importorskip("triton")


def test_compiled_leaf_inference_uses_current_wdl_expectation(backend, cuda_compile, monkeypatch):
    def training_only(*_args, **_kwargs):
        pytest.fail("compiled leaf inference called a training-only head")

    monkeypatch.setattr(RolloutHeads, "forward", training_only)
    torch.manual_seed(34)
    model = build_model(ModelConfig("color_attention", d_model=32, n_layers=1, wdl=True, hl_gauss=True)).cuda().eval()
    agent = NeuralAgent(model, amp=True)
    runtime = LeafEvaluator(agent, 8, compile_model=True)
    for index, (obs, mask) in enumerate(_boards(backend.catalog, 5)):
        tokens, masks = agent.encode(obs, mask)
        runtime.tokens[index].copy_(tokens)
        runtime.masks[index].copy_(masks)

    @torch.inference_mode()
    def predict():
        logits, values = runtime.evaluate(5)
        assert logits.shape == (5, ACTION_COUNT) and values.shape == (5,)
        tokens, masks = runtime.tokens[:5].cuda(), runtime.masks[:5].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            eager = model(tokens, masks)
            raw, *_ = model.training_outputs(tokens, masks)
        probabilities = raw.value.softmax(dim=-1)
        torch.testing.assert_close(eager.value, probabilities[:, 2] - probabilities[:, 0])
        torch.testing.assert_close(torch.from_numpy(values), eager.value.cpu(), atol=0.02, rtol=0.02)
        legal = runtime.mask_view[:5]
        np.testing.assert_array_equal(np.isneginf(logits), ~legal)
        np.testing.assert_allclose(logits[legal], eager.logits.cpu().numpy()[legal], atol=0.06, rtol=0.02)
        return values.copy()

    before = predict()
    with torch.no_grad():
        model.outcomes.value_head.bias[2].add_(2)
    assert np.all(predict() > before + 0.1)
    assert runtime.inference_rows == 16 and runtime.valid_rows == 10


@pytest.mark.parametrize("pipeline", [False, True])
def test_compiled_pool_trains_resumes_and_exports_ema(backend, cuda_compile, tmp_path, pipeline):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from nn.checkpoints import load_checkpoint
    from nn.export_onnx import main as export
    from train.gumbel_az import main

    last, best, onnx_path = (tmp_path / name for name in ("last.pt", "best.pt", "best.onnx"))
    common = [
        "--smoke", "--backend", "rust", "--device", "cuda", "--amp", "--compile", "--pool-slots", "3",
        "--inference-batch", "8", "--c-scale", "0.2", "--determinization-pool", "8", "--games-per-wave", "3",
        "--warmup-games", "1", "--batch-size", "32", "--fast-simulations", "2", "--deep-simulations", "4",
        "--eval-every", "2", "--eval-simulations", "16", "--no-final-eval", "--output-dir", str(tmp_path),
        "--replay-mmap", str(tmp_path / "replay"), "--rust-threads", str(backend.module.rust_threads()),
    ]
    if pipeline:
        common.append("--pipeline")
    main([*common, "--preset", "compact", "--training-signals", "--opp-policy-weight", "0.1",
          "--search-value-weight", "0.1", "--fast-policy-weight", "0.1", "--waves", "2"])
    model, metadata = load_checkpoint(last, load_training_state=True)
    first = metadata["training_state"]
    assert first["wave"] == 2 and first["games"] == 6
    assert model.config.wdl and model.config.hl_gauss
    assert all(row["optimizer_steps"] and np.isfinite(row["loss"]) for row in first["progress"])
    selected, metadata = load_checkpoint(best)
    assert metadata["training"]["wave"] == 2
    for name, weights in selected.state_dict().items():
        torch.testing.assert_close(weights, first["ema_weights"][name], rtol=0, atol=0)

    main([*common, "--resume", str(last), "--waves", "3"])
    _, metadata = load_checkpoint(last, load_training_state=True)
    resumed = metadata["training_state"]
    assert resumed["wave"] == 3 and resumed["games"] == 9
    assert resumed["contract"] == first["contract"]
    assert resumed["progress"][:2] == first["progress"]
    wave = resumed["progress"][-1]
    assert resumed["replay_seen"] == first["replay_seen"] + wave["positions"]
    assert wave["optimizer_steps"] and np.isfinite(wave["loss"])
    assert wave["ownership_loss"] > 0 and wave["opp_policy_loss"] > 0
    assert resumed["scheduler"]["last_epoch"] == first["scheduler"]["last_epoch"] + wave["optimizer_steps"]
    export([str(best), str(onnx_path), "--verify"])
    assert onnx_path.is_file()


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


def test_compact_asp2_preserves_observations_and_labels(backend, cuda_compile):
    device = torch.device("cuda")
    decode = CompactExpansion(backend.catalog, physics=True, color=True, device=device)
    seeds = [(i, 2**45 + i, 2**63 + i) for i in range(5)]
    fields = dict(record_ownership=True, record_search_values=True, record_fast_policy=True)
    signals = Signals(ownership_weight=1, opp_policy_weight=1, search_value_weight=1)
    dense = _play(backend, seeds, slots=1, capacity=6, limit=1024, **fields)
    compact = _play(backend, seeds, slots=3, capacity=2, limit=1024, compact=True, **fields)
    max_error = 0
    for index, result in compact.items():
        assert result[:-1] == dense[index][:-1]
        assert result[-1][:4] == b"ASP2"
        expected = replay_columns(dense[index][-1], 31, signals=signals)
        actual = replay_columns(result[-1], 31, signals=signals)
        assert actual["tokens"].dtype == np.uint8 and actual["tokens"].shape[1] == COMPACT_BYTES
        restored = decode(torch.from_numpy(actual["tokens"].copy()).to(device)).cpu().numpy()
        max_error = max(max_error, np.abs(restored - expected["tokens"]).max())
        for name in expected.keys() - {"tokens"}:
            np.testing.assert_array_equal(actual[name], expected[name], err_msg=name)
        with ReplayRing(7, expansion=decode) as replay:
            replay.append_columns(actual)
            batch, _, _ = replay.sample(11, device)
            assert replay.size == 7 and batch.tokens.shape == (11, 31, 42)
    assert max_error < 1e-6


@torch.inference_mode()
def _check_compact_positions(backend, agent, boards):
    packed = [(backend.pack(obs), mask.bits) for obs, mask in boards]
    config = agent.model.config
    physics, color = config.physics_enabled, config.color_entities
    evaluator = PipelineEvaluator(
        agent, 128, expansion=CompactExpansion(backend.catalog, physics=physics, color=color, device=agent.device),
        compile_model=True,
    )
    decode = torch.compile(evaluator.expansion, dynamic=False, fullgraph=True)
    max_diff = 0.
    matches = 0
    for start in range(0, len(boards), 128):
        subset = boards[start:start + 128]
        count = len(subset)
        lane = evaluator.lanes[(start // 128) % 2]
        backend.module.encode_compact_batch_into(packed[start:start + count], physics, color,
                                                 lane.token_view[:count], lane.mask_view[:count])
        observations, masks = zip(*subset, strict=True)
        x, m = backend.encode([pos for pos, _ in packed[start:start + count]], masks, physics, color_entities=color)
        py_x, py_m = zip(*(encode_observation(obs, mask, use_domain_physics=physics, color_entities=color)
                           for obs, mask in zip(observations, masks, strict=True)), strict=True)
        lane.tokens[count:].copy_(lane.tokens[:1].expand(128 - count, -1))
        actual = decode(lane.tokens.to(agent.device))[:count].cpu().numpy()
        max_diff = max(max_diff, np.max(np.abs(x - actual)), np.max(np.abs(torch.stack(py_x).numpy() - actual)))
        assert np.array_equal(m, lane.mask_view[:count])
        assert np.array_equal(torch.stack(py_m).numpy(), m)
        # Run both inputs through the same model/batch precision. This check
        # isolates representation from differences between eager and compiled GEMMs.
        padded = np.concatenate((x, np.repeat(x[:1], 128 - count, axis=0)))
        expanded_padded = np.concatenate((actual, np.repeat(actual[:1], 128 - count, axis=0)))
        lane.masks[count:].copy_(lane.masks[:1].expand(128 - count, -1))
        legacy = agent.predict_batch(torch.from_numpy(padded), lane.masks).logits[:count]
        expanded = agent.predict_batch(torch.from_numpy(expanded_padded), lane.masks).logits[:count]
        matches += (legacy.argmax(1) == expanded.argmax(1)).sum().item()
        evaluator.launch(lane, count)
        logits, values = evaluator.result(lane, None)
        assert np.isneginf(logits[~m]).all() and np.isfinite(values).all()
    return max_diff, matches


def test_compact_gpu_matches_1000_reachable_positions(backend, cuda_compile):
    standard = Path("local-data")
    catalog = backend.catalog
    if (standard / "cards.json").is_file() and (standard / "nobles.json").is_file():
        catalog = Catalog.load(standard / "cards.json", standard / "nobles.json")
        catalog.validate_standard_counts()
        backend = NativeBackend(backend.module, catalog)
    torch.manual_seed(585)
    agent = NeuralAgent(build_model(ModelConfig("color_attention", d_model=32, n_layers=2)).cuda(), amp=False)
    error, matches = _check_compact_positions(backend, agent, list(_boards(catalog, 1000)))
    print(f"compact GPU: max_abs_diff={error:.9g}, legal argmax={matches}/1000")
    assert error < 1e-6
    assert matches == 1000


def test_compact_wire_cannot_see_an_opponents_hidden_reserve(backend):
    original = WorldState.new(backend.catalog, seed=42)
    original.step(Action.RESERVE_DECK)
    changed = original.clone()
    hidden = changed.players[0].reserves[0]
    changed.players[0].reserves[0] = replace(hidden, card=changed.decks[0][0])
    changed.decks[0][0] = hidden.card
    packed = [(backend.pack(world.get_observation(world.active_player)), world.legal_mask().bits)
              for world in (original, changed)]
    tokens = np.empty((2, COMPACT_BYTES), np.uint8)
    masks = np.empty((2, ACTION_COUNT), np.bool_)
    backend.module.encode_compact_batch_into(packed, True, True, tokens, masks)
    np.testing.assert_array_equal(tokens[0], tokens[1])
    np.testing.assert_array_equal(masks[0], masks[1])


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
