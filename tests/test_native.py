"""Compare the native engine and search against the Python reference."""

from collections import Counter
from pathlib import Path
from random import Random

import pytest

from engine import Action, Card, Catalog, Rules, WorldState
from engine.native import NativeBackend, load_native


@pytest.fixture(scope="module")
def native():
    module = load_native("auto")
    if module is None:
        pytest.skip("native extension is not installed")
    return module


@pytest.fixture
def catalogs(catalog):
    standard = Path(__file__).resolve().parents[1] / "local-data"
    if (standard / "cards.json").is_file() and (standard / "nobles.json").is_file():
        actual = Catalog.load(standard / "cards.json", standard / "nobles.json")
        actual.validate_standard_counts()
        return catalog, actual
    return (catalog,)


def test_native_2000_paired_random_games(native, catalogs):
    rng = Random(787234)
    backends = [NativeBackend(native, catalog) for catalog in catalogs]
    totals = [[sum(card.level == level for card in backend.catalog.cards) for level in range(1, 4)]
              for backend in backends]
    card_ids = [{card.id for card in backend.catalog.cards} for backend in backends]
    phases = Counter()
    for game in range(2000):
        index = game % len(backends)
        backend = backends[index]
        rules = Rules(2 + game % 3, 4 + game % 10)
        seed = rng.getrandbits(64)
        first = rng.randrange(rules.player_count)
        oracle = WorldState.new(backend.catalog, seed=seed, rules=rules, first_player=first)
        world = backend.world(seed, rules, first)
        for _ in range(2048):
            actor = oracle.active_player
            assert world.legal_mask() == (mask := oracle.legal_mask())
            assert world.inventory_is_valid()
            inventory = [card.id for deck in oracle.decks for card in deck]
            inventory.extend(card.id for card in oracle.market if card is not None)
            inventory.extend(card.id for player in oracle.players for card in player.purchased)
            inventory.extend(reserve.card.id for player in oracle.players for reserve in player.reserves)
            assert len(inventory) == len(card_ids[index]) and set(inventory) == card_ids[index]
            for seat in range(rules.player_count):
                expected = oracle.get_observation(seat)
                observed = world.get_observation(seat)
                assert observed == expected
                # Every view exposes public stock and deck counts, including dark reserve tiers.
                if seat == actor:
                    assert tuple(stock + sum(p.tokens[i] for p in observed.players)
                                 for i, stock in enumerate(observed.bank)) == rules.initial_bank
                    cards = Counter(c.level for c in observed.market if c is not None)
                    cards.update(c.level for p in observed.players for c in p.purchased)
                    cards.update(r.level for p in observed.players for r in p.reserves)
                    assert [cards[level] + observed.deck_sizes[level - 1] for level in range(1, 4)] == totals[index]
                    phases[observed.phase.value] += 1
            if oracle.winners is not None:
                assert world.scores == oracle.scores and world.winners == oracle.winners
                break
            legal = list(mask.actions())
            buys = [action for action in legal if Action.BUY_MARKET <= action < Action.RESERVE_MARKET]
            action = rng.choice(buys if buys and rng.random() < 0.8 else legal)
            oracle.step(action)
            world.step(action)
        else:
            pytest.fail(f"fuzz game did not terminate: {game=}, {seed=}")
    assert set(phases) == {"MainAction", "ChooseNoble", "ChoosePayment", "DiscardGems", "Terminal"}


def test_native_500_features_and_conditional_samples(native, catalogs):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from features.entities import extract_features
    from nn.encoding import encode_observation
    from search.endgame import private_finish_cards

    rng = Random(155213)
    count = 500 // len(catalogs)
    for catalog in catalogs:
        backend = NativeBackend(native, catalog)
        world = WorldState.new(catalog, seed=24)
        packed = []
        masks = []
        python_rows = []
        for _ in range(count):
            if world.winners is not None:
                world = WorldState.new(catalog, seed=rng.getrandbits(64))
            obs, mask = world.get_observation(world.active_player), world.legal_mask()
            held = backend.pack(obs)
            active = obs.players[obs.viewer]
            visible = [card for card in obs.market if card is not None]
            visible.extend(reserve.card for reserve in active.reserves)
            points = max((card.points for card in visible), default=0)
            nobles = max((noble.points for noble in obs.nobles if noble is not None), default=0)
            assert held.proven_win_candidate() == bool(
                active.score + points + nobles >= obs.rules.target_points or private_finish_cards(obs)
            )
            assert held.target_points == obs.rules.target_points
            packed.append(held)
            masks.append(mask)
            py_features = extract_features(obs)
            for seat, player in enumerate(py_features.players):
                lower, projected, gap, frontier, market, reserves, blocks = held.physics(seat)
                clock = player.clock
                assert (lower, projected, gap, tuple(frontier)) == (
                    clock.lower_bound, clock.projected_turns, clock.remaining_points, clock.frontier,
                )
                for entity in py_features.cards:
                    if entity.owner is None:
                        assert market[entity.slot] == entity.turns[seat]
                        assert blocks[entity.slot] == entity.block_turns[seat]
                    elif entity.owner == seat:
                        assert reserves[entity.slot] == entity.turns[seat]
            python_rows.append(encode_observation(obs, mask, use_domain_physics=True))
            sample_seed = rng.getrandbits(64)
            left, right = Random(sample_seed), Random(sample_seed)
            oracle, sampled = WorldState.sample(obs, left), backend.sample(obs, right)
            assert left.getstate() == right.getstate()
            assert [oracle.get_observation(i) for i in range(2)] == [sampled.get_observation(i) for i in range(2)]
            assert sampled.legal_mask() == oracle.legal_mask()
            for _ in range(3):
                if world.winners is not None:
                    break
                mask = world.legal_mask()
                legal = list(mask.actions())
                buys = [a for a in legal if Action.BUY_MARKET <= a < Action.RESERVE_MARKET]
                world.step(rng.choice(buys or legal))
        tokens, legal = backend.encode(packed, masks, True)
        assert tokens.flags.c_contiguous and legal.flags.c_contiguous
        np.testing.assert_allclose(tokens, torch.stack([row[0] for row in python_rows]).numpy(), atol=1e-5, rtol=0)
        np.testing.assert_array_equal(legal, torch.stack([row[1] for row in python_rows]).numpy())


@pytest.mark.parametrize(("pool", "widen"), [(0, False), (8, False), (8, True)])
def test_native_search_matches_python_batches_and_ignores_real_hidden_assignments(native, catalog, pool, widen):
    torch = pytest.importorskip("torch")
    from dataclasses import replace
    from agents.neural import NeuralAgent
    from nn.models import ModelConfig, build_model
    from search.gumbel import SearchConfig, SearchRequest, gumbel_search_batch
    from search.gumbel_native import native_search_batch

    torch.manual_seed(7)
    torch.set_num_threads(1)
    neural = NeuralAgent(build_model(ModelConfig("mlp", hidden=16)))
    backend = NativeBackend(native, catalog)
    world = WorldState.new(catalog, seed=91)
    world.step(Action.RESERVE_DECK)
    changed = world.clone()
    hidden = changed.players[0].reserves[0]
    changed.players[0].reserves[0] = replace(hidden, card=changed.decks[0][0])
    changed.decks[0][0] = hidden.card
    changed.decks[1].reverse()
    obs = world.get_observation(world.active_player)
    assert obs == changed.get_observation(world.active_player)
    mask = world.legal_mask()
    assert mask == changed.legal_mask()
    config = SearchConfig(131, gumbel_scale=1.0, q_norm="minmax", turn_depth=2,
                          auto_candidates=bool(pool), c_scale=0.2 if pool else 1.0,
                          determinization_pool=pool, progressive_widening=widen)
    requests = [
        SearchRequest(obs, mask, neural.decide(obs, mask), Random(43), config),
        SearchRequest(changed.get_observation(world.active_player), mask, neural.decide(obs, mask), Random(43),
                      config),
        SearchRequest(obs, mask, neural.decide(obs, mask), Random(88), SearchConfig(17, depth=3, candidates=3)),
    ]
    python_requests = [replace(request, rng=Random()) for request in requests]
    for target, source in zip(python_requests, requests, strict=True):
        target.rng.setstate(source.rng.getstate())
    expected = gumbel_search_batch(python_requests, neural)
    telemetry = Counter()
    actual = native_search_batch(backend, [backend.pack(r.observation) for r in requests], requests, neural, telemetry)
    buffered = [replace(r, rng=Random(seed)) for r, seed in zip(requests, (43, 43, 88), strict=True)]
    double = native_search_batch(backend, [backend.pack(r.observation) for r in buffered], buffered,
                                neural, double_buffer=True)
    for result, single in zip(double, actual, strict=True):
        assert (result.action, result.visits, result.max_depth, result.mean_depth) == (
            single.action, single.visits, single.max_depth, single.mean_depth,
        )
        assert result.probabilities == pytest.approx(single.probabilities, abs=1e-5)
        assert result.value == pytest.approx(single.value, abs=1e-6)
    assert [r.rng.getstate() for r in buffered] == [r.rng.getstate() for r in requests]
    assert actual[0] == actual[1] and telemetry["max_leaf_batch"] > 1
    for result, reference, native_request, python_request in zip(actual, expected, requests, python_requests, strict=True):
        assert (result.action, result.visits, result.max_depth, result.mean_depth) == (
            reference.action, reference.visits, reference.max_depth, reference.mean_depth,
        )
        assert mask[result.action] and sum(result.visits) == native_request.config.simulations
        assert all(result.probabilities[a] == result.visits[a] == 0
                   for a in range(len(result.visits)) if not mask[a])
        assert result.probabilities == pytest.approx(reference.probabilities, abs=1e-5)
        assert result.value == pytest.approx(reference.value, abs=1e-6)
        assert native_request.rng.getstate() == python_request.rng.getstate()

def test_native_tree_reuse_round_trip_requires_the_played_public_continuation(native, catalog):
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np

    from agents.neural import NeuralDecision
    from engine import ACTION_COUNT, LegalMask
    from search.gumbel import SearchConfig
    from search.gumbel_native import NativeSearchRequest, ReuseSession, native_search_batch

    world = WorldState.new(catalog, seed=91, first_player=1)
    world.step(Action.RESERVE_DECK)
    assert world.active_player == 0
    opening, reply = Action.TAKE_DOUBLE, Action.TAKE_DOUBLE + 1
    backend = NativeBackend(native, catalog)
    config = SearchConfig(64, depth=4, tree_reuse=True)
    agent = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(
        physics_enabled=False, color_entities=False,
    )))

    class ScriptedEvaluator:
        independent_batches = False

        def refresh_weights(self):
            pass

        def launch(self, tokens, masks, *, lane):
            logits = np.where(masks, -70.0, -np.inf).astype(np.float32)
            logits[np.arange(len(masks)), masks.argmax(axis=1)] = -1.0
            logits[masks[:, reply], reply] = 0.0
            return SimpleNamespace(result=lambda: (logits, np.full(len(masks), 0.5, dtype=np.float32)))

    def search(world, mask, reuse):
        p = 1 / mask.bits.bit_count()
        policy = NeuralDecision(next(mask.actions()), tuple(p if mask[i] else 0.0 for i in range(ACTION_COUNT)),
                                0.0, 0.0, (), 0.0)
        obs = backend.pack(world.get_observation(world.active_player))
        request = NativeSearchRequest(mask, policy, Random(74), config, reuse=reuse)
        return native_search_batch(backend, [obs], [request], agent, evaluator=ScriptedEvaluator())[0]

    session = ReuseSession()
    assert search(world, LegalMask(1 << opening), session).action == opening
    for action in (opening, reply):
        world.step(action)
        session.record(action)
    changed = world.clone()
    reserve = changed.players[1].reserves[0]
    changed.players[1].reserves[0] = replace(reserve, card=changed.decks[0][0])
    changed.decks[0][0] = reserve.card
    changed.decks[1].reverse()

    alternate = ReuseSession(session.tree, session.played.copy())
    wrong_trace = ReuseSession(session.tree, [opening, Action.TAKE_DOUBLE + 2])
    mask = world.legal_mask()
    exact = search(world, mask, session)
    assert exact.tree_reuse_hit and mask[exact.action]
    assert sum(exact.visits) == config.simulations
    assert exact == search(changed, changed.legal_mask(), alternate)
    assert not search(world, mask, wrong_trace).tree_reuse_hit



def test_native_determination_spills_for_large_custom_catalogs(native):
    catalog = Catalog(tuple(Card(index, 1, 1, index % 5, (1,) * 5) for index in range(140)), ())
    backend = NativeBackend(native, catalog)
    game = WorldState.new(catalog, seed=31)
    game.step(Action.RESERVE_DECK)
    observation = game.get_observation(game.active_player)
    expected = WorldState.sample(observation, Random(47))
    actual = backend.sample(observation, Random(47))
    assert actual.inventory_is_valid()
    for index in range(2):
        assert actual.get_observation(index) == expected.get_observation(index)


def test_native_request_unpacks_only_when_needed_and_caches_the_observation(native, catalog):
    pytest.importorskip("torch")
    from train.gumbel_az import _proven_action
    from train.parallel import GameSpec, Request, Timing

    backend = NativeBackend(native, catalog)
    backend.profile = Counter()
    world = backend.world(430)
    mask = world.legal_mask()
    native_obs = world.position()
    tokens, legal = backend.encode([native_obs], [mask], True)
    request = Request(GameSpec(0, 430, 0, "self", 1, 2), 0, "learner", Timing((0, 0), (False, False)),
                      tokens[0], legal[0], None, mask, native_obs, backend)
    assert request.target_points == 15 and _proven_action(request) is None
    assert backend.profile["unpack_count"] == 0
    assert request.observation is request.observation
    assert backend.profile["unpack_count"] == 1


def test_native_paired_eval_preserves_seeded_seat_and_score_results(native, catalog):
    from eval.quick_eval import quick_eval

    backend = NativeBackend(native, catalog)
    expected = quick_eval(catalog, games=6, seed=358)
    actual = quick_eval(catalog, games=6, seed=358, backend=backend, parallel_games=4)
    fields = ("greedy_by_seat", "average_scores", "average_turns", "micro_steps")
    assert {name: actual[name] for name in fields} == {name: expected[name] for name in fields}


def test_cuda_leaf_graph_matches_eager_on_padded_and_reused_batches(native, catalog):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA BF16 unavailable")
    from agents.neural import NeuralAgent
    from nn.models import ModelConfig, build_model
    from nn.native_inference import NativeEvaluator

    torch.manual_seed(7)
    backend = NativeBackend(native, catalog)
    worlds = [backend.world(seed) for seed in range(6)]
    tokens, masks = backend.encode([world.position() for world in worlds], [world.legal_mask() for world in worlds],
                                   True)
    model = build_model(ModelConfig(d_model=32, n_layers=1)).cuda()
    agent = NeuralAgent(model, amp=True)
    graph = NativeEvaluator(agent)
    for rows in (slice(0, 3), slice(1, 5), slice(2, 5), slice(0, 6)):
        target = agent.predict_batch(torch.from_numpy(tokens[rows]), torch.from_numpy(masks[rows]))
        logits, values = graph.predict(tokens[rows], masks[rows])
        np.testing.assert_allclose(logits, target.logits.cpu().numpy(), rtol=0, atol=1e-5)
        np.testing.assert_allclose(values, target.value.cpu().numpy(), rtol=0, atol=1e-5)

    # Force different data into the ignored fourth slot of the same capture.
    graph.predict_root(tokens[:4], masks[:4])
    first = tuple(head.clone() for head in graph.predict_root(tokens[:3], masks[:3]))
    graph.predict_root(tokens[[0, 1, 2, 5]], masks[[0, 1, 2, 5]])
    second = graph.predict_root(tokens[:3], masks[:3])
    eager = agent.predict_batch(torch.from_numpy(tokens[:3]), torch.from_numpy(masks[:3]))
    for left, right, reference in zip(first, second, eager, strict=True):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
        torch.testing.assert_close(left, reference.cpu(), rtol=0, atol=1e-5)
    with torch.no_grad():
        model.outcomes.value_head.bias.add_(0.5)
    changed = graph.predict_root(tokens[:3], masks[:3]).value
    eager_value = agent.predict_batch(torch.from_numpy(tokens[:3]), torch.from_numpy(masks[:3])).value.cpu()
    assert not torch.equal(first[1], changed)
    torch.testing.assert_close(changed, eager_value, rtol=0, atol=1e-5)

    from search.gumbel import SearchConfig, SearchRequest
    from search.gumbel_native import native_search_batch

    worlds = worlds[:4]
    positions = [world.position() for world in worlds]
    roots = graph.predict_root(tokens[:4], masks[:4])
    decisions = [agent.describe(type(roots)(*(head[i:i + 1] for head in roots)), 15) for i in range(4)]

    def requests():
        return [SearchRequest(world.get_observation(0), world.legal_mask(), decision, Random(i),
                              SearchConfig(128 if i % 2 == 0 else 16, gumbel_scale=1))
                for i, (world, decision) in enumerate(zip(worlds, decisions, strict=True))]

    single, double = requests(), requests()
    baseline = native_search_batch(backend, positions, single, agent, evaluator=graph)
    pipelined = native_search_batch(backend, positions, double, agent, evaluator=graph, double_buffer=True)
    for a, b, left, right in zip(baseline, pipelined, single, double, strict=True):
        assert (a.action, a.visits, a.max_depth, a.mean_depth) == (b.action, b.visits, b.max_depth, b.mean_depth)
        assert a.probabilities == pytest.approx(b.probabilities, abs=1e-5)
        assert a.value == pytest.approx(b.value, abs=1e-6)
        assert left.rng.getstate() == right.rng.getstate()


def test_double_buffer_preserves_collection_and_replay_order(native, catalog):
    torch = pytest.importorskip("torch")
    from dataclasses import fields
    from nn.models import ModelConfig, build_model
    from train import gumbel_az
    from train.parallel import NativeGames

    torch.manual_seed(71)
    torch.set_num_threads(1)
    model = build_model(ModelConfig("mlp", hidden=16))
    backend = NativeBackend(native, catalog)
    args, search = gumbel_az._parse(["--smoke", "--output-dir", "unused", "--profile"])[1:]
    with NativeGames(backend, 4, physics=False) as pool:
        left, first = gumbel_az._collect(pool, model, args, search, Random(572))
        args.double_buffer = True
        right, second = gumbel_az._collect(pool, model, args, search, Random(572))

    assert first["simulations"] == second["simulations"]
    assert first["actor_observations_unpacked"] < first["positions"]
    for (a, policy_a, mask_a), (b, policy_b, mask_b) in zip(left, right, strict=True):
        for field in fields(a):
            torch.testing.assert_close(getattr(a, field.name), getattr(b, field.name), rtol=0, atol=0)
        torch.testing.assert_close(policy_a, policy_b, rtol=0, atol=1e-5)
        assert torch.equal(mask_a, mask_b)


def test_native_gate_and_greedy_match_python(native, catalogs):
    from agents import GreedyAgent
    from agents.neural import NeuralDecision
    from engine import ACTION_COUNT
    from search.gate import GateConfig, trigger_reasons

    greedy = GreedyAgent()
    rng = Random(664)
    configs = (GateConfig(), GateConfig(0.0, 0.0, 7, 0.95, 1.0))
    reached = set()
    for catalog in catalogs:
        backend = NativeBackend(native, catalog)
        for seed in range(10):
            world = WorldState.new(catalog, seed=seed, rules=Rules(target_points=8))
            while world.winners is None:
                obs = world.get_observation(world.active_player)
                mask = world.legal_mask()
                position = backend.pack(obs)
                action = greedy.select_action(obs, mask)
                assert position.greedy_action(mask.bits) == action
                legal = tuple(mask.actions())
                top = legal[seed % len(legal)]
                probs = tuple((1 + (i == top)) / (len(legal) + 1) if mask[i] else 0
                              for i in range(ACTION_COUNT))
                decision = NeuralDecision(top, probs, rng.random() * 4, 0,
                                          ((0, rng.random()), (0, rng.random())), 0)
                for cfg in configs:
                    expected = trigger_reasons(obs, mask, decision, cfg)
                    actual = position.gate_reasons(
                        mask.bits, probs, decision.entropy, decision.horizon_probabilities[1][1],
                        (cfg.entropy_threshold, cfg.confidence_threshold, cfg.threat_score,
                         cfg.threat_probability, cfg.disagreement_gap),
                    )
                    assert tuple(actual) == expected
                    reached.update(actual)
                world.step(action)
    assert reached == {"uncertainty", "opponent_threat", "disagreement"}


def test_lazy_determinizations_follow_python_rules_without_exposing_hidden_cards(native, catalog):
    from engine.state import ReservedCard

    backend = NativeBackend(native, catalog)
    world = WorldState.new(catalog, seed=7)
    world.step(Action.RESERVE_DECK)
    obs = world.get_observation(world.active_player)
    position = backend.pack(obs)
    unseen = {card for card in world.decks[0]} | {world.players[0].reserves[0].card}
    seen = set()
    draw = Action.RESERVE_MARKET
    for seed in range(64):
        first = position.sample_lazy(seed)
        second = position.sample_lazy(seed)
        assert backend.unpack(first.observation(obs.viewer)) == obs
        hidden = backend.unpack(first.observation(0)).players[0].reserves[0].card
        assert hidden in unseen
        first.step(draw)
        second.step(draw)
        actual = backend.unpack(first.observation(first.active_player))
        assert backend.unpack(second.observation(second.active_player)) == actual
        refill = actual.market[0]
        assert refill in unseen and refill != hidden
        seen.add((hidden, refill))

        expected = WorldState.sample(obs, Random(seed))
        expected.players[0].reserves[0] = ReservedCard(hidden, True)
        expected.decks[0] = sorted(unseen - {hidden, refill}, key=lambda card: card.id) + [refill]
        expected.step(draw)
        assert actual == expected.get_observation(expected.active_player)
        assert first.legal_mask() == expected.legal_mask().bits
        assert first.inventory_is_valid()
    assert len(seen) > 32


@pytest.mark.parametrize("search_rng", ["mt19937", "xoshiro"])
def test_quick_eval_native_hybrid_and_greedy_do_not_unpack(native, catalog, monkeypatch, search_rng):
    from agents import GreedyAgent
    from agents.hybrid import HybridAgent
    from agents.neural import NeuralAgent
    from eval.quick_eval import quick_eval
    from nn.models import ModelConfig, build_model
    from search.gate import GateConfig
    from search.gumbel import SearchConfig

    backend = NativeBackend(native, catalog)
    model = build_model(ModelConfig(d_model=16, n_layers=1, use_domain_physics=False))
    monkeypatch.setattr(backend, "unpack", lambda _: pytest.fail("unexpected Python observation"))
    backend.profile = Counter()
    report = quick_eval(
        catalog, games=2, seed=19, backend=backend, search_rng=search_rng, names=("hybrid", "greedy"),
        contender=lambda seed: HybridAgent(
            NeuralAgent(model), seed=seed, gate=GateConfig(confidence_threshold=1, threat_score=0),
            search=SearchConfig(simulations=4, depth=2, determinization_pool=2),
        ),
        opponent=lambda _: GreedyAgent(),
    )
    assert report["endgame_trigger_rate"] > 0
    assert report["gumbel_trigger_rate"] > 0
    assert backend.profile["unpack_count"] == 0
    assert all(backend.profile[stage] > 0 for stage in ("determination_cpu", "step_cpu", "infoset_cpu"))


def test_quick_eval_unpacks_for_a_python_policy(native, catalog):
    from agents import GreedyAgent
    from engine import ActorObservation
    from eval.quick_eval import quick_eval

    class PythonPolicy(GreedyAgent):
        def select_action(self, obs, mask):
            assert isinstance(obs, ActorObservation)
            return super().select_action(obs, mask)

    backend = NativeBackend(native, catalog)
    backend.profile = Counter()
    report = quick_eval(catalog, games=2, backend=backend, contender=lambda _: PythonPolicy())
    assert 0 < backend.profile["unpack_count"] < report["micro_steps"]
