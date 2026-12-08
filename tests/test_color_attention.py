from dataclasses import replace
from pathlib import Path
from random import Random

import pytest

torch = pytest.importorskip("torch")

from agents import GreedyAgent
from agents.neural import NeuralAgent
from engine import Action, Catalog, WorldState
from engine.native import NativeBackend, load_native
from nn.encoding import (
    BANK_SLOT, COLOR_COST_START, COLOR_START, COLOR_SUPPLY_START, COLOR_TOKEN_COUNT, HIGH_POINTS_START,
    encode_observation,
)
from nn.models import COLOR_PRESETS, ColorPolicy, ModelConfig, build_model


@pytest.fixture
def standard_if_available(catalog):
    cards, nobles = Path("local-data/cards.json"), Path("local-data/nobles.json")
    if not (cards.is_file() and nobles.is_file()):
        return catalog
    standard = Catalog.load(cards, nobles)
    standard.validate_standard_counts()
    return standard


@pytest.fixture(autouse=True)
def one_torch_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def test_color_encoder_matches_native_on_500_positions(standard_if_available):
    module = load_native("auto", color_entities=True)
    if module is None:
        pytest.skip("install the Rust extension with color encoding")
    catalog = standard_if_available
    native = NativeBackend(module, catalog)
    rng = Random(260193)
    world = WorldState.new(catalog, seed=rng.getrandbits(64))
    greedy = GreedyAgent()
    observations, masks = [], []
    for _ in range(500):
        if world.winners is not None:
            world = WorldState.new(catalog, seed=rng.getrandbits(64))
        obs = world.get_observation(world.active_player)
        mask = world.legal_mask()
        observations.append(obs)
        masks.append(mask)
        legal = tuple(mask.actions())
        world.step(rng.choice(legal) if rng.random() < 0.35 else greedy.select_action(obs, mask))

    positions = [native.pack(obs) for obs in observations]
    for physics in (False, True):
        native_tokens, native_masks = native.encode(positions, masks, physics, color_entities=True)
        tokens, legal = zip(*(encode_observation(obs, mask, use_domain_physics=physics, color_entities=True)
                              for obs, mask in zip(observations, masks, strict=True)))
        assert torch.equal(torch.from_numpy(native_masks), torch.stack(legal))
        assert torch.equal(torch.from_numpy(native_tokens), torch.stack(tokens))


def test_hidden_world_changes_do_not_reach_color_model(standard_if_available):
    world = WorldState.new(standard_if_available, seed=71)
    world.step(Action.RESERVE_DECK)
    changed = world.clone()
    reserve = changed.players[0].reserves[0]
    changed.players[0].reserves[0] = replace(reserve, card=changed.decks[0][0])
    changed.decks[0][0] = reserve.card
    changed.decks[1].reverse()

    model = build_model(ModelConfig("color_attention")).eval()
    agent = NeuralAgent(model)
    actor = world.active_player
    left = agent.encode(world.get_observation(actor), world.legal_mask())
    right = agent.encode(changed.get_observation(actor), changed.legal_mask())
    assert torch.equal(left[0], right[0]) and torch.equal(left[1], right[1])
    assert all(torch.equal(a, b) for a, b in zip(agent.predict(*left), agent.predict(*right), strict=True))
    module = load_native("auto", color_entities=True)
    if module is not None:
        backend = NativeBackend(module, world.catalog)
        worlds = (world, changed)
        encoded, masks = backend.encode([backend.pack(w.get_observation(actor)) for w in worlds],
                                        [w.legal_mask() for w in worlds], True, color_entities=True)
        assert torch.equal(torch.from_numpy(encoded[0]), torch.from_numpy(encoded[1]))
        assert torch.equal(torch.from_numpy(masks[0]), torch.from_numpy(masks[1]))

    # Every tier can be reconstructed independently from public cards.
    obs = world.get_observation(actor)
    public = {card.id for card in obs.market if card}
    for level in range(1, 4):
        unseen = [card for card in obs.catalog.cards if card.level == level and card.id not in public]
        colors = left[0][COLOR_START:]
        if obs.deck_sizes[level - 1] == 0:
            unseen = []
        assert colors[:, COLOR_SUPPLY_START + level - 1].tolist() == pytest.approx(
            [sum(card.color == color for card in unseen) / max(1, len(unseen)) for color in range(5)]
        )
        assert left[0][BANK_SLOT, HIGH_POINTS_START + level - 1].item() == pytest.approx(
            sum(card.points >= 3 for card in unseen) / max(1, len(unseen))
        )
        assert colors[:, COLOR_COST_START + level - 1].tolist() == pytest.approx(
            [sum(card.cost[color] for card in unseen) / (10 * max(1, len(unseen))) for color in range(5)]
        )


def test_empty_tier_has_zero_statistics_even_with_an_unknown_reservation(standard_if_available):
    cards = tuple(card for card in standard_if_available.cards if card.level == 1)[:5]
    world = WorldState.new(Catalog(cards, ()), seed=260)
    world.step(Action.RESERVE_DECK)
    obs = world.get_observation(world.active_player)
    assert obs.deck_sizes == (0, 0, 0)
    tokens, _ = encode_observation(obs, world.legal_mask(), use_domain_physics=False, color_entities=True)
    assert not tokens[BANK_SLOT, HIGH_POINTS_START:HIGH_POINTS_START + 3].any()
    assert not tokens[COLOR_START:, COLOR_SUPPLY_START:COLOR_COST_START + 3].any()


def test_color_policy_projects_permuted_subsets_and_single_color_actions():
    from engine.actions import TAKE_SETS

    head = ColorPolicy(16).eval()
    features = torch.randn(2, 5, 16)
    context = torch.randn(2, 16)
    swap = [4, 1, 2, 3, 0]
    baseline = head(features, context)
    permuted = head(features[:, swap], context)
    subsets = [TAKE_SETS.index(tuple(sorted(swap[color] for color in group))) for group in TAKE_SETS]
    torch.testing.assert_close(permuted[0], baseline[0][:, subsets])
    for actual, original in zip(permuted[1:], baseline[1:], strict=True):
        torch.testing.assert_close(actual, original[:, swap])


def test_color_search_encodes_native_leaves_with_the_root_layout(standard_if_available):
    from search.gumbel import SearchConfig, SearchRequest, gumbel_search_batch
    from search.gumbel_native import native_search_batch

    module = load_native("auto", color_entities=True)
    if module is None:
        pytest.skip("install the Rust extension with color encoding")
    torch.manual_seed(260)
    catalog = standard_if_available
    model = build_model(ModelConfig("color_attention", d_model=32, n_layers=1))
    agent = NeuralAgent(model)
    backend = NativeBackend(module, catalog)
    world = backend.world(82)
    world.step(Action.RESERVE_DECK)
    position = world.position()
    obs, mask = backend.unpack(position), world.legal_mask()
    request = SearchRequest(obs, mask, agent.decide(obs, mask), Random(29), SearchConfig(32))
    expected = gumbel_search_batch([request], agent)[0]
    native_request = replace(request, rng=Random(29))
    actual = native_search_batch(backend, [position], [native_request], agent)[0]
    assert (actual.action, actual.visits, actual.mean_depth) == (
        expected.action, expected.visits, expected.mean_depth,
    )
    assert actual.probabilities == pytest.approx(expected.probabilities, abs=1e-5)
    assert request.rng.getstate() == native_request.rng.getstate()


@pytest.mark.parametrize("preset", tuple(COLOR_PRESETS))
def test_color_onnx_matches_torch_with_variable_batch_and_legal_masks(preset, standard_if_available, tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from nn.export_onnx import export_onnx, verify_onnx

    width, layers = COLOR_PRESETS[preset]
    torch.manual_seed(218)
    model = build_model(ModelConfig("color_attention", d_model=width, n_layers=layers)).eval()
    model_size = sum(p.numel() for p in model.parameters())
    if preset == "compact":
        assert 850_000 <= model_size < 1_000_000
    else:
        assert 2_200_000 <= model_size < 2_500_000
    agent = NeuralAgent(model)
    worlds = [WorldState.new(standard_if_available, seed=seed) for seed in (76, 77, 78)]
    worlds[0].step(Action.RESERVE_DECK)
    inputs = [agent.encode(w.get_observation(w.active_player), w.legal_mask()) for w in worlds]
    tokens, masks = (torch.stack(column) for column in zip(*inputs, strict=True))
    assert tokens.shape[1] == COLOR_TOKEN_COUNT == 31
    assert tokens[:, COLOR_START:, 0].all()
    path = tmp_path / f"{preset}.onnx"
    fastpath = torch.backends.mha.get_fastpath_enabled()
    export_onnx(model, path)
    assert torch.backends.mha.get_fastpath_enabled() == fastpath
    errors = verify_onnx(model, path, ((tokens[:count], masks[:count]) for count in (1, 3)))
    assert max(errors.values()) < 1e-4
