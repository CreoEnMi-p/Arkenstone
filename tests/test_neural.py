from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from agents.neural import NeuralAgent
from engine import Action, WorldState
from nn.encoding import PHYSICS_WIDTH, RAW_WIDTH, TOKEN_COUNT, encode_observation
from nn.models import HORIZONS, ModelConfig, build_model


@pytest.fixture(autouse=True)
def _cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(("arch", "physics"), [("mlp", False), ("entity_attention", False), ("entity_attention", True)])
def test_model_shapes_and_exact_legal_probabilities(catalog, arch, physics):
    config = ModelConfig(arch, physics, hidden=32, d_model=32, n_layers=1)
    model = build_model(config).eval()
    world = WorldState.new(catalog, seed=14)
    obs, mask = world.get_observation(0), world.legal_mask()
    tokens, legal = encode_observation(obs, mask, use_domain_physics=config.physics_enabled)
    assert tokens.shape == (TOKEN_COUNT, RAW_WIDTH + PHYSICS_WIDTH)
    assert bool(tokens[..., RAW_WIDTH:].any()) == physics
    with torch.inference_mode():
        output = model(tokens.repeat(2, 1, 1), legal.repeat(2, 1))
    assert output.logits.shape == (2, 78)
    assert output.horizon_logits.shape == (2, 2, len(HORIZONS))
    assert output.value.shape == output.score_diff.shape == (2,)
    probabilities = output.logits.softmax(dim=-1)
    assert torch.all(probabilities[:, ~legal] == 0)
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(2))
    deadlines = output.horizon_logits.sigmoid()
    assert torch.all(deadlines[..., 1:] >= deadlines[..., :-1])
    decision = NeuralAgent(model, temperature=0.7, seed=42).decide(obs, mask)
    assert mask[decision.action] and decision.entropy >= 0
    assert sum(decision.probabilities) == pytest.approx(1.0)


@pytest.mark.parametrize("physics", [False, True])
def test_market_swap_permutes_only_corresponding_policy_logits(catalog, physics):
    model = build_model(ModelConfig(use_domain_physics=physics, d_model=32, n_layers=2)).eval()
    world = WorldState.new(catalog, seed=34)
    world.players[0].bonuses[:] = [10] * 5  # Both buy and reserve slots are legal.
    obs, mask = world.get_observation(0), world.legal_mask()
    first, second = 2, 10
    world.market[first], world.market[second] = world.market[second], world.market[first]
    swapped_obs, swapped_mask = world.get_observation(0), world.legal_mask()
    # Reordering a market presentation leaves deck sizes, ownership, and bank intact.
    assert replace(swapped_obs, market=obs.market) == obs

    def forward(observation, action_mask):
        tokens, legal = encode_observation(observation, action_mask, use_domain_physics=physics)
        with torch.inference_mode():
            return model(tokens[None], legal[None])

    before, after = forward(obs, mask), forward(swapped_obs, swapped_mask)
    expected = before.logits.clone()
    for start in (Action.BUY_MARKET, Action.RESERVE_MARKET):
        positions = [start + first, start + second]
        assert all(mask[action] for action in positions)
        expected[:, positions] = before.logits[:, positions[::-1]]
    torch.testing.assert_close(after.logits, expected, atol=2e-6, rtol=2e-6)
    for left, right in zip(before[1:], after[1:]):
        torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-6)


def test_disabled_physics_does_not_run_feature_extraction(catalog, monkeypatch):
    import nn.encoding

    def unexpected_call(_):
        pytest.fail("physics was called with the ablation disabled")

    monkeypatch.setattr(nn.encoding, "extract_features", unexpected_call)
    world = WorldState.new(catalog, seed=4)
    encode_observation(world.get_observation(0), world.legal_mask(), use_domain_physics=False)
