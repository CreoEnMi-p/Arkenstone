from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from nn.models import ModelConfig, build_model
from nn.native_inference import NativeEvaluator
import engine.native as native_engine


@pytest.mark.parametrize("norm", [
    torch.nn.BatchNorm1d(4), torch.nn.SyncBatchNorm(4), torch.nn.LazyBatchNorm1d(),
])
def test_batchnorm_variants_use_eager_even_for_a_supported_model(norm):
    model = build_model(ModelConfig("mlp", hidden=8)).eval()
    agent = SimpleNamespace(model=model, device=torch.device("cuda"), amp=True, predict_batch=model)
    assert NativeEvaluator(agent).use_graph
    model.unused_norm = norm.eval()
    evaluator = NativeEvaluator(agent)
    assert not evaluator.use_graph and not evaluator.independent_batches
    from engine import ACTION_COUNT
    from nn.encoding import TOKEN_COUNT, RAW_WIDTH, PHYSICS_WIDTH

    tokens = torch.zeros((3, TOKEN_COUNT, RAW_WIDTH + PHYSICS_WIDTH))
    masks = torch.ones((3, ACTION_COUNT), dtype=torch.bool)
    expected = model(tokens, masks)
    actual = evaluator.predict_root(tokens, masks)
    for head, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(head, reference)


def test_auto_falls_back_when_an_older_native_wheel_is_installed(monkeypatch):
    monkeypatch.setattr(native_engine, "import_module", lambda name: SimpleNamespace(API_VERSION=1))
    assert native_engine.load_native("auto") is None
    with pytest.raises(RuntimeError, match="out of date"):
        native_engine.load_native("rust")


def test_api_three_legacy_wheel_still_serves_legacy_models(monkeypatch):
    module = SimpleNamespace(API_VERSION=3)
    monkeypatch.setattr(native_engine, "import_module", lambda name: module)
    assert native_engine.load_native("rust") is module
    assert native_engine.load_native("auto", color_entities=True) is None
    with pytest.raises(RuntimeError, match="0.3.1"):
        native_engine.load_native("rust", color_entities=True)
