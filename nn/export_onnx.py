"""Export a checkpoint's FP32 logits and value with a dynamic ONNX batch axis."""

import argparse
from copy import deepcopy
from pathlib import Path
from random import Random

import numpy as np
import torch

from agents.neural import NeuralAgent
from engine import ACTION_COUNT, WorldState
from engine.catalog_cli import add_catalog_args, load_catalog
from features.plans import PLANS_PER_PLAYER

from .checkpoints import load_checkpoint
from .encoding import PHYSICS_WIDTH, RAW_WIDTH
from .models import ActorCritic


class _PolicyValue(torch.nn.Module):
    def __init__(self, model: ActorCritic) -> None:
        super().__init__()
        self.model = model

    def forward(self, tokens, legal_mask):
        result = self.model(tokens, legal_mask)
        return result.logits, result.value


def export_onnx(model: ActorCritic, destination: Path) -> None:
    config = model.config
    count = config.entity_rows + (2 * PLANS_PER_PLAYER if config.plan is not None else 0)
    tokens = torch.zeros((1, count, RAW_WIDTH + PHYSICS_WIDTH), dtype=torch.float32)
    tokens[:, :config.entity_rows, 0] = 1
    mask = torch.ones((1, ACTION_COUNT), dtype=torch.bool)
    wrapper = _PolicyValue(deepcopy(model).cpu().float().eval()).eval()
    names = ("tokens", "legal_mask", "logits", "value")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        torch.backends.mha.set_fastpath_enabled(False)
        with torch.inference_mode():
            torch.onnx.export(wrapper, (tokens, mask), destination, opset_version=17, dynamo=False,
                              input_names=names[:2], output_names=names[2:],
                              dynamic_axes={name: {0: "batch"} for name in names})
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)

    import onnx

    graph = onnx.load(destination)
    onnx.helper.set_model_props(graph, {"arkenstone.physics": str(config.physics_enabled).lower()})
    onnx.save(graph, destination)


def quantize_onnx(source, destination, batches):
    """Calibrate static INT8 QDQ for learned MatMuls with fixed weights."""
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    graph = onnx.load(source)
    constants = {value.name for value in graph.graph.initializer}
    nodes = [node.name for node in graph.graph.node
             if node.op_type == "MatMul" and node.input[1] in constants]
    if not nodes:
        raise ValueError("the exported model has no fixed-weight MatMul to quantize")

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.batches = [{"tokens": tokens.numpy(), "legal_mask": masks.numpy()} for tokens, masks in batches]
            self.rewind()

        def get_next(self):
            return next(self.iterator, None)

        def rewind(self):
            self.iterator = iter(self.batches)

    destination.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(source, destination, Reader(), quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8, per_channel=True, nodes_to_quantize=nodes)


@torch.inference_mode()
def verify_onnx(model: ActorCritic, path: Path, batches) -> dict[str, float]:
    import onnx
    import onnxruntime as ort

    model = deepcopy(model).cpu().float().eval()
    graph = onnx.load(path)
    onnx.checker.check_model(graph)
    if any(node.domain not in ("", "ai.onnx") for node in graph.graph.node):
        raise ValueError("expected standard ONNX operators")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    if [output.name for output in session.get_outputs()] != ["logits", "value"]:
        raise ValueError("expected only logits and value outputs")
    errors = {"logits": 0.0, "value": 0.0}
    for tokens, mask in batches:
        mask = mask.cpu()
        tokens = tokens.cpu().float()
        expected = model(tokens, mask)
        allowed = mask.numpy()
        logits, value = session.run(None, {"tokens": tokens.numpy(), "legal_mask": allowed})
        if logits.shape != tuple(expected.logits.shape) or value.shape != tuple(expected.value.shape):
            raise ValueError("ONNX output shapes differ from the PyTorch prediction")
        np.testing.assert_array_equal(np.isneginf(logits), ~allowed)
        np.testing.assert_array_equal(logits.argmax(-1), expected.logits.numpy().argmax(-1))
        for name, actual, target in (("logits", logits[allowed], expected.logits.numpy()[allowed]),
                                     ("value", value, expected.value.numpy())):
            error = float(np.max(np.abs(actual - target)))
            if not np.isfinite(error) or error >= 1e-4:
                raise ValueError(f"ONNX {name} maximum absolute error {error} exceeds tolerance")
            errors[name] = max(errors[name], error)
    return errors


def _positions(agent, catalog, seed, counts=(1, 3, 8)):
    rng = Random(seed)
    world = WorldState.new(catalog, seed=rng.getrandbits(64))
    for count in counts:
        rows = []
        for _ in range(count):
            if world.winners is not None:
                world = WorldState.new(catalog, seed=rng.getrandbits(64))
            mask = world.legal_mask()
            rows.append(agent.encode(world.get_observation(world.active_player), mask))
            world.step(rng.choice(tuple(mask.actions())))
        tokens, masks = zip(*rows, strict=True)
        yield torch.stack(tokens), torch.stack(masks)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_catalog_args(parser)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--verify", action="store_true", help="Check CPU inference on reachable positions")
    parser.add_argument("--int8", type=Path, help="Write a separate statically calibrated INT8 model")
    parser.add_argument("--seed", type=int, default=26091)
    args = parser.parse_args(argv)
    model, _ = load_checkpoint(args.checkpoint)
    if args.verify or args.int8 is not None:
        catalog, _ = load_catalog(args, parser)
        torch.set_num_threads(1)
    export_onnx(model, args.output)
    if args.int8 is not None:
        if args.int8.resolve() == args.output.resolve():
            parser.error("--int8 requires a separate destination")
        quantize_onnx(args.output, args.int8, _positions(NeuralAgent(model), catalog, args.seed, (16,) * 16))
    if args.verify:
        print(verify_onnx(model, args.output, _positions(NeuralAgent(model), catalog, args.seed)))


if __name__ == "__main__":
    main()
