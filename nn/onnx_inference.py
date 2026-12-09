"""CPU inference for the standard two-output ONNX export."""

from collections import Counter
from random import Random
from types import SimpleNamespace

import numpy as np
import torch

from .encoding import COLOR_TOKEN_COUNT, PHYSICS_WIDTH, RAW_WIDTH, TOKEN_COUNT, encode_observation


class OnnxCpuEvaluator:
    independent_batches = False
    profile = None

    def __init__(self, path, *, threads=1, physics=None):
        import onnxruntime as ort

        settings = ort.SessionOptions()
        settings.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])
        inputs = self.session.get_inputs()
        if [entry.name for entry in inputs] != ["tokens", "legal_mask"] or [
            entry.name for entry in self.session.get_outputs()
        ] != ["logits", "value"]:
            raise ValueError("expected the standard two-output Arkenstone ONNX model")
        shape = inputs[0].shape
        if len(shape) != 3 or shape[1] not in (TOKEN_COUNT, COLOR_TOKEN_COUNT) or shape[2] != RAW_WIDTH + PHYSICS_WIDTH:
            raise ValueError("ONNX model has an unsupported entity layout")
        metadata = self.session.get_modelmeta().custom_metadata_map
        if physics is None:
            physics = metadata.get("arkenstone.physics", "true") == "true"
        self.config = SimpleNamespace(color_entities=shape[1] == COLOR_TOKEN_COUNT, physics_enabled=physics)

    def refresh_weights(self):
        pass

    @staticmethod
    def batch_width(count):
        return count

    def predict(self, tokens, masks):
        return tuple(self.session.run(["logits", "value"], {
            "tokens": np.ascontiguousarray(tokens, dtype=np.float32),
            "legal_mask": np.ascontiguousarray(masks, dtype=np.bool_),
        }))

    def launch(self, tokens, masks, *, lane=0):
        result = self.predict(tokens, masks)
        return SimpleNamespace(result=lambda: result)


class OnnxAgent:
    """Use ONNX for both the root policy and optional native Gumbel leaves."""

    def __init__(self, evaluator, *, seed, search, endgame, wave_samples=1, dominant_stop=False):
        self.evaluator = evaluator
        self.model = SimpleNamespace(config=evaluator.config)
        self.rng = Random(seed)
        self.search = search
        self.endgame = endgame and not (search is not None and search.endgame_solver)
        self.reuse = None
        if search is not None and search.tree_reuse:
            from search.gumbel_native import ReuseSession

            self.reuse = ReuseSession()
        self.wave_samples = wave_samples
        self.dominant_stop = dominant_stop
        self.telemetry: Counter[str] = Counter()

    def _record_endgame(self, reason):
        self.telemetry.update(("endgame", "system2"))
        if reason is not None:
            self.telemetry.update(("endgame_override", f"tactic:{reason}"))

    def select_action(self, obs, mask):
        from search.endgame import solve_endgame

        if self.search is not None:
            raise ValueError("ONNX Gumbel search requires --backend rust")
        self.telemetry["decisions"] += 1
        if mask.bits.bit_count() == 1:
            return next(mask.actions())
        if self.endgame:
            tactic = solve_endgame(obs, mask)
            self._record_endgame(tactic.reason if tactic is not None else None)
            if tactic is not None:
                return tactic.action
        config = self.evaluator.config
        tokens, masks = encode_observation(obs, mask, use_domain_physics=config.physics_enabled,
                                           color_entities=config.color_entities)
        logits, _ = self.evaluator.predict(tokens[None], masks[None])
        return int(logits[0].argmax())

    def select_native(self, backend, position, mask, telemetry, **schedule):
        from agents.neural import NeuralDecision
        from search.gumbel_native import NativeSearchRequest, native_search_batch

        self.telemetry["decisions"] += 1
        if mask.bits.bit_count() == 1:
            return next(mask.actions())
        if self.endgame:
            tactic = position.solve_endgame(mask.bits)
            self._record_endgame(tactic[1] if tactic is not None else None)
            if tactic is not None:
                return tactic[0]
        config = self.evaluator.config
        tokens, masks = backend.encode([position], [mask], config.physics_enabled, color_entities=config.color_entities)
        logits, values = self.evaluator.predict(tokens, masks)
        action = int(logits[0].argmax())
        if self.search is None:
            return action
        probabilities = tuple(torch.from_numpy(logits[0]).softmax(dim=0).tolist())
        decision = NeuralDecision(action, probabilities, 0.0, float(values[0]), (), 0.0)
        rng = schedule.pop("search_rng")
        request = NativeSearchRequest(mask, decision, self.rng, self.search, rng, self.reuse)
        result = native_search_batch(backend, [position], [request], self, telemetry,
                                     evaluator=self.evaluator, **schedule)[0]
        if result.solver_attempted:
            self._record_endgame(result.tactic)
        if result.tactic is not None:
            return result.action
        if self.reuse is not None:
            self.telemetry.update(tree_reuse_searches=1, tree_reuse_hits=result.tree_reuse_hit)
        if not self.endgame and not result.solver_attempted:
            self.telemetry["system2"] += 1
        self.telemetry.update(("gumbel", "gate:always"))
        simulations = sum(result.visits)
        self.telemetry["search_simulations"] += simulations
        self.telemetry["search_depth_sum"] += result.mean_depth * simulations
        self.telemetry["max_search_depth"] = max(self.telemetry["max_search_depth"], result.max_depth)
        return result.action
