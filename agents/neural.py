"""Neural inference for a single legal micro-step."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import torch

from engine import ActorObservation, LegalMask
from nn.checkpoints import load_checkpoint
from nn.encoding import encode_observation
from nn.models import ActorCritic, Prediction


@dataclass(frozen=True)
class NeuralDecision:
    action: int
    probabilities: tuple[float, ...]
    entropy: float
    value: float
    horizon_probabilities: tuple[tuple[float, ...], ...]
    score_diff: float


class NeuralAgent:
    def __init__(self, model: ActorCritic, *, temperature: float = 0.0, seed: int = 0, amp: bool = False) -> None:
        if temperature < 0 or not isfinite(temperature):
            raise ValueError("temperature must be finite and nonnegative")
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.temperature = temperature
        self.amp = amp
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

    @classmethod
    def from_checkpoint(cls, path: str | Path, *, device: str = "cpu", **kwargs) -> "NeuralAgent":
        model, _ = load_checkpoint(path, device)
        return cls(model, **kwargs)

    def encode(self, obs: ActorObservation, legal_mask: LegalMask) -> tuple[torch.Tensor, torch.Tensor]:
        return encode_observation(obs, legal_mask, use_domain_physics=self.model.config.physics_enabled,
                                  plan=self.model.config.plan, color_entities=self.model.config.color_entities)

    @torch.inference_mode()
    def predict(self, tokens: torch.Tensor, mask: torch.Tensor) -> Prediction:
        return self.predict_batch(tokens.unsqueeze(0), mask.unsqueeze(0))

    @torch.inference_mode()
    def predict_batch(self, tokens: torch.Tensor, masks: torch.Tensor) -> Prediction:
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            return self.model(tokens.to(self.device), masks.to(self.device))

    @torch.inference_mode()
    def predict_observations(self, observations: list[tuple[ActorObservation, LegalMask]]) -> Prediction:
        tokens, masks = zip(*(self.encode(obs, mask) for obs, mask in observations))
        return self.predict_batch(torch.stack(tokens), torch.stack(masks))

    def _distribution(self, logits: torch.Tensor) -> torch.distributions.Categorical:
        scaled = logits if self.temperature == 0 else (logits - logits.max()) / self.temperature
        return torch.distributions.Categorical(logits=scaled, validate_args=False)

    def _action(self, dist: torch.distributions.Categorical) -> torch.Tensor:
        if self.temperature == 0:
            return dist.logits.argmax(dim=-1)
        return torch.multinomial(dist.probs, 1, generator=self.generator).squeeze(-1)

    @torch.inference_mode()
    def select_action(self, obs: ActorObservation, legal_mask: LegalMask) -> int:
        prediction = self.predict(*self.encode(obs, legal_mask))
        if self.temperature == 0:
            return prediction.logits.argmax(dim=-1).item()
        return self._action(self._distribution(prediction.logits)).item()

    @torch.inference_mode()
    def decide(self, obs: ActorObservation, legal_mask: LegalMask) -> NeuralDecision:
        """Return policy statistics. Greedy selection reports the unscaled distribution."""
        return self.describe(self.predict(*self.encode(obs, legal_mask)), obs.rules.target_points)

    @torch.inference_mode()
    def describe(self, prediction: Prediction, target_points: int) -> NeuralDecision:
        """Interpret a single row, optionally sliced from a batched prediction."""
        dist = self._distribution(prediction.logits)
        return NeuralDecision(
            self._action(dist).item(), tuple(dist.probs[0].tolist()), dist.entropy().item(), prediction.value.item(),
            tuple(tuple(row) for row in prediction.horizon_logits[0].sigmoid().tolist()),
            prediction.score_diff.item() * target_points,
        )

    @torch.inference_mode()
    def sample_for_training(self, tokens: torch.Tensor, mask: torch.Tensor) -> tuple[int, float, float]:
        if self.temperature != 1.0:
            raise ValueError("PPO sampling requires an untempered policy")
        prediction = self.predict(tokens, mask)
        distribution = self._distribution(prediction.logits)
        action = self._action(distribution)
        return action.item(), distribution.log_prob(action).item(), prediction.value.item()
