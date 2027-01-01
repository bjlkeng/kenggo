"""Masked action sampling and clipped PPO for learner-only Go decisions."""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import torch

from kenggo.encoding import INPUT_KEYS
from kenggo.go import PASS
from kenggo.rl_returns import batch_targets
from kenggo.rl_rollout import Rollout, value_inputs


@dataclass(frozen=True)
class TrainingBatch:
    inputs: dict[str, torch.Tensor]
    actions: torch.Tensor
    old_log_probs: torch.Tensor
    advantages: torch.Tensor
    value_targets: torch.Tensor


def prepare_batch(rollouts: Sequence[Rollout], *, reward, gae_lambda=.95, critic=None):
    """Run GAE before flattening. The optional frozen critic reads raw value-only inputs."""
    targets = batch_targets([row.segment for row in rollouts], reward=reward, gae_lambda=gae_lambda,
                            value_at=None if critic is None else lambda game: critic(value_inputs(game)))
    decisions = [d for row in rollouts for d in row.decisions]
    inputs = {key: torch.from_numpy(np.stack([d.inputs[key] for d in decisions])) for key in INPUT_KEYS}
    actions = torch.tensor([d.action for d in decisions], dtype=torch.long)
    old_log_probs = torch.tensor([d.log_prob for d in decisions], dtype=torch.float32)
    advantages = torch.tensor([a for row in targets for a in row.advantages], dtype=torch.float32)
    returns = torch.tensor([v for row in targets for v in row.value_targets], dtype=torch.float32)
    # Normalize once across all decisions, before shuffling or dividing into minibatches.
    std, mean = torch.std_mean(advantages, correction=0)
    advantages = (advantages - mean) / std.clamp_min(1e-8)
    if not all(torch.isfinite(v).all() for v in (advantages, returns, old_log_probs)):
        raise ValueError("Nonfinite PPO training data")
    return TrainingBatch(inputs, actions, old_log_probs, advantages, returns)


def _log_probs(logits, legal):
    if (logits.ndim != 2 or logits.shape[0] == 0 or logits.shape[1] != PASS + 1
            or logits.dtype not in (torch.float32, torch.float64) or legal.dtype != torch.bool
            or legal.shape != logits.shape or legal.device != logits.device or not legal[:, PASS].all()):
        raise ValueError("Expected one legal mask including pass per playable position")
    result = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), dim=1)
    if not torch.isfinite(result[legal]).all():
        raise ValueError("Nonfinite legal log probability")
    return result


def _selected(log_probs, legal, actions):
    if (actions.shape != legal.shape[:1] or actions.device != legal.device or actions.dtype != torch.long
            or (actions < 0).any() or (actions > PASS).any() or not legal.gather(1, actions[:, None]).all()):
        raise ValueError("Expected one legal learner action per position")
    return log_probs.gather(1, actions[:, None]).squeeze(1)


@torch.no_grad()
def sample_actions(logits, legal, *, generator):
    """Sample at temperature one with the learner's own random stream."""
    log_probs = _log_probs(logits, legal)
    actions = torch.multinomial(log_probs.exp(), 1, generator=generator).squeeze(1)
    return actions, _selected(log_probs, legal, actions)


@torch.no_grad()
def verify_actions(logits, legal, *, stored_legal, actions, old_log_probs):
    """Check the entire collection under the frozen policy before the first update."""
    if stored_legal.dtype != torch.bool or not torch.equal(legal, stored_legal):
        raise ValueError("Legal mask changed after collection")
    actual = _selected(_log_probs(logits, legal), legal, actions)
    if (old_log_probs.shape != actual.shape or old_log_probs.dtype not in (torch.float32, torch.float64)
            or old_log_probs.device != actual.device or (old_log_probs > 0).any()
            or not torch.allclose(actual.to(old_log_probs.dtype), old_log_probs, rtol=0, atol=1e-5)):
        raise ValueError("Stored action log probabilities disagree with the frozen policy")


@dataclass(frozen=True)
class PPOLoss:
    total: torch.Tensor
    policy: torch.Tensor
    value: torch.Tensor
    entropy: torch.Tensor
    approx_kl: torch.Tensor
    clip_fraction: torch.Tensor


def ppo_loss(logits, values, *, legal, actions, old_log_probs, advantages, value_targets,
             clip=.2, entropy_weight=.01, value_weight=.5) -> PPOLoss:
    """Minimize the clipped surrogate plus weighted critic MSE minus legal entropy."""
    if (not 0 < clip < 1 or any(not math.isfinite(x) or x < 0 for x in (entropy_weight, value_weight))):
        raise ValueError("Invalid PPO clipping or loss weights")
    log_probs = _log_probs(logits, legal)
    selected = _selected(log_probs, legal, actions)
    for vector in (values, old_log_probs, advantages, value_targets):
        if (vector.shape != selected.shape or vector.device != logits.device
                or not vector.is_floating_point() or not torch.isfinite(vector).all()):
            raise ValueError("Expected finite vectors aligned to learner decisions")
    if (old_log_probs > 0).any():
        raise ValueError("Stored log probabilities must be nonpositive")

    log_ratio = selected - old_log_probs.detach()
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip, 1 + clip)
    advantage = advantages.detach()
    policy = -torch.minimum(ratio * advantage, clipped * advantage).mean()
    value = (values - value_targets.detach()).square().mean()
    entropy = -(log_probs.exp() * log_probs.masked_fill(~legal, 0)).sum(dim=1).mean()
    total = policy + value_weight * value - entropy_weight * entropy
    with torch.no_grad():
        approx_kl = (log_ratio.expm1() - log_ratio).mean()
        clip_fraction = (ratio != clipped).float().mean()
    if not torch.isfinite(total) or not torch.isfinite(approx_kl):
        raise ValueError("Nonfinite PPO loss or probability ratio")
    return PPOLoss(total, policy, value, entropy, approx_kl, clip_fraction)
