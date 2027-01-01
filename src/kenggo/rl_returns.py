"""Terminal rewards and undiscounted GAE for the fixed-opponent Go pilot."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import math
from numbers import Real
from typing import Literal

from kenggo.go import Game, require_valid_batch


@dataclass(frozen=True)
class Segment:
    """A single game's final collected state and preceding learner values in time order."""

    end: Game
    values: tuple[float, ...]


@dataclass(frozen=True)
class Targets:
    advantages: tuple[float, ...]
    value_targets: tuple[float, ...]


def _finite(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return float(value)


def log_margin(points: float) -> float:
    """Scale signed points, with diminishing increments and unit reward at +100."""
    points = _finite(points)
    return math.copysign(math.log1p(abs(points) / 5) / math.log1p(100 / 5), points)


def _gae(values, final_target, gae_lambda):
    # Compute lambda returns first so an inaccurate critic cannot cancel the payoff at lambda=1.
    target = final_target
    returns = []
    for value in reversed(values):
        returns.append(target)
        target = (1 - gae_lambda) * value + gae_lambda * target
    returns.reverse()
    advantages = tuple(_finite(t - v) for t, v in zip(returns, values, strict=True))
    return Targets(advantages, tuple(returns))


def batch_targets(segments: Sequence[Segment], *, reward: Literal["win_loss", "log_margin"],
                  gae_lambda: float = .95, value_at: Callable[[Game], float] | None = None) -> tuple[Targets, ...]:
    """Compute one target per B decision. value_at reads the frozen critic at a cut or cap."""
    gae_lambda = _finite(gae_lambda)
    if not 0 <= gae_lambda <= 1 or reward not in ("win_loss", "log_margin"):
        raise ValueError("Invalid GAE lambda or reward mode")

    boundaries = require_valid_batch(s.end.boundary(s.end.candidate_color) for s in segments)
    prepared = []
    for segment, boundary in zip(segments, boundaries, strict=True):
        game = segment.end
        values = tuple(map(_finite, segment.values))
        if not 0 < len(values) <= sum(move.color == game.candidate_color for move in game.moves):
            raise ValueError("Expected one or more learner decisions from a single game")
        target = boundary.reward
        if boundary.terminated and reward == "log_margin":
            halfpoints = game.outcome.white_minus_black_halfpoints
            if halfpoints is None:
                raise ValueError("A score reward requires a final margin")
            target = log_margin(halfpoints / 2 if game.candidate_color == "W" else -halfpoints / 2)
        prepared.append((values, target, boundary.bootstrap))

    result = []
    for values, target, bootstrap in prepared:
        if bootstrap is not None:
            if value_at is None:
                raise ValueError("Missing final learner value at a rollout cut or cap")
            target = _finite(value_at(bootstrap))
        result.append(_gae(values, target, gae_lambda))
    return tuple(result)
