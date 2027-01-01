"""One fixed opponent per game, with training records only for the learner."""

from collections.abc import Callable
from dataclasses import dataclass
import math
from numbers import Real

import numpy as np

from kenggo.adjudication import adjudicate, adjudicate_empirical
from kenggo.encoding import encode
from kenggo.go import Game, IllegalMove
from kenggo.rl_returns import Segment


@dataclass(frozen=True)
class Decision:
    inputs: dict[str, np.ndarray]
    action: int
    log_prob: float
    value: float


@dataclass(frozen=True)
class Rollout:
    end: Game
    decisions: tuple[Decision, ...]

    @property
    def segment(self):
        return Segment(self.end, tuple(d.value for d in self.decisions))


def value_inputs(game: Game):
    """Encode a saved learner turn. A cap keeps its empty legal mask."""
    if game.status not in ("playing", "truncated") or game.candidate_color != game.position.to_play:
        raise ValueError("Expected a live or capped learner turn")
    return encode(game, history=64)


class EpisodeError(RuntimeError):
    """Keep the failed game even if the opponent failed during the opening."""

    def __init__(self, game):
        self.game = game
        super().__init__(game.outcome.reason)


class Episode:
    """The scheduler supplies the learner color and binds one opponent per episode."""

    def __init__(self, game: Game, opponent: Callable[[Game], int], *, referee=None):
        if (game.status != "playing" or game.candidate_color not in ("B", "W")
                or game.komi_halfpoints != 13 or not callable(opponent)):
            raise ValueError("Expected a live 6.5-komi game, learner color and opponent")
        self._game = game
        self._opponent = opponent
        self._referee = referee
        self._inputs = None
        self._decisions = []
        if game.position.to_play != game.candidate_color:
            if game.moves:
                raise ValueError("Cannot resume in the middle of a learner transition")
            self._reply()

    @property
    def game(self):
        return self._game

    def _observation(self):
        if self._game.status != "playing":
            raise ValueError("No learner action is available")
        if self._inputs is None:
            self._inputs = value_inputs(self._game)
        return self._inputs

    def observe(self):
        """Return raw inputs for the policy, retaining a separate pre-move record."""
        return {name: array.copy() for name, array in self._observation().items()}

    def _play(self, action):
        side = self._game.position.to_play
        try:
            self._game = self._game.play(side, action)
        except IllegalMove as error:
            self._game = self._game.fail(f"illegal_action: {error}", responsible=side)

    def _reply(self):
        try:
            action = self._opponent(self._game)
        except Exception as error:
            self._game = self._game.fail("opponent_response_error")
            raise EpisodeError(self._game) from error
        self._play(action)

    def step(self, action: int, *, log_prob: float, value: float):
        """Play through the next learner turn or ending, without resetting."""
        inputs = self._observation()
        if (any(isinstance(x, bool) or not isinstance(x, Real) or not math.isfinite(x)
                for x in (log_prob, value)) or log_prob > 0):
            self._game = self._game.fail("invalid_learner_prediction")
            raise ValueError("Expected a finite value and nonpositive log probability")
        self._inputs = None
        self._play(action)
        if self._game.status == "invalid":
            return
        self._decisions.append(Decision(inputs, action, float(log_prob), float(value)))
        if self._game.status == "playing":
            self._reply()
        if self._game.status == "pending_adjudication":
            pending = self._game
            try:
                self._game, _ = adjudicate(pending)
                if self._game.status == "unresolved" and self._referee is not None:
                    self._game, _ = adjudicate_empirical(pending, self._referee)
            except Exception as error:
                self._game = pending.fail("adjudication_error")
                raise EpisodeError(self._game) from error

    def cut(self, *, cap: str | None = None) -> Rollout:
        """Drain this segment. An ordinary rollout cut leaves the game playable."""
        if not self._decisions and self._game.status != "invalid":
            raise ValueError("Cannot cut an empty learner segment")
        if cap is not None and self._game.status == "playing":
            self._game = self._game.truncate(cap, candidate_color=self._game.candidate_color)
        rollout = Rollout(self._game, tuple(self._decisions))
        self._decisions.clear()
        return rollout
