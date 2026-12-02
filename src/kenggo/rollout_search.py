"""Short policy-guided Go trees with scored leaves and a best-mean root choice."""

from contextlib import ExitStack
from dataclasses import asdict, dataclass
import math
import random

import torch

from kenggo.adjudication import adjudicate
from kenggo.checkpoints import file_hash
from kenggo.encoding import Context, RANKS, encode
from kenggo.go import Game, PASS, digest
from kenggo.katago_referee import RULES, RefereeError, _Budget, _coordinate
from kenggo.learned_agent import LearnedArtifacts, LearnedPolicy, learned_agent_profile, POLICY as RAW_POLICY
from kenggo.matches import AgentProfile, Decision, InfrastructureError


POLICY = "learned_score_rollout_v1"


@dataclass(frozen=True)
class SearchBudget:
    simulations: int
    width: int = 3
    depth: int = 3
    exploration_points: float = 12.0

    def __post_init__(self):
        if (type(self.width) is not int or not 1 <= self.width <= PASS + 1
                or type(self.depth) is not int or not 1 <= self.depth <= 32
                or type(self.simulations) is not int or not 0 <= self.simulations <= 1024
                or 0 < self.simulations < self.width
                or type(self.exploration_points) not in (int, float)
                or not math.isfinite(self.exploration_points) or not 0 <= self.exploration_points <= 1000):
            raise ValueError("Use finite search limits and enough simulations to visit each root candidate")


def decision_rng(seed, game):
    if type(seed) is not int or seed < 0:
        raise ValueError("A nonnegative integer decision seed is required")
    return random.Random(digest([POLICY, seed, game.snapshot]))


class RankedPolicy:
    def __init__(self, client, rank):
        model = client.artifacts.model_config
        if not (model.target_rank_only and model.rank_conditioned and model.history == 16
                and model.history_input == 64 and rank in RANKS):
            raise ValueError("Short rollouts require a supported mover rank and the target-only history-16 model")
        self.client = client
        self.rank = rank

    def __call__(self, game):
        # Both simulated players use the selected rank. Each prediction sees only its mover's rank.
        context = (Context(black_rank=self.rank) if game.position.to_play == "B"
                   else Context(white_rank=self.rank))
        row = encode(game, context, history=self.client.artifacts.model_config.history_input)
        tensors = {key: torch.from_numpy(value[None]) for key, value in row.items()}
        logits, _ = self.client.predict_raw_batch(tensors)
        return logits[0].double().softmax(dim=0).tolist()


class OneVisitScorer:
    """Read the pinned ordinary network's root score lead in White's view."""

    def __init__(self, referee):
        self.referee = referee
        self.sequence = 0

    def __call__(self, game):
        if not isinstance(game, Game):
            raise ValueError("Score estimation requires a full-history Go game")
        initial = game.positions[0]
        if (game.status not in ("playing", "truncated") or game.komi_halfpoints != 13
                or initial.captured_black or initial.captured_white):
            raise ValueError("Score estimation requires a 6.5-komi prefix without starting prisoners")
        self.sequence += 1
        request = {"id": f"{game.snapshot}:{self.sequence}", "boardXSize": 19, "boardYSize": 19,
                   "initialStones": [[c, _coordinate(i)] for i, c in enumerate(initial.board) if c != "."],
                   "initialPlayer": initial.to_play, "moves": [[m.color, _coordinate(m.action)] for m in game.moves],
                   "komi": 6.5, "rules": RULES, "maxVisits": 1}
        limits = dict(self.referee.settings["limits"], nodes=1)
        limits["cpu_seconds"] = min(limits["cpu_seconds"], 8)
        limits["wall_seconds"] = min(limits["wall_seconds"], 15)
        budget = _Budget(limits, self.referee._cpu)
        answer = self.referee._call("analysis", request, budget, {"calls": []}, 1)
        root = answer.get("rootInfo")
        if (answer.get("id") != request["id"] or type(answer.get("turnNumber")) is not int
                or answer["turnNumber"] != len(game.moves) or answer.get("isDuringSearch") is not False
                or any(k in answer for k in ("error", "warning", "warnings")) or not isinstance(root, dict)
                or root.get("currentPlayer") != game.position.to_play or type(root.get("visits")) is not int
                or root["visits"] != 1 or type(root.get("scoreLead")) not in (int, float)
                or not math.isfinite(root["scoreLead"]) or abs(root["scoreLead"]) > 100_000):
            raise RefereeError("Invalid one-visit root score or position identity")
        return float(root["scoreLead"])


@dataclass
class _Edge:
    action: int
    prior: float
    visits: int = 0
    total: float = 0.0

    @property
    def mean(self):
        return self.total / self.visits


def _select(edges, exploration):
    for edge in edges:
        if not edge.visits:
            return edge
    scale = exploration * math.sqrt(sum(e.visits for e in edges)) / math.fsum(e.prior for e in edges)
    return max(edges, key=lambda e: e.mean + scale * e.prior / (1 + e.visits))


def search_move(game, policy, scorer, config, rng):
    """Return a legal decision and its sampled continuations, starting a fresh tree."""
    if not isinstance(game, Game) or game.status != "playing" or not isinstance(config, SearchBudget):
        raise ValueError("Search requires a playable game and an explicit SearchBudget")
    if not isinstance(rng, random.Random):
        raise TypeError("Each decision needs a private random.Random")
    states, predictions, scores = {(): game}, {}, {}
    judged = {}

    def probabilities(path):
        if path not in predictions:
            weights = tuple(float(p) for p in policy(states[path]))
            if (len(weights) != PASS + 1 or any(not math.isfinite(p) or p < 0 for p in weights)
                    or not math.isclose(math.fsum(weights), 1, abs_tol=1e-6, rel_tol=0)):
                raise ValueError("A rollout policy must return normalized legal action probabilities")
            # RankedPolicy's masked network enforces legality during encoding and inference.
            if not isinstance(policy, RankedPolicy) and any(
                    p and not legal for p, legal in zip(weights, states[path].legal_mask())):
                raise ValueError("Rollout policy assigned probability to an illegal action")
            predictions[path] = weights
        return predictions[path]

    def shortlist(path):
        prior = probabilities(path)
        actions = sorted((a for a, p in enumerate(prior) if p > 0), key=lambda a: (-prior[a], a))
        return [_Edge(a, prior[a]) for a in actions[:config.width]]

    def step(path, action):
        next_path = path + (action,)
        if next_path not in states:
            state = states[path]
            states[next_path] = state.play(state.position.to_play, action)
        return next_path

    def estimate(path):
        if path not in scores:
            value = float(scorer(states[path]))
            if not math.isfinite(value):
                raise ValueError("A leaf estimate must be finite")
            scores[path] = value
        return scores[path]

    def evaluate(path):
        state = states[path]
        if state.status == "pending_adjudication":
            if path not in judged:
                _, verdict = adjudicate(state)
                judged[path] = verdict.white_minus_black_halfpoints
            halfpoints = judged[path]
            if halfpoints is not None:
                return halfpoints / 2, "exact"
            # The engine does not analyze a completed two-pass prefix. Keep this proxy explicit.
            return estimate(path[:-1]), "prepass_estimate"
        if state.status == "truncated":
            return estimate(path), "truncation_estimate"
        return estimate(path), "one_visit"

    tree = {(): shortlist(())}
    trajectories = []
    for _ in range(config.simulations):
        path, visited = (), []
        while len(path) < config.depth and states[path].status == "playing":
            edges = tree.get(path)
            if edges is None:
                tree[path] = shortlist(path)
                break
            edge = _select(edges, config.exploration_points)
            visited.append((states[path].position.to_play, edge))
            path = step(path, edge.action)
        tree_plies = len(path)
        while len(path) < config.depth and states[path].status == "playing":
            action = rng.choices(range(PASS + 1), weights=probabilities(path), k=1)[0]
            path = step(path, action)
        white, kind = evaluate(path)
        for mover, edge in visited:
            edge.total += white if mover == "W" else -white
            edge.visits += 1
        trajectories.append({"actions": list(path), "tree_plies": tree_plies, "white_score": white, "kind": kind})

    root = tree[()]
    chosen = max(root, key=lambda e: (e.mean, e.prior, -e.action)) if trajectories else root[0]
    candidates = [{"action": e.action, "prior": e.prior, "visits": e.visits,
                   "mean_score": e.mean if e.visits else None} for e in root]
    return chosen.action, {
        "simulations": config.simulations, "depth": config.depth, "candidates": candidates,
        "prior_mass": math.fsum(e.prior for e in root), "policy_calls": len(predictions),
        "score_queries": len(scores), "exact_leaves": sum(t["kind"] == "exact" for t in trajectories),
        "prepass_estimates": sum(t["kind"] == "prepass_estimate" for t in trajectories),
        "truncated_estimates": sum(t["kind"] == "truncation_estimate" for t in trajectories),
        "trajectories": trajectories}


def search_profile(base_raw_profile, search, referee_sha256):
    base = base_raw_profile.data
    if (base.get("policy") != RAW_POLICY or base["panel"] != "candidate"
            or base["model"].get("target_rank_only") is not True or base["history"] != 16
            or base["model"].get("history_input") != 64 or base.get("conditioning_rank") not in RANKS
            or not isinstance(search, SearchBudget)):
        raise ValueError("Use a target-rank history-16 raw candidate as the search base")
    return AgentProfile.from_dict({**base, "policy": POLICY, "search": asdict(search),
        "pins": {**base["pins"], "scorer": referee_sha256, "search_implementation": file_hash(__file__)},
        "sampling": "highest_mean_root_score" if search.simulations else "legal_policy_argmax",
        "pass": "searched_with_other_root_candidates" if search.simulations else "policy_argmax",
        "value_view": "white_score_lead_to_root_mover" if search.simulations else "none"})


class _SearchAgent:
    def __init__(self, policy, referee, config, seed):
        self.policy, self.referee, self.config, self.seed = policy, referee, config, seed
        self.scorer = OneVisitScorer(referee) if referee is not None else None

    def choose(self, game):
        try:
            action, trace = search_move(game, self.policy, self.scorer, self.config, decision_rng(self.seed, game))
        except Exception as error:
            raise InfrastructureError(f"Rollout decision failed: {error}") from error
        return Decision(action, trace["policy_calls"], 0.0, search=trace)

    def close(self):
        try:
            if self.referee is not None:
                self.referee.close()
        finally:
            self.policy.client.close()


@dataclass(frozen=True)
class SearchMatchFactory:
    artifacts: LearnedArtifacts
    source_revision: str
    referee_factory: object

    def __call__(self, profile, seed):
        try:
            config = SearchBudget(**profile["search"])
            rank = profile["conditioning_rank"]
            base = learned_agent_profile(profile["id"], self.artifacts, rank, source_revision=self.source_revision,
                                         panel=profile["panel"])
            expected = search_profile(base, config, self.referee_factory.profile_sha256)
            if profile != expected.data or type(seed) is not int or seed < 0:
                raise ValueError("Search candidate or seed differs from its pinned profile")
            with ExitStack() as cleanup:
                client = LearnedPolicy.load(self.artifacts)
                cleanup.callback(client.close)
                policy = RankedPolicy(client, rank)
                referee = None
                if config.simulations:
                    referee = self.referee_factory()
                    cleanup.callback(referee.close)
                    if referee.profile.sha256 != self.referee_factory.profile_sha256:
                        raise ValueError("Leaf scorer differs from its frozen profile")
                agent = _SearchAgent(policy, referee, config, seed)
                cleanup.pop_all()
                return agent
        except Exception as error:
            raise InfrastructureError(str(error)) from error
