"""Evidence contracts for short, score-guided search against a fixed Human SL profile."""

from collections import defaultdict
from dataclasses import asdict
import math

from kenggo.adjudication import adjudicate
from kenggo.go import PASS
from kenggo.katago_human import ENGINE_CONTEXT, POLICY as HUMAN_POLICY
from kenggo.learned_agent import POLICY as RAW_POLICY
from kenggo.rollout_search import POLICY, SearchBudget


def validate_panel(schedule):
    candidates, opponents = schedule["arm_profiles"], schedule["profiles"]
    arms = {p["id"]: p for p in candidates}
    if (schedule["purpose"] != "validation" or schedule["control_arm"] not in ("raw", "greedy")
            or len(opponents) != 1 or "raw" not in arms or "greedy" not in arms or len(arms) < 4):
        raise ValueError("The budget panel needs raw, greedy and multiple searches against one validation opponent")
    human, raw = opponents[0], arms["raw"]
    if (human["family"] != "katago_human" or human["policy"] != HUMAN_POLICY
            or human["conditioning_rank"] != "12k" or human["engine_context"] != ENGINE_CONTEXT
            or human["sampling"] != "humanPolicy_temperature_1" or human["pass"] != "raw_humanPolicy"
            or human["resignation"] != "never" or human["human_rank"] is not None
            or raw["family"] != "learned_population" or raw["policy"] != RAW_POLICY
            or raw["panel"] != "candidate" or raw["history"] != 16 or raw["legality_history"] != "full"
            or raw["model"].get("target_rank_only") is not True or raw["model"].get("history_input") != 64
            or raw["conditioning_rank"] != "12k" or raw["sampling"] != "legal_policy_temperature_1"
            or raw["pass"] != "raw_policy" or raw["resignation"] != "never" or raw["human_rank"] is not None
            or raw["source_revision"] != human["source_revision"]):
        raise ValueError("The rollout pilot requires the frozen target-only and raw Human SL 12k context")
    common = set(raw) - {"id", "policy", "sampling", "pass", "value_view", "pins"}
    budgets, settings, implementations = set(), set(), set()
    for arm, candidate in arms.items():
        if arm == "raw":
            continue
        budget = SearchBudget(**candidate["search"])
        pins = candidate["pins"]
        if (candidate["policy"] != POLICY or set(candidate) != set(raw) | {"search"}
                or any(candidate[k] != raw[k] for k in common)
                or set(pins) != set(raw["pins"]) | {"scorer", "search_implementation"}
                or any(pins[k] != v for k, v in raw["pins"].items())
                or pins["scorer"] != schedule["referee_profile"]["sha256"]
                or asdict(budget) != candidate["search"]
                or arm != ("greedy" if budget.simulations == 0 else f"mcts{budget.simulations}")
                or candidate["sampling"] != ("highest_mean_root_score" if budget.simulations else "legal_policy_argmax")
                or candidate["pass"] != ("searched_with_other_root_candidates" if budget.simulations else "policy_argmax")
                or candidate["value_view"] != ("white_score_lead_to_root_mover" if budget.simulations else "none")):
            raise ValueError("Rollout arms must bind the same checkpoint, contexts, scorer and decision rules")
        budgets.add(budget.simulations)
        settings.add((budget.width, budget.depth, budget.exploration_points))
        implementations.add(pins["search_implementation"])
    if len(implementations) != 1 or len(settings) != 1 or len(budgets) != len(arms) - 1:
        raise ValueError("Only the simulation budget may change between search settings")


def verify_trace(game, decision, profile):
    """Rebuild each recorded legal branch and its root-perspective backed-up mean."""
    trace = decision.get("search")
    if profile["policy"] != POLICY or not isinstance(trace, dict):
        raise ValueError("Wrong search receipt for the scheduled player")
    config = SearchBudget(**profile["search"])
    edges, paths = trace["candidates"], trace["trajectories"]
    if (not 1 <= len(edges) <= config.width or len(paths) != trace["simulations"]
            or len(paths) != config.simulations or trace["depth"] != config.depth):
        raise ValueError("Search receipt differs from its scheduled budget")
    action_ids = [e["action"] for e in edges]
    mass = sum(e["prior"] for e in edges)
    if (len(set(action_ids)) != len(edges) or any(type(a) is not int or not 0 <= a <= PASS for a in action_ids)
            or any(not 0 < e["prior"] <= 1 for e in edges) or mass > 1 + 1e-6
            or not math.isclose(trace["prior_mass"], mass, abs_tol=1e-12)
            or edges != sorted(edges, key=lambda e: (-e["prior"], e["action"]))):
        raise ValueError("Invalid shortlisted priors or ordering")
    states = {(): game}
    for action in action_ids:
        states[(action,)] = game.play(game.position.to_play, action)
    estimates, predictions, exact = {}, {()}, {}
    totals, counts = defaultdict(list), defaultdict(int)
    for path in paths:
        moves = tuple(path["actions"])
        if (not 1 <= path["tree_plies"] <= len(moves) <= config.depth or moves[0] not in action_ids
                or not math.isfinite(path["white_score"])):
            raise ValueError("Invalid search trajectory")
        for i, action in enumerate(moves):
            key = moves[:i]
            predictions.add(key)
            if moves[:i + 1] not in states:
                states[moves[:i + 1]] = states[key].play(states[key].position.to_play, action)
        leaf = states[moves]
        score = path["white_score"]
        if leaf.status == "pending_adjudication":
            if moves not in exact:
                exact[moves] = adjudicate(leaf)[1].white_minus_black_halfpoints
            halfpoints = exact[moves]
            kind = "prepass_estimate" if halfpoints is None else "exact"
            if halfpoints is not None and score != halfpoints / 2:
                raise ValueError("Exact search leaf differs from its territory score")
        elif leaf.status == "truncated":
            kind = "truncation_estimate"
        elif leaf.status == "playing" and len(moves) == config.depth:
            kind = "one_visit"
        else:
            raise ValueError("Search stopped before its horizon without a game boundary")
        if kind != path["kind"]:
            raise ValueError("Invalid search leaf classification")
        if kind != "exact":
            key = moves[:-1] if kind == "prepass_estimate" else moves
            if estimates.setdefault(key, score) != score:
                raise ValueError("Cached leaf has conflicting score estimates")
        counts[kind] += 1
        totals[moves[0]].append(score if game.position.to_play == "W" else -score)
    for e in edges:
        values = totals[e["action"]]
        if (len(values) != e["visits"] or config.simulations and not values
                or not values and e["mean_score"] is not None
                or values and not math.isclose(sum(values) / len(values), e["mean_score"], abs_tol=1e-10)):
            raise ValueError("Search visits or backed-up point lead differ from the recorded branches")
    best = max(edges, key=lambda e: (e["mean_score"], e["prior"], -e["action"])) if paths else edges[0]
    if (decision["action"] != best["action"] or decision["network_calls"] != trace["policy_calls"]
            or trace["policy_calls"] != len(predictions) or trace["score_queries"] != len(estimates)
            or trace["exact_leaves"] != counts["exact"] or trace["prepass_estimates"] != counts["prepass_estimate"]
            or trace["truncated_estimates"] != counts["truncation_estimate"]):
        raise ValueError("Chosen move or search cost differs from the trajectories")
