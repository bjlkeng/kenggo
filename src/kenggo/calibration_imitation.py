"""Measure each rank's search settings on the same frozen human development moves."""

from collections import defaultdict
from contextlib import closing
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import numpy as np

from kenggo.canonical_data import digest
from kenggo.checkpoints import file_hash, json_hash, save_json
from kenggo.continuation_data import path, read
from kenggo.examples import initial_game, load_corpus, load_dataset_profile
from kenggo.go import PASS
from kenggo.human_rank_matches import SCHEMA, _components, _cpu
from kenggo.learned_agent import POLICY as RAW_POLICY, LearnedPolicy
from kenggo.rollout_imitation import RESAMPLES, SCOPES, summarize_imitation
from kenggo.rollout_search import OneVisitScorer, RankedPolicy, SearchBudget, decision_rng, search_move


RANKS = tuple(f"{n}k" for n in range(12, 0, -1))
SALT = "kenggo-0nb.5:imitation:v1"
GAMES_PER_COHORT = 12
MOVES_PER_GAME = 4


def _manifest(ref, scope):
    data = read(ref)
    if (scope not in SCOPES or data["role"] != scope.removesuffix("_komi13")
            or data["version"] != "history_diagnostic_v1" or data["purpose"] != "assessment"
            or data["fixture_only"] is not False):
        raise ValueError("Use only the two previously exposed development assessments")
    return data


def _labels(manifest, *keys):
    ref = manifest["arrays"]
    if file_hash(path(ref)) != ref["sha256"]:
        raise ValueError("Development labels differ from their independent array pin")
    with np.load(path(ref), allow_pickle=False) as archive:
        values = [archive[key] for key in keys]
    if any(v.shape != (len(manifest["rows"]),) for v in values):
        raise ValueError("Development labels and row metadata differ in length")
    return values


def prepare_sample(inputs_ref):
    """Select by rank, cohort and whole game using only metadata and target-valid masks."""
    spec = read(inputs_ref)
    refs = spec["assessment_manifests"]
    if spec["schema"] != "e2_rank_diagnostic_inputs_v1" or set(refs) != set(SCOPES):
        raise ValueError("Expected the two frozen development manifest references")
    ranks = {rank: {"positions": [], "cohorts": {}} for rank in RANKS}
    seen, game_scopes = set(), {}
    for scope in SCOPES:
        manifest = _manifest(refs[scope], scope)
        valid, = _labels(manifest, "policy_valid")
        if valid.dtype != np.bool_:
            raise ValueError("Development policy-valid labels must be Boolean")
        grouped = defaultdict(lambda: defaultdict(list))
        for index, meta in enumerate(manifest["rows"]):
            rank = meta["source_rank_mover"]
            if not valid[index] or rank not in ranks:
                continue
            key, game, ply = meta["row_key"], meta["canonical_sha256"], meta["ply"]
            if (meta["role"] != manifest["role"] or meta["komi_halfpoints"] != 13
                    or key != digest([meta["source_url"], ply]) or key in seen
                    or game_scopes.setdefault(game, scope) != scope):
                raise ValueError("Invalid or repeated development row, or overlapping development cohorts")
            seen.add(key)
            grouped[rank][game].append({"scope": scope, "rank": rank, "game": game, "ply": ply,
                                        "row": index, "row_key": key})
        for rank, details in ranks.items():
            games = grouped[rank]
            chosen = sorted(games, key=lambda g: digest([SALT, "game", rank, scope, g]))[:GAMES_PER_COHORT]
            positions = []
            for game in chosen:
                ordered = sorted(games[game], key=lambda r: digest([SALT, "move", r["row_key"]]))
                positions.extend(ordered[:MOVES_PER_GAME])
            details["positions"].extend(positions)
            details["cohorts"][scope] = {"eligible_games": len(games), "eligible_positions": sum(map(len, games.values())),
                                         "selected_games": len(chosen), "selected_positions": len(positions)}
    return {"schema": "calibration_imitation_sample_v1", "inputs": inputs_ref, "checkpoint": spec["checkpoint"],
            "assessment_manifests": refs, "salt": SALT, "games_per_cohort": GAMES_PER_COHORT,
            "moves_per_game": MOVES_PER_GAME, "ranks": ranks}


def _reconstruct(record, selected):
    by_ply = {row["ply"]: (row, meta, label) for row, meta, label in selected}
    if not by_ply or len(by_ply) != len(selected) or not 0 <= min(by_ply) <= max(by_ply) < len(record["actions"]):
        raise ValueError("Selected plies must be distinct positions in the original game")
    game = initial_game(record)
    prefixes = {}
    for ply, move in enumerate(record["actions"][:max(by_ply) + 1]):
        if ply in by_ply:
            row, meta, target = by_ply[ply]
            mover = game.position.to_play
            if (move["color"] != mover or meta["mover"] != mover
                    or record["metadata"]["BR" if mover == "B" else "WR"] != row["rank"]
                    or meta["source_url"] != record["source"]["source_url"]
                    or meta["sgf_sha256"] != record["source"]["sgf_sha256"]
                    or meta["state_sha256"] != game.snapshot or target != move["action"]
                    or not 0 <= target <= PASS or not game.legal_mask()[target]):
                raise ValueError("Frozen human position, rank or action differs from canonical replay")
            prefixes[row["row_key"]] = (game, target)
        game = game.play(move["color"], move["action"])
    return prefixes


def _prefixes(sample, rank, normalizer_pin):
    positions = sample["ranks"][rank]["positions"]
    prefixes = {}
    for scope in SCOPES:
        selected = [row for row in positions if row["scope"] == scope]
        if not selected:
            continue
        manifest = _manifest(sample["assessment_manifests"][scope], scope)
        if manifest["normalizer_sha256"] != normalizer_pin:
            raise ValueError("Development and policy normalizers differ")
        labels, valid = _labels(manifest, "action", "policy_valid")
        by_source = defaultdict(list)
        for row in selected:
            index = row["row"]
            meta = manifest["rows"][index]
            if (not valid[index] or meta["row_key"] != row["row_key"] or meta["source_rank_mover"] != rank
                    or meta["canonical_sha256"] != row["game"] or meta["ply"] != row["ply"]):
                raise ValueError("Frozen rank or row differs from its development evidence")
            by_source[meta["source_url"]].append((row, meta, int(labels[index])))
        refs = manifest["data"]
        profile = load_dataset_profile(path(refs["profile"]), refs["profile"]["sha256"])
        records, _, members = load_corpus(path(refs["canonical"]), refs["canonical"]["sha256"],
            path(refs["split"]).parent, refs["split"]["sha256"], profile=profile, role=manifest["role"],
            source_ids=sorted(by_source), komi_study=True)
        for member in members[manifest["role"]]:
            source = member["source_url"]
            if any(row["game"] != member["canonical_sha256"] for row, _, _ in by_source[source]):
                raise ValueError("Frozen game differs from its development split")
            prefixes.update(_reconstruct(records[source], by_source[source]))
    if set(prefixes) != {r["row_key"] for r in positions}:
        raise ValueError("Some frozen development positions did not replay")
    return prefixes


def _search_groups(arms):
    if "raw" not in arms or arms["raw"] is not None or "greedy" not in arms:
        raise ValueError("Human-move comparison requires raw and greedy controls")
    groups = defaultdict(list)
    for arm, settings in arms.items():
        if arm == "raw":
            continue
        options = dict(settings)
        margin = options.pop("margin_points")
        budget = SearchBudget(**options)
        if (type(margin) not in (int, float) or not math.isfinite(margin) or margin < 0
                or (arm == "greedy") != (budget.simulations == 0) or budget.simulations == 0 and margin):
            raise ValueError("Invalid margin or simulation budget for the frozen decision rule")
        groups[budget].append((arm, margin))
    return groups


def _measure(row, original, target, policy, scorer, groups, seed):
    from kenggo.calibration_matches import choose_for_margin

    game = replace(original, candidate_color=original.position.to_play)
    row_seed = int(digest([seed, row["row_key"]]), 16)
    started = time.perf_counter()
    priors = policy(game)
    raw_seed = int(digest(["raw", row_seed]), 16)
    raw = decision_rng(raw_seed, game).choices(range(PASS + 1), weights=priors, k=1)[0]
    decisions = {"raw": {"action": raw, "chosen_prior": priors[raw], "policy_calls": 1, "score_queries": 0,
                         "wall_seconds": time.perf_counter() - started}}
    traces = {}
    calls, queries = 1, 0
    for budget, variants in groups.items():
        before = time.perf_counter()
        best, trace = search_move(game, policy, scorer, budget, decision_rng(row_seed, game))
        elapsed = time.perf_counter() - before
        trace_id = min(variants, key=lambda v: (v[1], v[0]))[0]
        traces[trace_id] = trace
        calls += trace["policy_calls"]
        queries += trace["score_queries"]
        for arm, margin in variants:
            action = choose_for_margin(trace, margin) if margin else best
            decisions[arm] = {"action": action, "chosen_prior": priors[action], "trace_id": trace_id,
                              "policy_calls": trace["policy_calls"], "score_queries": trace["score_queries"],
                              "wall_seconds": elapsed}
    return {**row, "snapshot": original.snapshot, "search_snapshot": game.snapshot, "mover": game.position.to_play,
            "human_action": target, "human_probability": priors[target], "row_seed": str(row_seed),
            "arms": decisions, "traces": traces, "actual_policy_calls": calls, "actual_score_queries": queries}


def _summary(rows, arms, seed):
    summary = summarize_imitation(rows, seed) if rows else {
        "positions": 0, "games": 0, "cohorts": {}, "bootstrap_seed": seed, "resamples": RESAMPLES}
    missing = [scope for scope in SCOPES if scope not in summary["cohorts"]]
    if missing:
        empty = {arm: {metric: {"estimate": None, "interval": None}
                       for metric in ("agreement", "paired_difference_vs_greedy")} for arm in arms}
        for metric in ("expected_agreement", "nll"):
            empty["raw"][metric] = {"estimate": None, "interval": None}
        for scope in missing:
            summary["cohorts"][scope] = {"games": 0, "positions": 0, "arms": empty}
        summary["overall"] = empty
    summary["missing_cohorts"] = missing
    return summary


def run_rank(base_request, inputs_ref, sample, rank, arms, seed, output):
    start, cpu = time.perf_counter(), _cpu()
    if (rank not in RANKS or type(seed) is not int or seed < 0 or sample != prepare_sample(inputs_ref)):
        raise ValueError("Use a supported rank and the complete frozen human sample")
    groups = _search_groups(arms)
    request = dict(base_request, schema=SCHEMA, rank=rank, pairs=1, phase="sample")
    _, factories, referee_factory, _ = _components(request)
    artifacts = factories[RAW_POLICY].artifacts
    if artifacts.checkpoint_sha256 != sample["checkpoint"]["sha256"] or not artifacts.model_config.target_rank_only:
        raise ValueError("Use the frozen target-rank checkpoint for all human positions")
    positions = sample["ranks"][rank]["positions"]
    prefixes = _prefixes(sample, rank, artifacts.normalizer_sha256)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    row_file = output / "rows.jsonl"
    rows = []
    with row_file.open("x") as stream:
        if positions:
            with closing(LearnedPolicy.load(artifacts)) as client, referee_factory() as referee:
                policy, scorer = RankedPolicy(client, rank), OneVisitScorer(referee)
                for row in positions:
                    measured = _measure(row, *prefixes[row["row_key"]], policy, scorer, groups, seed)
                    stream.write(json.dumps(measured, separators=(",", ":"), allow_nan=False) + "\n")
                    stream.flush()
                    rows.append(measured)
    bootstrap_seed = int(digest([SALT, "bootstrap", rank, seed])[:16], 16)
    result = _summary(rows, arms, bootstrap_seed)
    result.update(schema="calibration_imitation_rank_v1", rank=rank, seed=seed, inputs=inputs_ref,
                  status="missing_cohort" if result["missing_cohorts"] else "completed",
                  checkpoint=sample["checkpoint"], sample_sha256=json_hash(sample), selection_sha256=json_hash(positions),
                  row_file_sha256=file_hash(row_file), configurations=arms, coverage=sample["ranks"][rank]["cohorts"],
                  referee_sha256=referee_factory.profile_sha256, base_request_sha256=json_hash(base_request),
                  sampling="Only previously exposed 6.5-komi development positions with valid move labels. "
                           "Games are selected independently within rank and cohort. A mixed-rank game's "
                           "two movers may enter different rank summaries. No cross-rank pooling.",
                  cost={"cpu_seconds": _cpu() - cpu, "wall_seconds": time.perf_counter() - start, "gpu_seconds": 0,
                        "policy_calls": sum(r["actual_policy_calls"] for r in rows),
                        "score_queries": sum(r["actual_score_queries"] for r in rows)},
                  search_cost_basis="Margin-only variants share one trace. Per-arm search timing includes that trace. "
                                    "Actual call totals charge it once.")
    save_json(output / "result.json", result)
    return result
