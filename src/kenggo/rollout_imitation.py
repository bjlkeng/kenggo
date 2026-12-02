"""Compare rollout decisions with recorded human moves on frozen development prefixes."""

from collections import defaultdict
from contextlib import closing
from dataclasses import asdict, replace
from hashlib import sha256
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
from kenggo.learned_agent import LearnedPolicy
from kenggo.match_statistics import _resample_means


SCOPES = ("population_development_komi13", "validation_development_komi13")
SALT = "kenggo-0nb.4:v1:"
RESAMPLES = 10000


def prepare_positions(inputs_ref, limit_per_game=4):
    """Freeze a hash-ordered sample of 12k positions from the earlier rank swaps."""
    spec = read(inputs_ref)
    if (spec["schema"] != "e2_rank_diagnostic_inputs_v1" or set(spec["assessment_manifests"]) != set(SCOPES)
            or type(limit_per_game) is not int or limit_per_game < 1):
        raise ValueError("Expected both 6.5-komi development cohorts and a positive game quota")
    grouped, roles, seen = defaultdict(list), {}, set()
    for row in spec["dev"]:
        if row["rank"] != "12k":
            continue
        scope, game, key = row["scope"], row["game"], row["row_key"]
        if scope not in SCOPES or roles.setdefault(game, scope) != scope or key in seen:
            raise ValueError("Invalid cohort, repeated position, or game shared across cohorts")
        seen.add(key)
        grouped[scope, game].append(row)
    if set(roles.values()) != set(SCOPES):
        raise ValueError("Both development cohorts must contribute 12k games")
    positions = []
    for group in sorted(grouped):
        ordered = sorted(grouped[group], key=lambda row: sha256((SALT + row["row_key"]).encode()).digest())
        positions.extend(ordered[:limit_per_game])
    return positions


def _replay_selected(record, selections):
    """Align the independently pinned action labels and canonical played line."""
    by_ply = {row["ply"]: (row, meta, label) for row, meta, label in selections}
    if len(by_ply) != len(selections) or not by_ply or not 0 <= min(by_ply) <= max(by_ply) < len(record["actions"]):
        raise ValueError("Frozen development plies must be unique and in this recorded game")
    game = initial_game(record)
    result = {}
    for ply, move in enumerate(record["actions"][:max(by_ply) + 1]):
        if ply in by_ply:
            row, meta, label = by_ply[ply]
            side = "BR" if move["color"] == "B" else "WR"
            if (meta["source_url"] != record["source"]["source_url"]
                    or meta["sgf_sha256"] != record["source"]["sgf_sha256"]
                    or meta["state_sha256"] != game.snapshot or meta["mover"] != game.position.to_play
                    or move["color"] != meta["mover"] or record["metadata"][side] != "12k"
                    or row["row_key"] != digest([meta["source_url"], ply]) or label != move["action"]
                    or not game.legal_mask()[label]):
                raise ValueError("Frozen position, mover rank or next action differs from the recorded line")
            result[row["row_key"]] = (game, label)
        game = game.play(move["color"], move["action"])
    return result


def _prefixes(spec, positions, normalizer_sha256):
    result = {}
    for scope in SCOPES:
        role = scope.removesuffix("_komi13")
        manifest = read(spec["assessment_manifests"][scope])
        if (manifest["version"] != "history_diagnostic_v1" or manifest["role"] != role
                or manifest["purpose"] != "assessment" or manifest["fixture_only"]
                or manifest["normalizer_sha256"] != normalizer_sha256):
            raise ValueError("Position replay requires the original development assessment")
        arrays = manifest["arrays"]
        if file_hash(path(arrays)) != arrays["sha256"]:
            raise ValueError("Original development action labels changed")
        by_source = defaultdict(list)
        with np.load(path(arrays), allow_pickle=False) as archive:
            actions, valid = archive["action"], archive["policy_valid"]
            for row in (r for r in positions if r["scope"] == scope):
                index = row["row"]
                if type(index) is not int or not 0 <= index < len(manifest["rows"]):
                    raise ValueError("Development row index out of range")
                meta = manifest["rows"][index]
                if (not valid[index] or meta["komi_halfpoints"] != 13 or meta["role"] != role
                        or (meta["row_key"], meta["canonical_sha256"], meta["ply"], meta["source_rank_mover"])
                        != (row["row_key"], row["game"], row["ply"], "12k")):
                    raise ValueError("Development row differs from its frozen game, phase or rank")
                by_source[meta["source_url"]].append((row, meta, int(actions[index])))
        refs = manifest["data"]
        profile = load_dataset_profile(path(refs["profile"]), refs["profile"]["sha256"])
        records, _, members = load_corpus(path(refs["canonical"]), refs["canonical"]["sha256"],
            path(refs["split"]).parent, refs["split"]["sha256"], profile=profile,
            role=role, source_ids=sorted(by_source), komi_study=True)
        for member in members[role]:
            source = member["source_url"]
            selected = by_source[source]
            if any(row["game"] != member["canonical_sha256"] for row, _, _ in selected):
                raise ValueError("Source membership differs from the frozen canonical game")
            result.update(_replay_selected(records[source], selected))
    if set(result) != {row["row_key"] for row in positions}:
        raise ValueError("Some frozen development positions were not reconstructed")
    return result


def _rows_metrics(row):
    greedy = row["arms"]["greedy"]["action"]
    target = row["human_action"]
    metrics = {}
    for arm, decision in row["arms"].items():
        action = decision["action"]
        agreement = int(action == target)
        values = {"agreement": agreement, "paired_difference_vs_greedy": agreement - int(greedy == target),
                  "changed_from_greedy": int(action != greedy), "chosen_prior": decision["chosen_prior"],
                  "mean_policy_calls": decision["policy_calls"], "mean_score_queries": decision["score_queries"],
                  "mean_wall_seconds": decision["wall_seconds"]}
        if arm == "raw":
            probability = row["human_probability"]
            if not 0 <= probability <= 1:
                raise ValueError("The recorded move needs a probability in [0, 1]")
            values.update(expected_agreement=probability,
                          expected_difference_vs_greedy=probability - int(greedy == target),
                          nll=-math.log(probability) if probability > 0 else math.inf)
        metrics.update({(arm, name): value for name, value in values.items()})
    return metrics


def _estimates(keys, point, draws):
    output = defaultdict(dict)
    for i, (arm, metric) in enumerate(keys):
        if math.isfinite(point[i]):
            output[arm][metric] = {"estimate": float(point[i]), "interval": np.quantile(
                draws[:, i], [.025, .975]).tolist()}
        else:
            output[arm][metric] = {"estimate": None, "interval": None, "status": "infinite_zero_probability"}
    return dict(output)


def summarize_imitation(rows, seed):
    """Pair decisions within positions and resample whole games within each cohort."""
    if not rows:
        raise ValueError("An imitation summary requires measured positions")
    keys = sorted(_rows_metrics(rows[0]))
    grouped, roles, seen = defaultdict(lambda: defaultdict(list)), {}, set()
    for row in rows:
        scope, game, key = row["scope"], row["game"], row["row_key"]
        values = _rows_metrics(row)
        if scope not in SCOPES or roles.setdefault(game, scope) != scope or key in seen or sorted(values) != keys:
            raise ValueError("Inconsistent arms, cohorts or positions in paired imitation results")
        seen.add(key)
        grouped[scope][game].append([values[k] for k in keys])
    rng = np.random.default_rng(seed)
    cohorts, points, samples = {}, [], []
    for scope in sorted(grouped):
        games = grouped[scope]
        means = np.array([np.mean(games[game], axis=0) for game in sorted(games)])
        point = means.mean(axis=0)
        # An infinite raw NLL cannot receive a finite interval. Other columns keep the same bootstrap draws.
        draws = _resample_means(np.where(np.isfinite(means), means, 0), rng, RESAMPLES)
        cohorts[scope] = {"positions": sum(map(len, games.values())), "games": len(games),
                          "arms": _estimates(keys, point, draws)}
        points.append(point)
        samples.append(draws)
    return {"schema": "rollout_imitation_v1", "positions": len(rows), "games": len(roles),
            "cohorts": cohorts, "overall": _estimates(keys, np.mean(points, axis=0), np.mean(samples, axis=0)),
            "bootstrap_seed": seed, "resamples": RESAMPLES,
            "weighting": "Equal positions per game, equal games per cohort, equal weight for each cohort.",
            "uncertainty": "Two-sided percentile intervals from paired whole-game resampling within cohort. "
                           "Conditional on the reused cohorts, checkpoint and per-position rollout seeds."}


def run_imitation(inputs_ref, positions, artifacts, referee_factory, configs, seed, output, *,
                  limit_per_game=4, bootstrap_seed=None):
    """Measure every frozen position and retain a row only after all arms have completed it."""
    from kenggo.rollout_search import OneVisitScorer, RankedPolicy, decision_rng, search_move

    spec = read(inputs_ref)
    if (type(seed) is not int or seed < 0 or positions != prepare_positions(inputs_ref, limit_per_game)
            or artifacts.checkpoint_sha256 != spec["checkpoint"]["sha256"]
            or not artifacts.model_config.target_rank_only or "raw" in configs
            or "greedy" not in configs or configs["greedy"].simulations != 0):
        raise ValueError("The imitation run requires the frozen positions, original checkpoint and greedy control")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    prefixes = _prefixes(spec, positions, artifacts.normalizer_sha256)
    rows = []
    with (closing(LearnedPolicy.load(artifacts)) as client, referee_factory() as referee,
          (output / "rows.jsonl").open("x") as stream):
        policy, scorer = RankedPolicy(client, "12k"), OneVisitScorer(referee)
        for row in positions:
            original, target = prefixes[row["row_key"]]
            # The recorded snapshot has no candidate. Imagined administrative boundaries belong to this mover.
            game = replace(original, candidate_color=original.position.to_play)
            row_seed = int(digest([seed, row["row_key"]]), 16)
            started = time.perf_counter()
            priors = policy(game)
            raw_seed = int(digest(["raw", row_seed]), 16)
            raw_action = decision_rng(raw_seed, game).choices(range(PASS + 1), weights=priors, k=1)[0]
            decisions = {"raw": {"action": raw_action, "chosen_prior": float(priors[raw_action]),
                                 "policy_calls": 1, "score_queries": 0, "wall_seconds": time.perf_counter() - started}}
            for arm, config in configs.items():
                started = time.perf_counter()
                action, trace = search_move(game, policy, scorer, config, decision_rng(row_seed, game))
                decisions[arm] = {"action": action, "chosen_prior": float(priors[action]),
                                  "wall_seconds": time.perf_counter() - started, **trace}
            measured = {**row, "snapshot": original.snapshot, "search_snapshot": game.snapshot,
                        "mover": game.position.to_play, "human_action": target, "human_probability": float(priors[target]),
                        "row_seed": str(row_seed), "arms": decisions}
            stream.write(json.dumps(measured, allow_nan=False) + "\n")
            stream.flush()
            rows.append(measured)
    summary = summarize_imitation(rows, seed if bootstrap_seed is None else bootstrap_seed)
    summary.update(inputs=inputs_ref, checkpoint=spec["checkpoint"], selection_sha256=json_hash(positions),
                   row_file_sha256=file_hash(output / "rows.jsonl"), seed=seed, rank="12k",
                   configurations={arm: asdict(config) for arm, config in configs.items()},
                   totals={arm: {key: sum(r["arms"][arm][key] for r in rows)
                                 for key in ("policy_calls", "score_queries", "wall_seconds")} for arm in ("raw", *configs)})
    save_json(output / "summary.json", summary)
    return summary
