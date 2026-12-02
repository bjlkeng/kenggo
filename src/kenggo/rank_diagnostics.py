"""Measure score changes and policy responses on frozen development and match positions."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import torch

from kenggo.checkpoints import read_json
from kenggo.encoding import encode, RANKS
from kenggo.go import Game
from kenggo.history_data import load_diagnostic
from kenggo.katago_referee import KataGoReferee, Profile, RULES, _Budget, _coordinate
from kenggo.learned_agent import LearnedArtifacts, LearnedPolicy
from kenggo.learner import ModelConfig


RANK_SETTINGS = ("12k", "6k", "1k")


def first_drop(scores, color, threshold=5):
    regular = sorted(ply for ply in scores if ply % 20 == 0)
    sign = 1 if color == "W" else -1
    for before, after, follow in zip(regular, regular[1:], regular[2:]):
        if after - before != 20 or follow - after != 20:
            continue
        if all(sign * (scores[before] - scores[t]) >= threshold for t in (after, follow)):
            return before, after
    return None


def score_audit(spec, request, stream):
    profile_ref = request["referee_profile"]
    profile = Profile.load(profile_ref["path"], profile_ref["sha256"])
    with KataGoReferee(profile, **request["referee_paths"]) as engine:
        visits = spec["analysis_visits"]
        limits = dict(nodes=60000, cpu_seconds=7200, wall_seconds=7200,
                      request_bytes=65536, response_bytes=1048576, stderr_bytes=16777216)
        budget = _Budget(limits, engine._cpu)
        for game in spec["audit"]:
            record = read_json(game["record"]["path"], game["record"]["sha256"])
            moves = record["state"]["moves"]
            coordinates = [[color, _coordinate(a)] for color, a in moves]
            scores = {}

            def query(ply):
                if ply in scores:
                    return
                identity = f"{game['rank']}-{game['slot']}-{ply}"
                question = dict(id=identity, moves=coordinates[:ply], rules=RULES, komi=6.5,
                                boardXSize=19, boardYSize=19, maxVisits=visits)
                receipt = {"calls": []}
                answer = engine._call("analysis", question, budget, receipt, visits)
                root = answer.get("rootInfo", {})
                white = root.get("scoreLead")
                if (answer.get("id") != identity or answer.get("turnNumber") != ply
                        or answer.get("isDuringSearch") is not False or root.get("visits") != visits
                        or root.get("currentPlayer") != ("B" if ply % 2 == 0 else "W")
                        or any(key in answer for key in ("error", "warning", "warnings"))
                        or not isinstance(white, (int, float)) or not math.isfinite(white)):
                    raise ValueError(f"Invalid score response for {identity}")
                scores[ply] = white
                emit(stream, dict(kind="score", rank=game["rank"], slot=game["slot"], ply=ply,
                                  white_score=white, visits=visits, request=question, receipt=receipt))

            for ply in game["analysis_turns"]:
                query(ply)
            window = first_drop(scores, game["color"])
            if window:
                for ply in range(window[0], window[1] + 1):
                    query(ply)
            first_pass = game["first_learned_pass_ply"]
            if first_pass is not None and first_pass + 1 < len(moves):
                query(first_pass + 1)
            emit(stream, dict(kind="audit_game", rank=game["rank"], slot=game["slot"],
                              first_drop=window, learned_color=game["color"], result=game["result"],
                              first_pass=first_pass, budget_to_date=budget.record()))


def emit(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def compare_policies(model, inputs, actions, *, normalized):
    logs = {}
    for rank in RANK_SETTINGS:
        changed = dict(inputs, ranks=inputs["ranks"].clone(), rank_valid=inputs["rank_valid"].clone())
        changed["ranks"][:, 0] = RANKS.index(rank) + 1
        changed["rank_valid"][:, 0] = True
        if normalized:
            logits, _ = model.predict_batch(changed, normalizer_sha256=model.artifacts.normalizer_sha256)
        else:
            logits, _ = model.predict_raw_batch(changed)
        logs[rank] = logits.double().log_softmax(dim=1)
    probabilities = {k: v.exp() for k, v in logs.items()}
    for i, action in enumerate(actions):
        if not inputs["legal"][i, action]:
            raise ValueError("Recorded action must be legal at its original prefix")
        yield dict(top={r: int(v[i].argmax()) for r, v in logs.items()},
                   nll={r: float(-v[i, action]) for r, v in logs.items()},
                   pass_probability={r: float(v[i, 361]) for r, v in probabilities.items()},
                   total_variation={f"{a}/{b}": float((probabilities[a][i]-probabilities[b][i]).abs().sum()/2)
                                    for a, b in combinations(RANK_SETTINGS, 2)})


def rank_swaps(spec, request, stream):
    raw = dict(request["learned_artifacts"])
    raw["model_config"] = ModelConfig(**raw["model_config"])
    if not raw["model_config"].target_rank_only or raw["checkpoint_sha256"] != spec["checkpoint"]["sha256"]:
        raise ValueError("Rank diagnostic requires the frozen target-only checkpoint")
    model = LearnedPolicy(LearnedArtifacts(**raw))
    try:
        for scope, ref in spec["assessment_manifests"].items():
            data = load_diagnostic(ref, "assessment", raw["normalizer_sha256"])
            rows = [r for r in spec["dev"] if r["scope"] == scope]
            for start in range(0, len(rows), 32):
                batch = rows[start:start+32]
                indices = [row["row"] for row in batch]
                for row, i in zip(batch, indices):
                    meta = data.rows[i]
                    if (meta["row_key"] != row["row_key"] or meta["source_rank_mover"] != row["rank"]
                            or not data.labels["policy_valid"][i]):
                        raise ValueError("Development rows or masks differ from the frozen sample")
                inputs = {k: torch.from_numpy(v[indices]) for k, v in data.inputs.items()}
                metrics = compare_policies(model, inputs, data.labels["action"][indices], normalized=True)
                for row, values in zip(batch, metrics, strict=True):
                    emit(stream, dict(kind="development", **row, **values))
        for item in spec["audit"]:
            record = read_json(item["record"]["path"], item["record"]["sha256"])
            turns = set(item["analysis_turns"])
            position = Game.new(candidate_color=item["color"])
            for ply, (color, action) in enumerate(record["state"]["moves"]):
                if ply in turns:
                    obs = encode(position, history=64)
                    inputs = {k: torch.from_numpy(np.expand_dims(v, 0)) for k, v in obs.items()}
                    values, = compare_policies(model, inputs, [action], normalized=False)
                    emit(stream, dict(kind="match", rank=item["rank"], slot=item["slot"], ply=ply,
                                      learned_mover=color == item["color"], **values))
                position = position.play(color, action)
    finally:
        model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("audit", "swaps"))
    parser.add_argument("manifest", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest-hash", required=True)
    parser.add_argument("--requests-hash", required=True)
    args = parser.parse_args()
    spec = read_json(args.manifest, args.manifest_hash)
    requests = read_json(args.requests, args.requests_hash)
    request = next(r for r in requests if r["rank"] == "12k")
    with args.output.open("x") as stream:
        (score_audit if args.stage == "audit" else rank_swaps)(spec, request, stream)


if __name__ == "__main__":
    main()
