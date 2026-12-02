"""Summarize saved score trajectories, same-board rank swaps and matched games."""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from kenggo.checkpoints import file_hash, json_hash, read_json
from kenggo.continuation_data import read, reference
from kenggo.go import Game, PASS, components, liberties
from kenggo.history16_review import board_frames, rank_readout, require
from kenggo.katago_referee import RULES, _coordinate
from kenggo.match_statistics import _interval, _resample_means, summarize
from kenggo.rank_diagnostics import RANK_SETTINGS, first_drop
from kenggo.recorded_statistics import PHASES, _phase


PAIRS = tuple(combinations(RANK_SETTINGS, 2))
RESAMPLES = 10000


def saved_rows(directory, inputs_hash, match_request):
    job = json.loads((directory / "job.json").read_text())
    command = job["command"]
    require(job["status"] == "completed" and job["run_id"] == directory.name
            and len(command) == 11 and command[1:4] == ["-m", "kenggo.rank_diagnostics", directory.name]
            and Path(command[4]).resolve() == directory.parent / "frozen-inputs-v1.json"
            and Path(command[6]).resolve() == directory / "rows.jsonl"
            and command[7:10] == ["--manifest-hash", inputs_hash, "--requests-hash"],
            "Diagnostic worker did not complete the frozen request")
    requests = read_json(command[5], command[10])
    source, = (request for request in requests if request["rank"] == "12k")
    require(all(source[k] == match_request[k] for k in ("learned_artifacts", "referee_profile", "referee_paths")),
            "Diagnostics and matches use different weights or score models")
    with (directory / "rows.jsonl").open() as stream:
        return [json.loads(line) for line in stream]


def _move_detail(state, moves, ply, delta):
    color, action = moves[ply]
    before = state.positions[ply].board
    after = state.positions[ply + 1].board
    captured = sum(a != "." and b == "." for a, b in zip(before, after))
    next_captured = None
    threatened_taken = None
    reply = None
    if ply + 1 < len(moves):
        reply = _coordinate(moves[ply + 1][1])
        following = state.positions[ply + 2].board
        lost = {i for i, stone in enumerate(after) if stone == color and following[i] == "."}
        next_captured = len(lost)
        threatened_taken = sum(len(group & lost) for group in components(before, color)
                               if len(liberties(before, group)) == 1)
    return {"move": ply + 1, "color": color, "coordinate": _coordinate(action), "mover_loss": delta,
            "captured": captured, "reply": reply, "taken_by_reply": next_captured,
            "already_in_atari_taken_by_reply": threatened_taken, "action": action,
            "boards": ["".join(position.board) for position in state.positions[ply:ply+3]]}


def audit_results(spec, rows):
    scores, endings = defaultdict(dict), {}
    for row in rows:
        key = (row["rank"], row["slot"])
        if row["kind"] == "audit_game":
            require(key not in endings, "Repeated audit game")
            endings[key] = row
        else:
            require(row["kind"] == "score" and row["ply"] not in scores[key], "Repeated or unknown score")
            scores[key][row["ply"]] = row
    planned = {(g["rank"], g["slot"]) for g in spec["audit"]}
    require(set(scores) == set(endings) == planned, "Audited games differ from the frozen sample")
    games = []
    for item in spec["audit"]:
        key = (item["rank"], item["slot"])
        record = read(item["record"])
        require(file_hash(item["sgf"]["path"]) == item["sgf"]["sha256"] == record["sgf_sha256"],
                "Audited SGF changed")
        moves, _ = board_frames(record, Path(item["sgf"]["path"]).read_bytes())
        color = item["color"]
        first_pass = next((i for i, move in enumerate(moves) if move == [color, PASS]), None)
        require(first_pass == item["first_learned_pass_ply"] and record["result"] == item["result"]
                and record["slot"]["id"] == item["slot"] and record["slot"]["candidate_color"] == color,
                "Frozen outcome, color or first pass differs from the game")
        raw = {ply: row["white_score"] for ply, row in scores[key].items()}
        for ply, row in scores[key].items():
            question = {"id": f"{key[0]}-{key[1]}-{ply}", "moves": [[c, _coordinate(a)] for c, a in moves[:ply]],
                        "rules": RULES, "komi": 6.5, "boardXSize": 19, "boardYSize": 19,
                        "maxVisits": spec["analysis_visits"]}
            require(row["request"] == question and row["receipt"]["calls"][0]["query_sha256"] == json_hash(question)
                    and row["visits"] == spec["analysis_visits"] and np.isfinite(raw[ply]),
                    "Score differs from its original action prefix or search limits")
        window = first_drop({i: raw[i] for i in item["analysis_turns"]}, color)
        end = endings[key]
        require((list(window) if window else None) == end["first_drop"] and end["learned_color"] == color
                and end["first_pass"] == first_pass and end["result"] == item["result"], "Audit summary differs")
        required = set(item["analysis_turns"])
        if window:
            required.update(range(window[0], window[1] + 1))
        if first_pass is not None and first_pass + 1 < len(moves):
            required.add(first_pass + 1)
        require(required == set(raw), "Incomplete or extra score trajectory")
        lead = {i: (s if color == "W" else -s) for i, s in raw.items()}
        worst = {}
        if window:
            state = Game.new(candidate_color=color)
            for c, a in moves[:window[1] + 1]:
                state = state.play(c, a)
            for side in ("learned", "human_sl"):
                changes = [(lead[i] - lead[i+1], i) if side == "learned" else (lead[i+1] - lead[i], i)
                           for i in range(*window) if (moves[i][0] == color) == (side == "learned")]
                loss, ply = max(changes, key=lambda pair: pair[0])
                worst[side] = _move_detail(state, moves, ply, loss)
        regular = sorted(i for i in item["analysis_turns"] if i % 20 == 0)
        games.append({"rank": key[0], "slot": key[1], "color": color, "outcome": record["result"],
                      "reason": record["reason"], "moves": len(moves), "first_drop": window, "worst": worst,
                      "regular": [[i, lead[i]] for i in regular], "followup_unavailable_from": regular[-2:],
                      "window_leads": [[i, lead[i]] for i in range(window[0], window[1]+1)] if window else [],
                      "first_pass": first_pass, "pre_pass_lead": lead.get(first_pass),
                      "post_pass_lead": lead.get(first_pass + 1) if first_pass is not None else None,
                      "sgf": item["sgf"], "record": item["record"]})
    return games


def _swap_values(row):
    values = {}
    for rank in RANK_SETTINGS:
        values["pass_" + rank] = row["pass_probability"][rank]
        if row["kind"] == "development":
            values["nll_" + rank] = row["nll"][rank]
    for a, b in PAIRS:
        pair = a + "/" + b
        values["tv_" + pair] = row["total_variation"][pair]
        values["top_" + pair] = float(row["top"][a] != row["top"][b])
        values["pass_change_" + pair] = row["pass_probability"][b] - row["pass_probability"][a]
        if row["kind"] == "development":
            values["nll_change_" + pair] = row["nll"][b] - row["nll"][a]
    if row["kind"] == "development":
        other = [row["nll"][r] for r in RANK_SETTINGS if r != row["rank"]]
        values["true_rank_advantage"] = np.mean(other) - row["nll"][row["rank"]]
    return values


def _estimates(keys, point, draws):
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    return {k: [float(v), float(l), float(h)] for k, v, l, h in zip(keys, point, lo, hi, strict=True)}


def swap_cells(groups, *, seed, overall):
    result = {}
    for bin_name in ("all", *PHASES):
        rng = np.random.default_rng(seed)
        cells = []
        seen = set()
        points, draws = [], []
        for name in sorted(groups):
            rows = [r for r in groups[name] if bin_name == "all" or _phase(r) == bin_name]
            if not rows:
                cells.append({"cell": name, "boards": 0, "games": 0, "metrics": {}})
                continue
            by_game = defaultdict(list)
            for row in rows:
                game = row["game"] if "game" in row else (row["rank"], row["slot"])
                metrics = _swap_values(row)
                keys = list(metrics)
                by_game[game].append(list(metrics.values()))
            if overall:
                require(seen.isdisjoint(by_game), "Overall stratified bootstrap requires disjoint game cells")
            seen.update(by_game)
            means = np.array([np.mean(v, axis=0) for _, v in sorted(by_game.items())])
            require(np.all(np.isfinite(means)), "Nonfinite rank-swap metric")
            point = means.mean(axis=0)
            resampled = _resample_means(means, rng, RESAMPLES)
            cells.append({"cell": name, "boards": len(rows), "games": len(means),
                          "metrics": _estimates(keys, point, resampled)})
            points.append(point)
            draws.append(resampled)
        result[bin_name] = {"cells": cells}
        if overall and len(points) == len(groups):
            result[bin_name]["overall"] = _estimates(keys, np.mean(points, axis=0), np.mean(draws, axis=0))
    return result


def swap_results(spec, rows):
    dev = {r["row_key"]: r for r in spec["dev"]}
    require(len(dev) == len(spec["dev"]), "Duplicate frozen development position")
    for scope, manifest in spec["assessment_manifests"].items():
        metadata = read(manifest)["rows"]
        for row in (r for r in spec["dev"] if r["scope"] == scope):
            actual = metadata[row["row"]]
            require((actual["row_key"], actual["canonical_sha256"], actual["ply"], actual["source_rank_mover"])
                    == (row["row_key"], row["game"], row["ply"], row["rank"])
                    and actual["komi_halfpoints"] == 13 and actual["role"] + "_komi13" == scope,
                    "Incorrect game cluster, phase, rank or cohort for the frozen development position")
    positions = {(g["rank"], g["slot"], i) for g in spec["audit"] for i in g["analysis_turns"]}
    colors = {(g["rank"], g["slot"]): g["color"] for g in spec["audit"]}
    human, matches = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["kind"] == "development":
            frozen = dev.pop(row["row_key"])
            require(all(row[k] == v for k, v in frozen.items()), "Development position changed")
            human[(row["scope"], row["rank"])].append(row)
        else:
            require(row["kind"] == "match", "Unexpected swap row")
            rank, slot, ply = row["rank"], row["slot"], row["ply"]
            positions.remove((rank, slot, ply))
            learned = (("W" if ply % 2 else "B") == colors[rank, slot])
            require(row["learned_mover"] == learned, "Rank-swap agent differs from frozen position")
            matches[(rank, "learned" if learned else "human_sl")].append(row)
    require(not dev and not positions, "Incomplete rank-swap position set")
    return {"development": swap_cells(human, seed=spec["bootstrap_seed"], overall=True),
            "match": swap_cells(matches, seed=spec["bootstrap_seed"], overall=False)}


def _rank_outcomes(root, rank, schedule, seed):
    job = json.loads((root / rank / "job.json").read_text())
    require(job["status"] in ("completed", "failed"), "Match job is still active")
    summary_path = root / rank / "worker/summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    if summary.get("evidence_authorization_sha256"):
        return rank_readout(reference(summary_path))
    require(job["status"] == "failed" and not summary.get("records_replayed"),
            "Missing authorization for a reported successful match")
    slots = schedule["slots"]
    return {"rank": rank, "games": [{"id": s["id"], "result": "U", "verified": False,
             "reason": "No verified record after worker failure"} for s in slots],
            "statistics": summarize(schedule, {}, bootstrap_seed=seed)["arms"][schedule["arms"][0]],
            "summary": reference(summary_path) if summary else None, "schedule": reference(root / (rank+"-schedule.json")),
            "authorization": None, "scores_reference": None, "bootstrap_seed": seed,
            "errors": summary.get("errors", []) + [{"reason": job["reason"], "job": reference(root / rank / "job.json")}]}


def paired_contrasts(blocks, seed):
    values = np.array([blocks[r] for r in RANK_SETTINGS]).transpose(1, 0, 2)
    resampled = _resample_means(values, np.random.default_rng(seed), RESAMPLES)
    contrasts = {}
    for i, j in ((1, 0), (2, 1), (2, 0)):
        paired = values[:, i] - values[:, j, ::-1]
        point = paired.mean(axis=0)
        interval = _interval(point, resampled[:, i] - resampled[:, j, ::-1],
                             (paired == paired[0]).all(axis=0), weight_squares=1 / len(paired),
                             width=2, alpha=.05, limits=(-1, 1))
        contrasts[RANK_SETTINGS[i] + "-" + RANK_SETTINGS[j]] = {"bounds": point.tolist(), **interval}
    return contrasts


def common_matches(root, spec):
    arms, blocks, inputs = {}, {}, {}
    baseline_slots, baseline_opponents = None, None
    games = defaultdict(dict)
    for rank in RANK_SETTINGS:
        frozen = json.loads((root / (rank + "-frozen-slots.json")).read_text())
        schedule_path = root / (rank + "-schedule.json")
        schedule = json.loads(schedule_path.read_text())
        provenance = schedule["provenance"]["inputs"]
        require(schedule["scope"] == "fixed_human_12k" and schedule["seed"] == spec["match_schedule_seed"]
                and frozen["rank"] == schedule["arm_profiles"][0]["conditioning_rank"] == rank
                and frozen["opponent"] == schedule["profiles"][0]["conditioning_rank"] == spec["fixed_human_sl_rank"]
                and schedule["profiles"][0]["engine_context"]["opponent_rank"] == "same_as_profile"
                and spec["fixed_human_sl_opponent_context"] == spec["fixed_human_sl_rank"]
                and frozen["reference"] == provenance["human_profile"] and frozen["checkpoint"] == provenance["checkpoint"]
                and provenance["checkpoint"]["sha256"] == spec["checkpoint"]["sha256"]
                and schedule["slots"] == frozen["slots"], "Frozen rank, context, checkpoint or slots differ")
        slots = schedule["slots"]
        identities = [(s["id"], s["block_id"], s["candidate_color"], s["candidate_seed"], s["opponent_seed"])
                      for s in slots]
        if baseline_slots is None:
            baseline_slots, baseline_opponents = identities, schedule["profiles"]
        require(identities == baseline_slots and schedule["profiles"] == baseline_opponents
                and len(slots) == len(spec["paired_blocks"]) * 2, "Common opponent, sampling streams or slots differ")
        for block in spec["paired_blocks"]:
            pair = slots[2*block["block"]:2*block["block"]+2]
            require([s["candidate_color"] for s in pair] == block["color_order"] and
                    all(s["block_id"] == f"p000-b{block['block']:06d}"
                        and all(s[k] == block[k] for k in ("candidate_seed", "opponent_seed")) for s in pair),
                    "Color order or agent seeds differ from the input manifest")
        result = _rank_outcomes(root, rank, schedule, spec["bootstrap_seed"])
        require(result["schedule"]["sha256"] == file_hash(schedule_path)
                and result["bootstrap_seed"] == spec["bootstrap_seed"] and result["rank"] == rank,
                "Replayed records refer to another schedule or rank")
        outcomes = {g["id"]: g["result"] for g in result["games"]}
        for g in result["games"]:
            games[g["id"]][rank] = {k: g.get(k) for k in ("result", "reason", "verified", "sgf")}

        by_block = defaultdict(list)
        for s in slots:
            outcome = outcomes[s["id"]]
            require(outcome in ("W", "L", "U"), "Unexpected outcome under fixed 6.5 komi")
            by_block[s["block_id"]].append([outcome == "W", outcome != "L"])
        require(len(by_block) == len(spec["paired_blocks"]) and all(len(v) == 2 for v in by_block.values()),
                "Invalid paired block count")
        blocks[rank] = np.array([np.mean(v, axis=0) for _, v in sorted(by_block.items())])
        arms[rank] = result["statistics"]
        inputs[rank] = {k: result[k] for k in ("summary", "schedule", "authorization", "scores_reference", "errors")}
    return {"arms": arms, "contrasts": paired_contrasts(blocks, spec["bootstrap_seed"]), "inputs": inputs,
            "games": [{"slot": identity, "block": block, "color": color, "results": games[identity]}
                      for identity, block, color, _, _ in baseline_slots]}
