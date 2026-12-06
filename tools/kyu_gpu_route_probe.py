"""Time both sides of six complete, previously recorded games without changing any played move."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
from time import perf_counter

from kenggo.adjudication import adjudicate, adjudicate_empirical, judge_pass
from kenggo.checkpoints import file_hash, read_json
from kenggo.go import Game, PASS, digest, opponent
from kenggo.match_sgf import export_match_sgf, replay_match_sgf
from kenggo.rollout_pilot import _native_prefix


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/e4-kyu-calibration-2026-12-03/publication/summary-v1.json"
ARCHIVE_SHA256 = "9281275a63fc0c60e253e1a0d910419e4b78d85449580a25d9209b2416d653bb"
RANKS = ("12k", "10k", "8k", "6k", "3k", "1k")


def save(path, payload):
    with path.open("x") as f:
        json.dump(payload, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


def sample():
    summary = read_json(ARCHIVE, ARCHIVE_SHA256)
    games = []
    for i, rank in enumerate(RANKS):
        color = ("B", "W")[i % 2]
        row, = (g for g in summary["games"]["screen"]
                if (g["wave"], g["arm"], g["color"], g["rank"]) == (1, "raw", color, rank))
        record = read_json(row["record"]["path"], row["record"]["sha256"])
        if not row["verified"] or file_hash(row["sgf"]["path"]) != row["sgf"]["sha256"]:
            raise ValueError("The timing source needs its original verified SGF and record.")
        if (record["slot"]["candidate_color"] != color or record["fault"]
                or record["candidate_profile"]["conditioning_rank"] != rank
                or record["actual_actions"] != len(record["state"]["moves"])):
            raise ValueError("Source game identity or move coverage differs from the archive.")
        games.append((row, record))
    return games


def timed_playback(client, sources):
    games = [Game.new(candidate_color=row["color"]) for row, _ in sources]
    rngs = [{row["color"]: random.Random(r["slot"]["candidate_seed"]),
             opponent(row["color"]): random.Random(r["slot"]["opponent_seed"])}
            for row, r in sources]
    counts = [Counter() for _ in sources]
    start = perf_counter()
    steps = max(record["actual_actions"] for _, record in sources)
    for turn in range(steps):
        live = [i for i, (_, record) in enumerate(sources) if turn < record["actual_actions"]]
        distributions = client.probabilities([games[i] for i in live], [sources[i][0]["rank"] for i in live])
        if len(distributions) != len(live):
            raise ValueError("Missing a GPU prediction in the board batch.")
        for i, weights in zip(live, distributions, strict=True):
            row, record = sources[i]
            color, actual = record["state"]["moves"][turn]
            chosen = rngs[i][color].choices(range(PASS + 1), weights=weights, k=1)[0]
            # The measured path checks the proposed move, then follows the archived actor.
            proposed = games[i].play(color, chosen)
            games[i] = proposed if chosen == actual else games[i].play(color, actual)
            counts[i]["plies"] += 1
            if color == row["color"]:
                counts[i]["archived_choices"] += 1
                counts[i]["same_choice"] += chosen == actual
    seconds = perf_counter() - start
    for game, (_, record) in zip(games, sources, strict=True):
        if game.snapshot != record["snapshot"]:
            raise ValueError("Policy playback left the original game history.")
    return seconds, counts


def policy_times(output, sources):
    from kyu_gpu_move_probe import load_gpu_policy
    import torch

    start = perf_counter()
    client = load_gpu_policy()
    client.probabilities([Game.new()], ["12k"])
    torch.cuda.synchronize()
    setup = perf_counter() - start
    repeats = []
    for rep in range(5):
        for width in ((1, 6) if rep % 2 == 0 else (6, 1)):
            elapsed = 0.0
            counts = []
            for i in range(0, len(sources), width):
                seconds, tally = timed_playback(client, sources[i:i + width])
                elapsed += seconds
                counts.extend(tally)
            row = {"repeat": rep + 1, "max_batch": width, "wall_seconds": elapsed,
                   "ranks": dict(zip(RANKS, counts, strict=True))}
            save(output / f"repeat-{rep + 1}-batch-{width}.json", row)
            repeats.append(row)
            print(rep + 1, width, round(elapsed, 2), flush=True)
    return {"device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "setup_seconds": setup, "repeats": repeats}


def judge_timing(output, sources):
    from kyu_gpu_engine import gpu_referee

    rows = []
    with gpu_referee() as referee:
        for row, record in sources:
            start = perf_counter()
            game = Game.new(candidate_color=row["color"])
            passes = []
            for color, action in record["state"]["moves"]:
                if action == PASS:
                    before = perf_counter()
                    exact = judge_pass(game)
                    empirical = referee.judge_pass(game) if exact.verdict == "unjudgeable" else None
                    passes.append({"ply": len(game.moves), "color": color,
                                   "exact": asdict(exact), "empirical": asdict(empirical) if empirical else None,
                                   "wall_seconds": perf_counter() - before})
                game = game.play(color, action)
            if game.snapshot != record["snapshot"]:
                raise ValueError("Judgment source left the original history.")
            before = perf_counter()
            judged = game
            if game.status == "pending_adjudication":
                judged, _ = adjudicate(game)
                if judged.status != "resolved":
                    judged, _ = adjudicate_empirical(game, referee)
            end_seconds = perf_counter() - before
            before = perf_counter()
            native = _native_prefix(referee, record)
            metadata = {"purpose": "timing_only", "archived_record": row["record"]["sha256"]}
            sgf = export_match_sgf(judged, metadata=metadata)
            sgf_path = output / f"{row['rank']}.sgf"
            with sgf_path.open("xb") as f:
                f.write(sgf)
            allowed = set()
            if judged.outcome and judged.outcome.kind == "empirical_score":
                allowed.add(digest(json.loads(judged.outcome.evidence)))
            replayed = replay_match_sgf(sgf_path.read_bytes(), authorized_hashes=allowed,
                                        empirical_referee=referee, expected_metadata=metadata)
            if replayed != judged or native["snapshot"] != game.snapshot or native["actions"] != len(game.moves):
                raise ValueError("GPU judgment failed saved SGF or full-history native replay.")
            verify_seconds = perf_counter() - before
            total = perf_counter() - start
            save(output / f"{row['rank']}-evidence.json", {"passes": passes, "native": native})
            outcome = judged.outcome
            result = {"rank": row["rank"], "plies": len(game.moves), "pass_count": len(passes),
                      "pass_seconds": sum(p["wall_seconds"] for p in passes), "end_seconds": end_seconds,
                      "verify_seconds": verify_seconds, "route_overhead_seconds": total,
                      "cpu_winner": record["winner"], "gpu_winner": outcome.winner if outcome else None,
                      "cpu_reason": record["reason"], "gpu_reason": outcome.reason if outcome else judged.status,
                      "gpu_status": judged.status, "sgf_sha256": sha256(sgf).hexdigest()}
            save(output / f"{row['rank']}-cost.json", result)
            rows.append(result)
            print(row["rank"], len(passes), round(total, 2), flush=True)
        return {"referee_sha256": referee.profile.sha256, "games": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["policy", "judge"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc)
    sources = sample()
    result = {"schema": "cross_rank_route_probe_v1", "phase": args.phase, "start_utc": started.isoformat(),
              "archive_sha256": ARCHIVE_SHA256, "records": [r["record"] for r, _ in sources]}
    try:
        if args.phase == "policy":
            result.update(policy_times(args.output, sources))
        else:
            result.update(judge_timing(args.output, sources))
        result["completed"] = True
    finally:
        result["end_utc"] = datetime.now(timezone.utc).isoformat()
        save(args.output / "result.json", result)


if __name__ == "__main__":
    main()
