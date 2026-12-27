"""Record visible behavior from actual decisions, excluding referee play."""

from collections import Counter
import gzip
import json

from kenggo.go import Game, PASS
from tools.persona_data import TRAITS, observations


def summarize(path, slot, receipt):
    if not receipt["verified"]:
        return None
    with gzip.open(path / "games" / slot["id"] / "game.json.gz", "rb") as f:
        record = json.load(f)
    game = Game.new(candidate_color=slot["stronger_color"])
    results = {c: dict(counts=[[0, 0] for _ in TRAITS], turns=Counter(), pass_calls=Counter(),
                       latency=0., max_latency=0., policy=0, lead=0) for c in "BW"}
    for item in record["passes"]:
        verdict = (item["empirical"] or item["exact"])["verdict"]
        results[item["color"]]["pass_calls"][verdict] += 1
    for row in record["decisions"]:
        color, move = row["color"], row["action"]
        data = results[color]
        data["turns"][row["component"]] += 1
        data["latency"] += row["wall_s"]
        data["max_latency"] = max(row["wall_s"], data["max_latency"])
        data["policy"] += row["network_calls"]
        data["lead"] += row.get("search", {}).get("score_queries", 0)
        if row["ply"] < 180:
            after = game.play(color, move)
            if move != PASS:
                for i, flag in observations(game, move, after):
                    data["counts"][i][0] += int(flag)
                    data["counts"][i][1] += 1
            game = after
    ending = record["ending"]
    margin = (ending.get("empirical") or ending.get("exact") or {}).get("white_minus_black_halfpoints")
    return dict(colors=results, white_halfpoints=margin, empirical="empirical" in ending)
