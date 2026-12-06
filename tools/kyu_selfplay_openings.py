"""Freeze balanced eight-ply openings from the two exposed E4 development cohorts."""

import argparse
from collections import Counter
import json
from pathlib import Path

import pyarrow

from kenggo.canonical_data import digest
from kenggo.continuation_data import path, read
from kenggo.examples import load_corpus, load_dataset_profile
from kenggo.go import Game, IllegalMove, PASS, SIZE


DOMAIN = "e4-selfplay-openings-v1"
SCOPES = ("population_development_komi13", "validation_development_komi13")
SAMPLE = {"path": "runs/e4-kyu-calibration-2026-12-03/sample.json",
          "sha256": "e69f3c60db89df903499ad28826b13b67055eaf8fe766242f5024d2840262c69"}
PLIES = 8
PER_COHORT = 32
ANCHORS = 24


def dihedral_key(actions):
    points = [divmod(action, SIZE) for action in actions]
    variants = []
    for _ in range(4):
        variants.append(tuple(r * SIZE + c for r, c in points))
        variants.append(tuple(r * SIZE + SIZE - 1 - c for r, c in points))
        points = [(c, SIZE - 1 - r) for r, c in points]
    return min(variants)


def listed_games(sample, scope, manifest):
    role = scope.removesuffix("_komi13")
    if (manifest["role"] != role or manifest["purpose"] != "assessment"
            or manifest["version"] != "history_diagnostic_v1" or manifest["fixture_only"]):
        raise ValueError("Openings require the original exposed development assessment")
    sources = {}
    for rank_sample in sample["ranks"].values():
        for position in rank_sample["positions"]:
            if position["scope"] != scope:
                continue
            row = manifest["rows"][position["row"]]
            url = row["source_url"]
            if (row["role"] != role or row["komi_halfpoints"] != 13
                    or row["canonical_sha256"] != position["game"] or row["ply"] != position["ply"]
                    or row["row_key"] != position["row_key"] or row["row_key"] != digest([url, row["ply"]])):
                raise ValueError("Listed source game differs from the frozen E4 sample")
            identity = (row["canonical_sha256"], row["sgf_sha256"])
            if sources.setdefault(url, identity) != identity:
                raise ValueError("Source ID has multiple canonical records")
    return sources


def legal_prefix(record):
    game = Game.new(komi_halfpoints=13)
    if (record["source"]["sgf_sha256"] != record["audit"]["sgf_sha256"] or record["sealed_final"]
            or record["rules_contract"] != game.rules or record["metadata"]["KM"] != 6.5):
        raise ValueError("Source is not an admitted unsealed 6.5-komi game")
    if (record["audit"]["setup_indicated"] or record["metadata"]["HA"] not in (None, 0)
            or record["metadata"]["PL"] not in (None, "b")):
        return None, "setup_or_handicap"
    if not record["replay_validated"] or record["structural_exclusions"]:
        return None, "unsupported_canonical_record"
    moves = record["actions"][:PLIES]
    if len(moves) != PLIES:
        return None, "short_game"
    if any(move["action"] == PASS for move in moves):
        return None, "pass_in_prefix"
    for move in moves:
        try:
            game = game.play(move["color"], move["action"])
        except IllegalMove:
            return None, "illegal_prefix"
        if game.status != "playing":
            return None, "nonplaying_prefix"
    return game, None


def candidates(sample, scope):
    manifest = read(sample["assessment_manifests"][scope])
    sources = listed_games(sample, scope, manifest)
    refs = manifest["data"]
    profile = load_dataset_profile(path(refs["profile"]), refs["profile"]["sha256"])
    records, _, _ = load_corpus(
        path(refs["canonical"]), refs["canonical"]["sha256"], path(refs["split"]).parent,
        refs["split"]["sha256"], profile=profile, role=manifest["role"],
        source_ids=sorted(sources), komi_study=True)
    if set(records) != set(sources):
        raise ValueError("The exact source allowlist was not loaded")
    openings, rejected = [], Counter()
    for url, record in records.items():
        canonical_hash, sgf_hash = sources[url]
        if digest(record) != canonical_hash or record["source"]["sgf_sha256"] != sgf_hash:
            raise ValueError("Canonical or original game differs from selected source")
        game, reason = legal_prefix(record)
        if reason:
            rejected[reason] += 1
            continue
        actions = [move.action for move in game.moves]
        openings.append({
            "cohort": scope, "order_sha256": digest([DOMAIN, scope, url]),
            "source_id_sha256": digest(url), "canonical_sha256": canonical_hash, "sgf_sha256": sgf_hash,
            "actions": actions, "snapshot": game.snapshot, "d4_sha256": digest(dihedral_key(actions)),
        })
    return sorted(openings, key=lambda row: row["order_sha256"]), {
        "listed_unique_source_ids": len(sources), "eligible_before_deduplication": len(openings),
        "excluded_before_deduplication": dict(rejected),
    }


def make_deck():
    sample = read(SAMPLE)
    if sample["schema"] != "calibration_imitation_sample_v1" or set(sample["assessment_manifests"]) != set(SCOPES):
        raise ValueError("Expected the frozen mixed-rank E4 sample and its two development cohorts")
    streams, cohorts = {}, {}
    for scope in SCOPES:
        rows, cohorts[scope] = candidates(sample, scope)
        streams[scope] = iter(rows)
    seen = {k: set() for k in ("source_id_sha256", "canonical_sha256", "sgf_sha256", "d4_sha256")}
    deck, skipped = [], Counter()
    for _ in range(PER_COHORT):
        for scope in SCOPES:
            for row in streams[scope]:
                if any(row[k] in values for k, values in seen.items()):
                    skipped[scope] += 1
                    continue
                for k, values in seen.items():
                    values.add(row[k])
                deck.append({"opening": len(deck) + 1, **row})
                break
            else:
                return deck, cohorts, skipped
    return deck, cohorts, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pyarrow.set_cpu_count(1)
    pyarrow.set_io_thread_count(1)
    deck, cohorts, skipped = make_deck()
    for scope, info in cohorts.items():
        info["duplicates_skipped_while_dealing"] = skipped[scope]
        info["selected"] = sum(row["cohort"] == scope for row in deck)
    record = {
        "schema": "kyu_selfplay_openings_v1", "source_sample": SAMPLE, "domain": DOMAIN, "plies": PLIES,
        "requested": 2 * PER_COHORT, "selected": len(deck), "cohorts": cohorts,
        "ordering": "Alternate cohorts starting with population development. Within cohort order by canonical-JSON SHA256 of [domain, cohort, source URL]. Skip previously dealt source, SGF, canonical game or D4-equivalent action sequence.",
        "population": "Previously exposed E4 sample games. The source sample was rank-stratified. The opening selection ignores player ranks and game outcomes.",
        "action_encoding": "First eight actual moves from the empty 19x19 board, Black first. Integers are zero-based row-major intersections.",
        "snapshot_scope": "Replay the eight moves with 6.5 komi and candidate_color=None. Assign player settings separately in each color-reversed game.",
        "openings": deck, "deck_sha256": digest(deck),
        "anchor_openings": [row["opening"] for row in deck[:ANCHORS]],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as dest:
        json.dump(record, dest, sort_keys=True, separators=(",", ":"), allow_nan=False)
        dest.write("\n")


if __name__ == "__main__":
    main()
