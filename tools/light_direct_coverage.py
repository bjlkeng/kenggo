"""Cross-reference the archived light-direct matches with their checkpoint's fitting data."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
RELEASE = "manifests/e4_light_direct_100_v1.json"
ASSESSMENT = "runs/e2-own-rank-2026-12-01/assessment-target-rank-16/worker/summary.json"
RANKS = [f"{i}k" for i in range(12, 0, -1)]
EDGES = list(zip(RANKS, RANKS[1:]))
ADJACENT = {frozenset(edge): edge for edge in EDGES}
ROLES = ("train", "population_development", "validation_development")


def local(path):
    path = Path(path)
    if path.is_absolute():
        # Archived training manifests record the original checkout's absolute path.
        path = Path(*path.parts[path.parts.index("runs"):])
    return ROOT / path


def verified(ref, sources):
    path = local(ref["path"])
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != ref["sha256"]:
        raise ValueError(f"Input digest mismatch: {path}")
    sources[str(path.relative_to(ROOT))] = digest
    return path


def read_json(path):
    return json.loads(path.read_text())


def training_coverage(canonical, memberships):
    rank_counts, accounts = defaultdict(Counter), defaultdict(set)
    pairs = defaultdict(Counter)
    totals = defaultdict(Counter)
    seen = set()
    for batch in pq.ParquetFile(canonical).iter_batches(
        columns=["canonical_sha256", "canonical_json"], batch_size=128
    ):
        for i, key in enumerate(batch.column(0).to_pylist()):
            if key not in memberships:
                continue
            assert key not in seen
            seen.add(key)
            role, moves, groups = memberships[key]
            record = json.loads(batch.column(1)[i].as_py())
            meta = record["metadata"]
            ranks = (meta["BR"], meta["WR"])
            komi = str(meta["KM"])
            assert komi in {"0.5", "6.5"} and not meta.get("HA") and meta["RU"] == "Japanese"
            totals[role]["games"] += 1
            totals[role]["moves"] += sum(moves)
            if role == "train":
                for scope in ("all", komi):
                    for rank in {r for r, n in zip(ranks, moves) if n}:
                        rank_counts[rank, scope]["games"] += 1
                    for rank, n, group in zip(ranks, moves, groups, strict=True):
                        if n:
                            rank_counts[rank, scope]["moves"] += n
                            accounts[rank, scope].add(group)
            if ranks[0] == ranks[1]:
                pairs[role, ranks[0], komi]["games"] += 1
            elif frozenset(ranks) in ADJACENT:
                weaker, stronger = ADJACENT[frozenset(ranks)]
                color = "B" if ranks[0] == stronger else "W"
                result = "U"
                if record["recorded_value_supported"]:
                    y = record["recorded_y_black"]
                    assert y in (-1, 0, 1)
                    result = "D" if y == 0 else "W" if (y == 1) == (color == "B") else "L"
                count = pairs[role, f"{weaker}-{stronger}", komi]
                count["games"] += 1
                count["stronger_black" if color == "B" else "stronger_white"] += 1
                count[result + "_stronger"] += 1
    assert seen == memberships.keys()
    by_rank = {
        rank: {scope: {**rank_counts[rank, scope], "mover_accounts": len(accounts[rank, scope])}
               for scope in ("all", "6.5", "0.5")}
        for rank in RANKS
    }
    contexts = {}
    for role in ROLES:
        contexts[role] = {}
        for k in [*RANKS, *(f"{weak}-{strong}" for weak, strong in EDGES)]:
            contexts[role][k] = {
                komi: {"games": 0, **pairs[role, k, komi]} for komi in ("6.5", "0.5")
            }
    return dict(totals), by_rank, contexts


def score_interval(sample, tail):
    return [float(np.quantile(sample[:, 0], tail)),
            float(np.quantile(sample[:, 1], 1 - tail))]


def match_intervals(cells, games, seed, draws):
    ids = [(row["panel"], row["edge"]) for row in cells]
    blocks = sorted({int(row["block"]) for row in games})
    assert len(set(ids)) == len(ids) == 23 and len(blocks) == 50
    scores = {"W": (1, 1), "D": (.5, .5), "L": (0, 0), "U": (0, 1)}
    column = {}
    for i, (panel, edge) in enumerate(ids):
        label = edge if panel == "sl" else " vs ".join(reversed(edge.split("-")))
        column[panel, label] = i
    pairs = np.zeros((len(blocks), len(ids), 2))
    cohorts, slots = {}, set()
    for row in games:
        block = int(row["block"])
        col = column[row["panel"], row["matchup"]]
        slot = (block, col, row["scored_color"])
        assert slot not in slots and slot[-1] in ("B", "W")
        assert cohorts.setdefault(block, row["cohort"]) == row["cohort"]
        slots.add(slot)
        pairs[blocks.index(block), col] += np.array(scores[row["outcome"]]) / 2
    assert len(slots) == len(blocks) * len(ids) * 2
    assert sorted(Counter(cohorts.values()).values()) == [25, 25]
    rng = np.random.default_rng(seed)
    samples = np.zeros((draws, len(ids), 2))
    for cohort in sorted(set(cohorts.values())):
        group = pairs[[cohorts[b] == cohort for b in blocks]]
        indices = rng.integers(len(group), size=(draws, len(group)))
        for start in range(0, draws, 200):
            batch = slice(start, start + 200)
            samples[batch] += group[indices[batch]].mean(axis=1) * len(group) / len(blocks)

    output = []
    for i, row in enumerate(cells):
        assert row["interval_methods"] == "paired_block_bootstrap|paired_block_bootstrap"
        sample = samples[:, i]
        pointwise = score_interval(sample, .025)
        np.testing.assert_allclose(pointwise, [float(row[f"pointwise95_{end}"]) for end in ("low", "high")],
                                   atol=1e-12, rtol=0)
        output.append({"panel": row["panel"], "matchup": row["edge"], "target": float(row["target"]),
                       "outcomes": {outcome: int(row[outcome]) for outcome in "WLDU"},
                       "pointwise_95": pointwise, "bonferroni_23": score_interval(sample, .025 / len(ids))})
    return output


def main():
    sources = {}
    release = read_json(verified({"path": RELEASE, "sha256":
        "32f939ea88518c6afdff0492442c7ab986d26748ded59d71bd8fe3e499e4352b"}, sources))
    design = read_json(verified(release["input_manifest"], sources))
    freeze_path = "runs/e4-joint-calibration-2026-12-06/freeze.json"
    freeze = read_json(verified({"path": freeze_path, "sha256": design["freeze_sha256"]}, sources))
    checkpoint = read_json(verified(design["checkpoint"], sources))
    assessment = read_json(verified({"path": ASSESSMENT, "sha256":
        "5e274d263d7a49c4f93eb637a926203a07db7b251ce12dfdf35f77a8504df2ea"}, sources))
    assert design["checkpoint"]["sha256"] == assessment["checkpoint"]["sha256"]
    config_ref = assessment["checkpoint"]["config"]
    assert config_ref["sha256"] == checkpoint["config_sha256"]
    inputs = read_json(verified(config_ref, sources))["inputs"]
    fit = read_json(verified(inputs["data"], sources))
    assert inputs["canonical"] == fit["artifacts"]["canonical"]
    assert inputs["examples"] == fit["artifacts"]["examples_manifest"]
    history = read_json(verified(inputs["history_training"], sources))
    assert history["base"] == inputs["examples"] and history["role"] == "train"
    verified(history["base"], sources)
    split_path = verified(fit["artifacts"]["split_manifest"], sources)
    split = read_json(split_path)
    memberships = {}
    for role in ROLES:
        name = role + ".parquet"
        path = verified({"path": split_path.parent / name, "sha256": split["membership_sha256"][name]}, sources)
        table = pq.read_table(path, columns=["canonical_sha256", "actions_by_color", "groups"])
        for row in table.to_pylist():
            key = row["canonical_sha256"]
            assert key not in memberships
            memberships[key] = role, row["actions_by_color"], row["groups"]
    totals, by_rank, contexts = training_coverage(verified(inputs["canonical"], sources), memberships)
    for role, count in totals.items():
        saved = fit["counts"]["combined"][role]
        assert (count["games"], count["moves"]) == (saved["games"], saved["examples"])
    assert (history["source_count"], history["rows"]) == (totals["train"]["games"], totals["train"]["moves"])
    developmental = {}
    for role in ROLES[1:]:
        report = read_json(verified(assessment["reports"][role + "_komi13"], sources))
        developmental[role] = {
            rank: {"games": r["counts"]["games"], "mover_accounts": r["counts"]["mover_accounts"],
                   "moves": r["counts"]["moves"], "top1": r["metrics"]["top1"]["estimate"]["value"]}
            for rank, r in report["report"]["by_rank"].items() if rank in RANKS
        }

    games_ref = next(ref for ref in release["publication"] if ref["path"].endswith("/games-v1.csv"))
    with verified(release["portable_matchup_csv"], sources).open() as f:
        cells = list(csv.DictReader(f))
    with verified(games_ref, sources).open() as f:
        games = list(csv.DictReader(f))
    seed, draws = release["analysis"]["bootstrap_seed"], design["bootstrap_replicates"]
    intervals = match_intervals(cells, games, seed, draws)
    print(json.dumps({"schema": "light_direct_coverage_v1", "sources": sources,
                      "checkpoint_step": checkpoint["step"], "split_totals": totals, "train_by_rank": by_rank,
                      "human_matchups": contexts, "fixed_development_6_5": developmental, "bootstrap_seed": seed,
                      "training_moves_with_rank_hidden": fit["counts"]["combined"]["train"]["hidden_mover_rank"],
                      "move_rule_weights_per_thousand": freeze["recipes"]["direct_light"],
                      "bootstrap_draws": draws, "match_intervals": intervals}, indent=2))


if __name__ == "__main__":
    main()
