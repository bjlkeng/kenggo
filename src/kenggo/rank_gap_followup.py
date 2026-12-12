"""Choose fresh training archive pages and resolve game sources for the remaining KGS quotas."""

from collections import Counter, defaultdict, deque
from hashlib import sha256
import json
from pathlib import Path
import zipfile

import pyarrow.parquet as pq

from kenggo import cached_coverage_audit as cached
from kenggo import e1_audit, kgs_source, rank_discovery, rank_gap_intake, rank_gap_source


OLD = Path("runs/e2-rank-gaps-2026-12-12")
MANIFEST = Path("manifests/e2_rank_gap_collection_v1.json")
MANIFEST_SHA = "da9d4e10de21df0b4a2a1d70e04e9a2ad81549cfb79915a104677c0f7fac9827"
RUN = Path("runs/e2-rank-gaps-followup-2026-12-12")
DEADLINE = "2026-12-12T19:58:00+00:00"
MAX_PAGES, MAX_REQUESTS, MAX_BYTES = 1000, 2200, 512 * 1024**2
WAVE_PAGES = 64


def read(ref):
    return cached.read_ref(ref, maximum=384 * 1024**2)


def lines(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def old_evidence():
    manifest = read({"path": str(MANIFEST), "sha256": MANIFEST_SHA})
    refs = {Path(r["path"]).relative_to(OLD): r for r in manifest["local_evidence"]
            if Path(r["path"]).is_relative_to(OLD)}
    def load(name):
        return read(refs[Path(name)])
    summary = load("expansion-intake/summary.json")
    path = OLD / "expansion-intake/candidates.jsonl"
    if cached.file_hash(path) != summary["sha256"][path.name]:
        raise ValueError("Previous decisions differ from the sealed intake")
    return (load("history.json"), lines(path), load("expansion/bound-rows.json"),
            load("expansion/bundles.json"), load("page-plan-v2.json"))


def missing(decisions):
    counts = Counter((r["pair"], r["stronger_color"]) for r in decisions if r["status"] == "accepted")
    return {(pair, color): limit - counts[pair, color]
            for pair, colors in rank_gap_intake.TARGETS.items() for color, limit in colors.items()
            if limit > counts[pair, color]}


def color_cell(row):
    black, white = (kgs_source.player(row[c])[1] for c in ("black", "white"))
    pair = rank_gap_source.pair_for(black, white)
    return pair, "any" if black == white else "B" if pair and black == pair.split("-")[0] else "W"


def ordered(value):
    return sha256(("kenggo-ydo.23/v1/" + str(value)).encode()).hexdigest()


def training_headers(config):
    train_path = cached.read_ref(config["training_membership"], json_data=False)
    members = set(pq.read_table(train_path, columns=["canonical_sha256"]).column(0).to_pylist())
    canonical = cached.read_ref(config["canonical_games"], maximum=512*1024**2, json_data=False)
    for batch in pq.ParquetFile(canonical).iter_batches(columns=["canonical_sha256", "canonical_json"], batch_size=128):
        for index, key in enumerate(batch.column(0).to_pylist()):
            if key in members:
                yield json.loads(batch.column(1)[index].as_py())["metadata"]


def page_plan(history, decisions, prior_rows, old_plan):
    gaps = missing(decisions)
    hints = defaultdict(dict)
    unavailable = set(history["excluded_account_months"])
    unavailable.update(q["key"].lower() for page_batch in old_plan["pages"].values() for q in page_batch)
    groups, split = history["groups"], history["split"]
    reserved = set(split["test_groups"]) | set(split["validation_groups"]) | rank_gap_source.bot_groups(groups)

    def hint(cell, handle, month, quality):
        handle = handle.lower()
        if cell not in gaps or "bot" in handle or groups.get(handle, "kgs-handle:" + handle) in reserved:
            return
        ranks = hints[cell].setdefault(handle, {})
        ranks[month] = min(ranks.get(month, quality), quality)

    # Prior training headers establish that a player used the required clock family.
    for meta in training_headers(read(old_plan["config"])):
        if meta["KM"] != 6.5:
            continue
        month = int(meta["DT"][5:7])
        black, white = meta["BR"], meta["WR"]
        for (pair, color) in gaps:
            ranks = pair.split("-")
            for handle, rank in ((meta["PB"], black), (meta["PW"], white)):
                if rank in ranks:
                    exact = {black, white} == set(ranks)
                    side_matches = (black == ranks[0]) == (color == "B")
                    hint((pair, color), handle, month, 0 if exact and side_matches else 1 if exact else 4)

    info = {r["source_url"]: r for r in decisions}
    for row in prior_rows:
        d = info[row["url"]]
        cell = color_cell(row)
        if cell[0] == "8k-8k" or d.get("role") != "train":
            continue
        month = int(e1_audit.source_key(row["url"])[0][5:7])
        quality = 0 if d["status"] == "accepted" else 2 if d.get("komi") == 6.5 else 3 if cell[1] == "B" else 6
        for side in ("black", "white"):
            handle = kgs_source.player(row[side])[0]
            hint(cell, handle, month, quality)
            opposite = (cell[0], "W" if cell[1] == "B" else "B")
            hint(opposite, handle, month, quality + 1)

    queues = {}
    for cell, handles in hints.items():
        candidates = []
        for handle, history_by_month in handles.items():
            options = []
            for month in range(1, 9):
                key = f"{handle}-2025-{month:02d}"
                if key not in unavailable:
                    cost = min((grade, abs(month - m)) for m, grade in history_by_month.items())
                    options.append((*cost, ordered(key), month))
            for turn, (grade, distance, tie, month) in enumerate(sorted(options)):
                candidates.append(((grade + turn // 3, distance, turn, tie), handle, month))
        queues[cell] = deque((h, m) for _, h, m in sorted(candidates))
    pages = []
    while len(pages) < MAX_PAGES:
        before = len(pages)
        for cell in gaps:
            q = queues.get(cell)
            while q:
                h, m = q.popleft()
                query = rank_discovery._query(h, m, "train")
                if query["key"] not in unavailable:
                    unavailable.add(query["key"])
                    pages.append({**query, "pair": cell[0], "stronger_color": cell[1]})
                    break
            if len(pages) >= MAX_PAGES:
                break
        if len(pages) == before:
            break
    return pages


def candidates(rows, history, old_decisions, bundles):
    """Select by listing fields only; prefer a verified existing member in either player's archive."""
    gaps = missing(old_decisions)
    blocked = set(history["blocked_ids"]) | {d["source_url"] for d in old_decisions
                                            if d["reasons"] != ["no_verified_archive"]}
    bots = rank_gap_source.bot_groups(history["groups"])
    options = defaultdict(list)
    for r in rows:
        if r["url"] in blocked or not r.get("bundle_url"):
            continue
        match = rank_gap_source.metadata(r, history, bots)
        if match and color_cell(r) in gaps:
            options[r["url"]].append(r)
    directory = {}
    chosen = []
    for url, possible in options.items():
        if len({(r["black"], r["white"], r["type"], r["setup"]) for r in possible}) != 1:
            raise ValueError("Conflicting archive identities for " + url)
        row = min(possible, key=lambda r: (r["page_key"].lower() not in bundles, ordered(r["page_key"].lower())))
        listing_key = row["page_key"].lower()
        member = e1_audit.source_key(url)
        archive_key = listing_key
        for key in dict.fromkeys([listing_key, *(kgs_source.player(row[side])[0].lower() + "-" + member[0][:7]
                                              for side in ("black", "white"))]):
            if key not in bundles:
                continue
            if key not in directory:
                path = cached.read_ref(bundles[key], maximum=8*1024**2, json_data=False)
                with zipfile.ZipFile(path) as archive:
                    directory[key] = Counter(e1_audit.member_key(n) for n in archive.namelist())
            if directory[key][member] == 1:
                archive_key = key
                break
        chosen.append({**{k: row[k] for k in rank_gap_source.BLIND_FIELDS},
                       "archive_key": archive_key, "stage_discovered": row.get("stage_discovered", True)})
    return sorted(chosen, key=lambda r: ordered(r["url"]))


def history_for_intake(history, prior):
    # A URL without any original SGF may be recovered once a verified source is found.
    return {**history, "blocked_ids": sorted(set(history["blocked_ids"]) |
            {d["source_url"] for d in prior if d["reasons"] != ["no_verified_archive"]})}
