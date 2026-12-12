"""Select KGS pages and game IDs by historical rank, color, date and account."""

from collections import defaultdict, deque
from hashlib import sha256
import json

import pyarrow.parquet as pq

from kenggo import cached_coverage_audit as cached
from kenggo import e1_audit, expansion_source, kgs_eligibility, kgs_source, rank_discovery


TARGETS = ("6k-7k", "7k-8k", "1k-2k", "2k-3k", "3k-4k", "8k-8k")
RARE = "6k-black-7k-white"
ALLOCATION = dict(zip((RARE, *TARGETS), (65, 65, 25, 9, 9, 9, 18), strict=True))
BLIND_FIELDS = ("black", "white", "url", "type", "setup", "start", "viewable", "page_key", "bundle_url")


def order(value):
    return sha256(("kenggo-ydo.22/v1/" + str(value)).encode()).digest()


def pair_for(black, white):
    for pair in TARGETS:
        stronger, weaker = pair.split("-")
        if (black, white) in ((stronger, weaker), (weaker, stronger)):
            return pair
    return None


def metadata(row, history, bots):
    if kgs_source.candidate_reasons(row):
        return None
    players = [kgs_source.player(row[c]) for c in ("black", "white")]
    pair = pair_for(players[0][1], players[1][1])
    if pair is None:
        return None
    try:
        sides = cached.participants(row, history["groups"])
    except ValueError:
        return None
    if any("bot" in h or g in bots for h, g in sides) or sides[0][1] == sides[1][1]:
        return None
    role = cached.provisional_role(row, history["groups"], history["split"])
    expected = "validation_development" if pair == "8k-8k" else "train"
    if role != expected:
        return None
    return pair, players[0][1], sides, int(e1_audit.source_key(row["url"])[0][5:7])


def bot_groups(groups):
    return {groups.get(h, "kgs-handle:" + h) for h in set(groups) | set(kgs_eligibility.HISTORICAL_BOT_HANDLES)
            if "bot" in h or h in kgs_eligibility.HISTORICAL_BOT_HANDLES}


def archive_rows(config):
    for ref in config["monthly_archives"]:
        yield from expansion_source.read_ref(ref, maximum=256 * 1024 ** 2)["rows"]


def fit_hints(config):
    members = cached.read_ref(config["training_membership"], json_data=False)
    train = set(pq.read_table(members, columns=["canonical_sha256"])["canonical_sha256"].to_pylist())
    source = cached.read_ref(config["canonical_games"], maximum=512 * 1024 ** 2, json_data=False)
    for batch in pq.ParquetFile(source).iter_batches(columns=["canonical_sha256", "canonical_json"], batch_size=128):
        for i, key in enumerate(batch.column(0).to_pylist()):
            if key not in train:
                continue
            meta = json.loads(batch.column(1)[i].as_py())["metadata"]
            pair = pair_for(meta["BR"], meta["WR"])
            if pair and pair != "8k-8k" and meta["KM"] == 6.5:
                yield pair, meta["BR"], (meta["PB"].lower(), meta["PW"].lower()), int(meta["DT"][5:7])


def page_plan(config, history):
    hints = defaultdict(lambda: defaultdict(set))
    matched = defaultdict(set)
    reserved = set(history["split"]["validation_groups"])
    bots = bot_groups(history["groups"])

    def add(pair, black, handles, month, fit=False):
        for label in (pair, RARE) if pair == "6k-7k" and black == "6k" else (pair,):
            for handle in handles:
                hints[label][handle].add(month)
                if fit:
                    matched[label].add(handle)

    def development_hints(row):
        # Prior archive ranks also locate reserved 8k accounts whose development pages are still untouched.
        if kgs_source.candidate_reasons(row):
            return
        day = e1_audit.source_key(row["url"])[0]
        if day >= history["split"]["confirmation_from"]:
            return
        try:
            sides = cached.participants(row, history["groups"])
        except ValueError:
            return
        if any(g in tests or g in bots or "bot" in h for h, g in sides):
            return
        for (handle, group), color in zip(sides, ("black", "white")):
            if group in reserved and kgs_source.player(row[color])[1] == "8k":
                hints["8k-8k"][handle].add(int(day[5:7]))

    tests = set(history["split"]["test_groups"])
    for row in archive_rows(config):
        development_hints(row)
        match = metadata(row, history, bots)
        if match:
            pair, black, sides, month = match
            add(pair, black, [h for h, g in sides if pair != "8k-8k" or g in reserved], month)
    for pair, black, handles, month in fit_hints(config):
        add(pair, black, handles, month, fit=True)

    seen = set(history["excluded_account_months"])
    queues = {}
    for label, handles in hints.items():
        role = "validation_development" if label == "8k-8k" else "train"
        months = (9, 10) if role == "validation_development" else range(1, 9)
        options = []
        for handle, observed in handles.items():
            available = sorted((min(abs(m - t) for t in observed), order((handle, m)), m)
                               for m in months if f"{handle}-2025-{m:02d}" not in seen)
            for turn, (distance, tie, m) in enumerate(available):
                options.append(((turn, handle not in matched[label], distance, tie),
                                {**rank_discovery._query(handle, m, role), "priority": label}))
        queues[label] = deque(item for _, item in sorted(options, key=lambda x: x[0]))
    stages = {}
    for stage, multiple in (("pilot", 1), ("expansion", 4)):
        pages = []
        limits = {k: n * multiple for k, n in ALLOCATION.items()}
        counts = dict.fromkeys(ALLOCATION, 0)
        for fill in (False, True):
            while len(pages) < sum(limits.values()):
                progress = False
                for label in ALLOCATION:
                    if len(pages) == sum(limits.values()) or (not fill and counts[label] >= limits[label]):
                        continue
                    queue = queues.get(label)
                    while queue and queue[0]["key"] in seen:
                        queue.popleft()
                    if queue:
                        item = queue.popleft()
                        pages.append(item)
                        seen.add(item["key"])
                        counts[label] += 1
                        progress = True
                if not progress:
                    break
        stages[stage] = pages
    return stages


def candidate_rows(local, fresh, history, bundles, previous_ids=()):
    """Prefer a verified local ZIP for shared URLs and mark discoveries independently of ZIP location."""
    blocked = set(history["blocked_ids"]) | set(previous_ids)
    routes = defaultdict(list)
    discovered = set()
    bots = bot_groups(history["groups"])
    for records, is_fresh in ((local, False), (fresh, True)):
        for row in records:
            if row["url"] in blocked:
                continue
            match = metadata(row, history, bots)
            if not match:
                continue
            key = row["page_key"].lower()
            if is_fresh:
                discovered.add(row["url"])
            if (is_fresh or key in bundles or match[0] == "8k-8k") and row.get("bundle_url"):
                routes[row["url"]].append(row)
    choices = []
    for url, alternatives in routes.items():
        if len({(r["black"], r["white"], r["type"], r["setup"]) for r in alternatives}) != 1:
            raise ValueError("Conflicting archive metadata for " + url)
        best = min(alternatives, key=lambda r: (r["page_key"].lower() not in bundles, order(r["page_key"].lower())))
        choice = {k: best[k] for k in BLIND_FIELDS}
        choice["stage_discovered"] = url in discovered
        choices.append(choice)
    return sorted(choices, key=lambda r: (not r["stage_discovered"], order(r["url"])))


def bundle_order(rows, available):
    priorities = {}
    for r in rows:
        key = r["page_key"].lower()
        if key in available:
            continue
        black, white = (kgs_source.player(r[c])[1] for c in ("black", "white"))
        pair = pair_for(black, white)
        priority = (0 if (black, white) == ("6k", "7k") else TARGETS.index(pair) + 1, order(key))
        if key not in priorities or priority < priorities[key][0]:
            priorities[key] = (priority, r["bundle_url"])
    return [(key, url) for key, (_, url) in sorted(priorities.items(), key=lambda x: x[1][0])]
