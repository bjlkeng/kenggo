"""Apply the KGS rank-pair intake to a frozen list of archive rows, offline."""

from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
import io
import json
import lzma
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import zipfile
import zlib

from kenggo import cached_coverage_audit as cached
from kenggo import canonical_data, data_splits, e1_audit, kgs_admission, kgs_eligibility, kgs_source, sgf_audit
from kenggo.examples import replay_record


TARGETS = {
    "6k-7k": {"B": 25, "W": 25},
    "7k-8k": {"B": 15, "W": 15},
    "1k-2k": {"B": 10, "W": 10},
    "2k-3k": {"B": 10, "W": 10},
    "3k-4k": {"B": 10, "W": 10},
    "8k-8k": {"any": 40},
}
ARCHIVE_FIELDS = ("url", "black", "white", "setup", "type", "start", "viewable", "page_key", "bundle_url")
MIB = 1024**2


def _new_line(stream, value):
    stream.write(canonical_data.encoded(value) + "\n")


def _scope(row, groups, split, bots):
    reasons = kgs_source.candidate_reasons(row)
    if reasons:
        return {}, reasons
    try:
        sides = cached.participants(row, groups)
    except ValueError:
        return {}, ["invalid_archive_handle"]
    ranks = [kgs_source.player(row[color])[1] for color in ("black", "white")]
    if any(not rank.endswith("k") for rank in ranks):
        return {}, ["outside_requested_matchups"]
    ordered = sorted(ranks, key=lambda rank: int(rank[:-1]))
    pair = "-".join(ordered)
    if pair not in TARGETS:
        return {}, ["outside_requested_matchups"]
    color = "any" if ranks[0] == ranks[1] else ("B" if ranks[0] == ordered[0] else "W")
    role = cached.provisional_role(row, groups, split)
    context = {"pair": pair, "stronger_color": color, "role": role, "groups": [g for _, g in sides]}
    if any("bot" in h or g in bots for h, g in sides) or sides[0][1] == sides[1][1]:
        return context, ["bot_or_shared_account_group"]
    if role != ("validation_development" if pair == "8k-8k" else "train"):
        return context, ["outside_requested_split"]
    context["eligible_colors"] = [c for c, (_, g) in zip(("B", "W"), sides)
                                  if role == "train" or g in split["validation_groups"]]
    return context, []


def _bundle_reader():
    @lru_cache(maxsize=12)
    def open_bundle(path, pin):
        path = Path(path)
        if path.stat().st_size > 8 * MIB:
            raise ValueError("archive_byte_limit")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError("archive_pin_mismatch")
        archive = zipfile.ZipFile(io.BytesIO(raw))
        members = defaultdict(list)
        for info in archive.infolist():
            key = e1_audit.member_key(info.filename)
            if key is not None:
                members[key].append(info)
        return archive, members

    def read_member(ref, url):
        archive, members = open_bundle(ref["path"], ref["sha256"])
        matches = members.get(e1_audit.source_key(url), ())
        if len(matches) != 1:
            raise ValueError("missing_or_ambiguous_exact_member")
        info = matches[0]
        if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16) or info.file_size > MIB:
            raise ValueError("invalid_member_or_member_byte_limit")
        raw = archive.read(info)
        if len(raw) != info.file_size:
            raise ValueError("selected_member_length_mismatch")
        return raw, info.filename
    return read_member


def _inspect(row, ref, read_member, groups, exposure, split, diagnostic):
    try:
        data, member = read_member(ref, row["url"])
    except (EOFError, lzma.LZMAError, zlib.error):
        return None, ["archive_read:invalid_compressed_member"]
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile) as error:
        reason = str(error) if type(error) is ValueError else type(error).__name__
        return None, ["archive_read:" + reason]
    sgf_hash = sha256(data).hexdigest()
    diagnostic.update(sgf_sha256=sgf_hash, archive_sha256=ref["sha256"], zip_member=member)
    if sgf_hash in exposure.sgf_hashes:
        return None, ["previous_or_owner_excluded_sgf"]
    try:
        cached.header_check(data, row, groups, set(split["test_groups"]))
    except (ValueError, TypeError, KeyError, UnicodeError, LookupError):
        return None, ["archive_sgf_header_mismatch_or_invalid"]
    audit = sgf_audit.inspect_sgf(data, row, kgs_eligibility.HISTORICAL_BOT_HANDLES)
    audit["source_url"] = row["url"]
    metadata = audit.get("metadata", {})
    diagnostic.update(komi=metadata.get("KM"), actions=audit.get("counters", {}).get("moves", 0),
                      audit_sequence_sha256=audit.get("sequence_fingerprint"))
    if diagnostic["audit_sequence_sha256"] in exposure.sequence_hashes:
        return None, ["previous_audit_sequence"]
    if audit["parse_status"] != "parsed" or metadata.get("KM") != 6.5 or metadata.get("RU") != "Japanese":
        return None, audit["exclusions"] or ["rules_or_komi_out_of_scope"]
    decision = kgs_admission.classify(audit, row, groups, exposure)
    source = {"source_url": row["url"], "archive_path": str(ref["path"]),
              "archive_sha256": ref["sha256"], "zip_member": member, "sgf_sha256": sgf_hash}
    record, _ = canonical_data.canonicalize(data, source, row)
    diagnostic.update(trajectory_sha256=record["trajectory_sha256"], semantic_sha256=record["semantic_sha256"])
    reasons = set(decision["eligibility_reasons"] + record["structural_exclusions"])
    if not decision["training_eligible"] or not record["replay_validated"]:
        reasons.add("source_or_replay_not_admitted")
    if record["trajectory_sha256"] in exposure.sequence_hashes:
        reasons.add("previous_canonical_trajectory")
    if reasons:
        return None, sorted(reasons)
    replay_record(record)
    record.update(eligibility=decision, sealed_final=False)
    moves = Counter(a["color"] for a in record["actions"])
    diagnostic["moves_by_color"] = {c: moves[c] for c in ("B", "W")}
    diagnostic["eligible_moves"] = sum(moves[c] for c in diagnostic["eligible_colors"])
    if diagnostic["eligible_moves"] == 0:
        return None, ["no_eligible_mover_actions"]
    return record, []


def _candidate_evidence(row):
    if type(row["stage_discovered"]) is not bool:
        raise ValueError("Each frozen row must identify its discovery stage")
    archive = {k: row[k] for k in ARCHIVE_FIELDS if k in row}
    if "archive_key" in row:
        archive["archive_key"] = row["archive_key"]
    return archive, canonical_data.digest({**archive, "stage_discovered": row["stage_discovered"]})


def _read_previous(previous):
    previous = Path(previous)
    summary = json.loads((previous / "summary.json").read_text())
    if summary["schema"] != "rank_gap_intake_v1" or summary["gate"] is not True:
        raise ValueError("Expansion requires a passed pilot gate")
    contents = []
    for name in ("candidates.jsonl", "accepted.jsonl"):
        if cached.file_hash(previous / name) != summary["sha256"][name]:
            raise ValueError("Pilot evidence changed")
        with (previous / name).open() as stream:
            contents.append([json.loads(line) for line in stream])
    return contents


def _duplicates(diagnostics, previous):
    previous_fingerprints = defaultdict(set)
    keys = ("sgf_sha256", "audit_sequence_sha256", "trajectory_sha256")
    for row in previous:
        for field in keys:
            if row.get(field):
                slot = previous_fingerprints[(field, row[field])]
                if row["status"] == "accepted":
                    slot.add(row["semantic_sha256"])
    for component in data_splits.duplicate_components(diagnostics):
        prior = [previous_fingerprints[(field, row[field])] for row in component for field in keys
                 if row.get(field) and (field, row[field]) in previous_fingerprints]
        if prior:
            accepted_semantics = set().union(*prior)
            if accepted_semantics and any(row.get("semantic_sha256") not in accepted_semantics
                                          for row in component):
                raise ValueError("Conflicting evidence for an immutable accepted pilot record")
            for row in component:
                row["reasons"].append("duplicate_of_pilot_record")
        elif len(component) > 1:
            conflict = any(row["reasons"] for row in component) or len(
                {row.get("semantic_sha256") for row in component}) != 1
            for row in component if conflict else component[1:]:
                row["reasons"].append("conflicting_duplicate_component" if conflict else "duplicate_copy")


def _sample(accepted):
    movers = {g for r in accepted for c, g in zip(("B", "W"), r["groups"])
              if c in r["eligible_colors"] and r["moves_by_color"][c]}
    return {
        "accepted": len(accepted),
        "eligible_moves": sum(r["eligible_moves"] for r in accepted),
        "mover_groups": len(movers),
        "participant_groups": len({g for r in accepted for g in r["groups"]}),
        "partnerships": len({tuple(sorted(r["groups"])) for r in accepted}),
    }


def _counts(rows):
    by_pair = {}
    for pair, targets in TARGETS.items():
        pair_rows = [row for row in rows if row.get("pair") == pair]
        accepted = [r for r in pair_rows if r["status"] == "accepted"]
        by_color = {c: _sample([r for r in accepted if r["stronger_color"] == c]) for c in targets}
        by_pair[pair] = {
            **_sample(accepted),
            "targets": targets,
            "candidates": len(pair_rows),
            "accepted_by_color": {c: sample["accepted"] for c, sample in by_color.items()},
            "by_color": by_color,
            "reasons": dict(Counter(reason for r in pair_rows for reason in r["reasons"])),
        }
    return by_pair


def evaluate(candidates, bundles, history, output, *, previous=None, carried=()):
    """Replay a frozen stage; an expansion must include the unchanged pilot prefix."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    candidates = list(candidates)
    if len({r["url"] for r in candidates}) != len(candidates):
        raise ValueError("Candidate source URLs must be unique")
    split = history["split"]
    groups = dict(history["groups"])
    discovered_groups = set()
    for row in candidates:
        for c in ("black", "white"):
            name = kgs_source.player(row[c])
            if name:
                try:
                    handle = kgs_eligibility.normalize_handle(name[0])
                except ValueError:
                    continue
                discovered_groups.add(groups.setdefault(handle, "kgs-handle:" + handle))
    bots = {g for h, g in groups.items() if "bot" in h or h in kgs_eligibility.HISTORICAL_BOT_HANDLES}
    exposure = kgs_eligibility.Exposure(
        kgs_eligibility.grouping_digest(groups), frozenset(discovered_groups - set(split["test_groups"])),
        frozenset(history["blocked_ids"]),
        frozenset(history["blocked_sgfs"]), frozenset(history["blocked_sequences"]), frozenset())
    result_map = history.get("archive_results", {})
    pilot_rows, pilot_records = _read_previous(previous) if previous else ([], [])
    if len(candidates) < len(pilot_rows):
        raise ValueError("Missing pilot candidate rows")
    for prior, row in zip(pilot_rows, candidates):
        if _candidate_evidence(row)[1] != prior["evidence_sha256"]:
            raise ValueError("Pilot candidate prefix changed")
        if "archive_result_sha256" in prior:
            result = row["result"] if "result" in row else result_map[row["url"]]
            if canonical_data.digest(result) != prior["archive_result_sha256"]:
                raise ValueError("Pilot archive result evidence changed")
    read_member = _bundle_reader()
    decisions = []
    limits = Counter()
    partners = Counter()
    earlier = [*carried, *pilot_rows]
    for row in earlier:
        if row["status"] == "accepted":
            limits[row["pair"], row["stronger_color"]] += 1
            partners[tuple(sorted(row["groups"]))] += 1
    with TemporaryDirectory(dir=output) as spool:
        for index, candidate in enumerate(candidates[len(pilot_rows):], len(pilot_rows)):
            row, pin = _candidate_evidence(candidate)
            context, reasons = _scope(row, groups, split, bots)
            diagnostic = {"index": index, "source_url": row["url"], "evidence_sha256": pin,
                          "stage_discovered": candidate["stage_discovered"], "actions": 0, **context}
            if row["url"] in exposure.source_ids:
                reasons.append("previous_or_owner_excluded_source")
            if not reasons:
                ref = bundles.get(row.get("archive_key", row["page_key"]).lower())
                if ref is None:
                    reasons.append("no_verified_archive")
                else:
                    row["result"] = candidate["result"] if "result" in candidate else result_map[row["url"]]
                    diagnostic["archive_result_sha256"] = canonical_data.digest(row["result"])
                    record, reasons = _inspect(row, ref, read_member, groups, exposure, split, diagnostic)
                    if record is not None:
                        (Path(spool) / str(index)).write_text(canonical_data.encoded(record))
            diagnostic["reasons"] = reasons
            decisions.append(diagnostic)
        _duplicates(decisions, earlier)
        with (output / "accepted.jsonl").open("x") as accepted:
            for record in pilot_records:
                _new_line(accepted, record)
            for row in decisions:
                if not row["reasons"]:
                    key = row["pair"], row["stronger_color"]
                    partnership = tuple(sorted(row["groups"]))
                    if limits[key] >= TARGETS[key[0]][key[1]]:
                        row["reasons"].append("color_or_pair_quota_filled")
                    elif partners[partnership] >= 2:
                        row["reasons"].append("partnership_quota_filled")
                    else:
                        record = json.loads((Path(spool) / str(row["index"])).read_text())
                        _new_line(accepted, {"source_url": row["source_url"], "role": row["role"],
                            "eligible_colors": row["eligible_colors"], "canonical_sha256": canonical_data.digest(record),
                            "record": record})
                        limits[key] += 1
                        partners[partnership] += 1
                row["status"] = "rejected" if row["reasons"] else "accepted"
    rows = pilot_rows + decisions
    with (output / "candidates.jsonl").open("x") as stream:
        for row in rows:
            _new_line(stream, row)
    by_pair = _counts(rows)
    discovered = Counter(r["stronger_color"] for r in (pilot_rows if previous else rows)
                         if r["status"] == "accepted" and r["pair"] == "6k-7k" and r["stage_discovered"])
    summary = {
        "schema": "rank_gap_intake_v1",
        "candidates": len(rows),
        "accepted_games": sum(cell["accepted"] for cell in by_pair.values()),
        "eligible_moves": sum(cell["eligible_moves"] for cell in by_pair.values()),
        "by_pair": by_pair,
        "by_role": {role: _sample([r for r in rows if r["status"] == "accepted" and r["role"] == role])
                    for role in ("train", "validation_development")},
        "gate_discovered_by_color": {c: discovered[c] for c in ("B", "W")},
        "gate": sum(discovered.values()) >= 5 and min(discovered["B"], discovered["W"]) >= 2,
        "reasons": dict(Counter(reason for row in rows for reason in row["reasons"])),
        "sha256": {name: cached.file_hash(output / name) for name in ("candidates.jsonl", "accepted.jsonl")},
    }
    with (output / "summary.json").open("x") as stream:
        _new_line(stream, summary)
    return summary
