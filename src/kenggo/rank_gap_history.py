"""Read the frozen history used to admit fresh KGS rank-pair games."""

import hashlib
import json
import re
from itertools import chain
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from kenggo.kgs_eligibility import grouping_digest


ROOT = Path(__file__).resolve().parents[2]
VALIDATION = "runs/e2-validation-gap-2026-11-24/production/worker/source-work"
GROWTH = "runs/e2-progressive-2026-11-21/tier1-growth/worker/dataset/summary.json"
SPLIT = "manifests/e1_split_config_v2.json"
OWNER = "manifests/e1_manual_review_v1.json"
SEALED = "runs/e1-kgs-final-sealed-2026-11-11/sealed_index.json"
PREPARATION = "runs/e3-history-2026-11-29/preparation/worker/summary.json"
DIAGNOSTICS = "runs/e2-rank-diagnostics-2026-12-02/frozen-inputs-v1.json"
CALIBRATION = "runs/e4-kyu-calibration-2026-12-03/sample.json"
OPENINGS = "runs/e4-joint-calibration-2026-12-06/deck.json"
PINS = {
    GROWTH: "0c4a3f893f99e9153d2f12809366b027e8fe73ceb31c8c802b70c54cba0b623c",
    SPLIT: "7138209f96063af222976b48cfd6ae1176c00eb75c93dd0186c9513965162917",
    OWNER: "44fc41edd839f53745bf28a8c315ef94b2e78e5ee3f049bcda491b9903b9b5dd",
    SEALED: "168010f08ad33256a6dcd9e8e268861fb41d9b02adc742dcd88697edf677a6ef",
    f"{VALIDATION}/summary.json": "d049b5fc9a001971213e6fb6e62d961c7356581d5cadcb2cc27dd974d156b092",
    f"{VALIDATION}/exposure.json": "03b43452bea8826a88b8dfe0c7d4b776f0630231e3c00e736b0261e119136863",
    PREPARATION: "ebad166418f5015936ececac630876f39fbc01f7d08ac6aae89e78a0fedf0987",
    DIAGNOSTICS: "7baaed9af6df2436b80908be002397a94cf57fdeb2ad91b09d0e2a524e3b9516",
    CALIBRATION: "e69f3c60db89df903499ad28826b13b67055eaf8fe766242f5024d2840262c69",
    OPENINGS: "0ddf463723a331a7ea400f371fc0f6997a0f188f9f9f12fe4cf16d97b7aba9bf",
}
REQUEST_LOGS = {
    "e1-kgs-audit-2026-11-10": "a0be9df1127744a1af1b3ef411e7b3ded78ea2fcdac2361216b0d30b2c3f9255",
    "e1-kgs-audit-2026-11-10-v2": "1b1df41e7cb6037275962d56a384bde0e33416b165da35604a6d80f99b53b262",
    "e1-kgs-audit-2026-11-10-v3": "d2c0fc1cc19cb55f7546f69036a4a1e2109284458ef69aad525eb8985a9267da",
    "e1-kgs-audit-2026-11-10-v4": "b90ab9c0fe2ccaaab291176c3d9ba6c9b1e4ae0fc04ec085912c35b75f84b415",
    "e1-kgs-final-sealed-2026-11-11": "82bc7f204f046aa87821effc135be71e04e62ba768f404caa44acf4e260da331",
    "e2-data-collection-2026-11-14": "edbc0d3b136110a82faa52a3b5b58ce77ee39f9d700c7548e0276a00711644d1",
    "e2-rank-collection-2026-11-15": "e5504a35264dc3aeae08040b11a087b27437409b92945e6dc1ef6286bea6d8bb",
    "e2-rank-continuation-2026-11-15": "d61f3c1f5b1839b57f84e2bf004cbffce9038240ba35df7660ba5389befe29e0",
    VALIDATION.removeprefix("runs/"): "e7b4eae8891bf5c5cea0ad581b77ec9e15405c0d4de4ca83ba31653910e23359",
}


def _prior_inspections(older_exposure, latest_exposure, dormant, observed):
    # Growth logged even the source IDs it never opened. Later exposure inherited those IDs.
    return observed | set(older_exposure) | (set(latest_exposure) - dormant)


def _archive_request(url):
    parsed = urlsplit(url)
    if parsed.hostname != "www.gokgs.com":
        return None
    if parsed.path == "/gameArchives.jsp":
        query = parse_qs(parsed.query)
        if query.get("year") != ["2025"] or not {"user", "month"} <= query.keys():
            return None
        handle, month = query["user"][0], query["month"][0]
        kind = "page"
    else:
        match = re.fullmatch(r"/servlet/archives/[^/]+/([a-zA-Z0-9]+)-all-2025-(\d+)\.zip", parsed.path)
        if not match:
            return None
        handle, month = match.groups()
        kind = "bundle"
    if not re.fullmatch(r"[A-Za-z0-9]+", handle) or not month.isdigit() or not 1 <= int(month) <= 12:
        return None
    return f"{handle.lower()}-2025-{int(month):02d}", kind


def _monthly_cache(folder, journal, months, bundles):
    cached = {p.stem.lower(): p for p in folder.glob("*.zip")}
    for line in journal.splitlines():
        receipt = json.loads(line)
        request = _archive_request(receipt["url"])
        if request is None:
            continue
        month, kind = request
        months.add(month)
        if (kind != "bundle" or month in bundles or month not in cached or int(month[-2:]) > 10
                or receipt.get("status") != 200 or "error" in receipt):
            continue
        archive = cached[month]
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != receipt["sha256"]:
            raise ValueError(f"Cached monthly archive differs from its receipt: {month}")
        bundles[month] = {"path": str(archive), "sha256": digest}


def build_history():
    """Load metadata, request receipts and bundle hashes without opening historical game members."""
    pins = {}

    def checked(ref, *, raw=False):
        if isinstance(ref, str):
            ref = {"path": ref, "sha256": PINS[ref]}
        path = (ROOT / ref["path"]).resolve()
        relative = str(path.relative_to(ROOT))
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != ref["sha256"]:
            raise ValueError(f"Changed rank-gap history input: {relative}")
        pins[relative] = ref["sha256"]
        return data if raw else json.loads(data)

    growth = checked(GROWTH)
    sources = checked(growth["sources"])
    parent = checked(growth["parent_summary"])
    split = checked(SPLIT)
    groups = checked(growth["artifacts"]["groups"])
    if sources["groups"] != groups:
        raise ValueError("The original acquisition and fit disagree on account groups")
    observed, sgfs, sequences, canonical, sealed_ids = set(), set(), set(), set(), set()
    indices = []
    for summary in (parent, growth):
        artifacts = summary["artifacts"]
        index = checked(artifacts["base_index"])
        indices.append(index)
        memberships = checked(artifacts["split_manifest"])
        if any(memberships["plan"][k] != split[k] for k in split if k != "grouping_sha256"):
            raise ValueError("The original date or held-out account boundaries changed")
        if summary is growth and grouping_digest(groups) != memberships["plan"]["grouping_sha256"]:
            raise ValueError("The grown split and account groups disagree")
        sealed_ids.update(memberships["sealed_source_ids"])
        observed.update(index.get("processed_source_ids", ()))
        canonical.update(row["canonical_sha256"] for row in index["records"])

    planned = {item["archive_row"]["url"] for item in sources["candidates"]}
    processed = set(indices[-1]["processed_source_ids"])
    dormant = set(growth["unprocessed_source_ids"])
    if planned != processed | dormant or processed & dormant or len(dormant) != growth["source_unattempted"]:
        raise ValueError("Cannot distinguish opened games from unprocessed source listings")
    supplement = checked(f"{VALIDATION}/summary.json")
    indexed_rows = (row for index in indices for name in ("records", "rejected", "study_rejections")
                    for row in index.get(name, ()))
    for row in chain(indexed_rows, supplement["accepted"], supplement["rejected"], checked(OWNER)["excluded_games"]):
        observed.add(row["source_url"])
        if row.get("sgf_sha256"):
            sgfs.add(row["sgf_sha256"])
        for field in ("audit_sequence_sha256", "trajectory_sha256"):
            if row.get(field):
                sequences.add(row[field])
    earlier_exposure = checked(parent["artifacts"]["exposure"])
    latest_exposure = checked(f"{VALIDATION}/exposure.json")
    for exposure in (earlier_exposure, latest_exposure):
        sgfs.update(exposure["sgf_hashes"])
        sequences.update(exposure["sequence_hashes"])

    # Read the sealed inventory's opaque identities only, including exact-byte hashes.
    reservation = checked(SEALED, raw=True)
    reserved_urls = {v.decode() for v in re.findall(rb'"source_url"\s*:\s*"([^"]+)"', reservation)}
    reserved_sgfs = re.findall(rb'"sgf_sha256"\s*:\s*"([0-9a-f]{64})"', reservation)
    if reserved_urls != sealed_ids or len(reserved_sgfs) != len(sealed_ids):
        raise ValueError("The sealed inventory disagrees with the old split")
    sgfs.update(v.decode() for v in reserved_sgfs)
    blocked = _prior_inspections(earlier_exposure["source_ids"], latest_exposure["source_ids"],
                                 dormant, observed | sealed_ids)

    preparation = checked(PREPARATION)
    used = {}
    for label, ref in {"train_monitor": preparation["train_monitor"], "stopping": preparation["epoch_validation"],
                       **preparation["assessments"]}.items():
        ids = set(checked(ref)["source_ids"])
        if not ids <= blocked:
            raise ValueError(f"Historical {label} games escaped the exclusion list")
        used[label] = len(ids)
    diagnostic = {row["game"] for row in checked(DIAGNOSTICS)["dev"]}
    agreement = {row["game"] for rank in checked(CALIBRATION)["ranks"].values() for row in rank["positions"]}
    if not (diagnostic | agreement) <= canonical:
        raise ValueError("Move-prediction diagnostic games are missing from canonical history")
    deck = checked(OPENINGS)
    openings = deck["openings"] + checked(deck["old_deck"])["openings"]
    if any(r["sgf_sha256"] not in sgfs or r["canonical_sha256"] not in canonical for r in openings):
        raise ValueError("A historical opening game is missing from canonical history")
    used.update(diagnostic_games=len(diagnostic), human_agreement_games=len(agreement), opening_games=len(openings))

    months, bundles = set(), {}
    for directory, pin in REQUEST_LOGS.items():
        folder = ROOT / "runs" / directory
        journal = checked({"path": str(folder / "requests.jsonl"), "sha256": pin}, raw=True)
        _monthly_cache(folder, journal, months, bundles)
    return {"groups": groups, "split": split, "blocked_ids": sorted(blocked),
            "blocked_sgfs": sorted(sgfs), "blocked_sequences": sorted(sequences),
            "excluded_account_months": sorted(months), "cached_bundles": bundles,
            "provenance": {"inputs": pins, "historical_sample_games": used,
                           "unopened_train_ids": len(dormant - blocked), "reserved_ids": len(sealed_ids)}}
