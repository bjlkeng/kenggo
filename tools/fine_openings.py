"""Deal new eight-move starts from the exposed November 15 development games."""

from collections import Counter

import numpy as np
import pyarrow.parquet as pq

from kenggo.go import Game, PASS, RULES
from kyu_cross_rank_runtime import fingerprint, read
from kyu_joint_schedule import IDENTITIES, ROOT, digest, make_slots
from kyu_selfplay_openings import PLIES, SAMPLE, SCOPES, dihedral_key


DOMAIN = "fine-search-development-openings-20261215-v1"
PAIRS = {"screen": 16, "refine": 32, "confirm": 100}
COLLECTION = {"path": "manifests/e2_rank_collection_v1.json",
              "sha256": "fad0e8fb87a7a18d6eea6c87c950866fe654070aa2e428df31ee1ceb02419234"}
LIGHT = {"path": "runs/e4-scratch-light-calibration-2026-12-13/design.json",
         "sha256": "0206f2a0c1315a65ad31e9c61b2b26680573558687ce9ab2452377bb68bdcb87"}
SCRATCH = {"path": "manifests/e2_rank_gap_scratch_inputs_v1.json",
           "sha256": "c23ebc45d5971af028b1fba42870859c717fc6e15f91e7c7be249fdb0e8f5511"}
PROGRESSIVE = {"path": "manifests/e2_progressive_training_v1.json",
               "sha256": "559215eb6573ca50a82bd644a00b6c80a8237d68982343f042b6a4d9bc5da37f"}


def _read(ref):
    return read(ROOT / ref["path"], ref["sha256"])


def _checked(path, pin):
    if fingerprint(path) != pin:
        raise ValueError(f"Development input differs from its pin: {path}")
    return path


def _opening(scope, rows, actions):
    if (scope not in SCOPES or len(rows) != PLIES + 1 or actions.shape != (PLIES,)
            or not np.issubdtype(actions.dtype, np.integer)):
        raise ValueError("Expected eight moves and the following development position")
    first = rows[0]
    source = first["source_url"]
    game = Game.new(komi_halfpoints=13)
    moves = actions.tolist()
    for ply, row in enumerate(rows):
        if (row["role"] != scope.removesuffix("_komi13") or row["komi_halfpoints"] != 13
                or row["source_url"] != source or row["ply"] != ply or row["row_key"] != digest([source, ply])
                or row["sgf_sha256"] != first["sgf_sha256"] or row["canonical_sha256"] != first["canonical_sha256"]
                or row["state_sha256"] != game.snapshot or row["mover"] != game.position.to_play):
            raise ValueError("Opening differs from the recorded development history")
        if ply < PLIES:
            if moves[ply] == PASS:
                return None
            game = game.play(row["mover"], moves[ply])
    return {"cohort": scope, "actions": moves, "snapshot": game.snapshot, "source_id_sha256": digest(source),
            "sgf_sha256": first["sgf_sha256"], "canonical_sha256": first["canonical_sha256"],
            "d4_sha256": digest(dihedral_key(moves))}


def _evaluation(ref, scope, purpose):
    manifest = _read(ref)
    if (scope not in SCOPES or manifest["role"] != scope.removesuffix("_komi13")
            or manifest["purpose"] != purpose or manifest.get("fixture_only", False)):
        raise ValueError("Unexpected development evaluation")
    arrays = manifest["arrays"]
    with np.load(_checked(ROOT / arrays["path"], arrays["sha256"]), allow_pickle=False) as data:
        actions = data["action"]
    rows = manifest["rows"]
    if actions.shape != (len(rows),):
        raise ValueError("Evaluation actions and positions do not align")
    starts = [i for i, row in enumerate(rows) if row["ply"] == 0]
    if (len(starts) != len(manifest["source_ids"])
            or {rows[i]["source_url"] for i in starts} != set(manifest["source_ids"])):
        raise ValueError("Evaluation game boundaries changed")
    games = [(i, end) for i, end in zip(starts, starts[1:] + [len(rows)], strict=True)
             if rows[i]["komi_halfpoints"] == 13]
    prefixes = [_opening(scope, rows[i:i + PLIES + 1], actions[i:i + PLIES]) for i, end in games if end - i > PLIES]
    return [row for row in prefixes if row is not None], len(games) - len(prefixes)


def _exclusions():
    light, scratch = _read(LIGHT), _read(SCRATCH)
    refs = light["sources"]
    sample = _read(SAMPLE)
    joint = _read(refs["joint_deck"])
    original = _read(refs["original_deck"])
    prior = _read(refs["joint_freeze"])
    slots = make_slots(prior, "confirm", ["direct_light"], 50, offset=4)
    if (digest(light["openings"]) != light["deck_sha256"] or refs["development_sample"] != SAMPLE
            or original["source_sample"] != SAMPLE or joint["sample"] != SAMPLE
            or joint["openings"] != prior["openings"] or scratch["shared_schedule"] != refs["scratch_schedule"]
            or digest(slots) != scratch["full_slots_sha256"]
            or [s["id"] for s in slots] != _read(scratch["shared_schedule"])["slots"]):
        raise ValueError("Previous opening decks or scratch schedule changed")
    assessments = sample["assessment_manifests"]
    assessed = [row for scope in SCOPES for row in _evaluation(assessments[scope], scope, "assessment")[0]]
    by_source = {row["source_id_sha256"]: row for row in assessed}
    for row in original["openings"] + joint["openings"] + light["openings"]:
        expected = by_source.get(row["source_id_sha256"])
        if expected is None or any(row[key] != value for key, value in expected.items()):
            raise ValueError("Previous opening does not reproduce from its assessment")
    stopping = {"progressive": _read(PROGRESSIVE)["data"]["stopping"],
                "scratch": scratch["training_sources"]["epoch_validation"]}
    validation, short = {}, {}
    for name, ref in stopping.items():
        validation[name], short[name] = _evaluation(ref, SCOPES[1], "epoch_validation")
    sources = {"scratch_light_design": LIGHT, "scratch_inputs": SCRATCH, "progressive": PROGRESSIVE,
               "development_sample": SAMPLE, "assessments": assessments, "stopping": stopping,
               "original_deck": refs["original_deck"], "joint_deck": refs["joint_deck"],
               "joint_freeze": refs["joint_freeze"], "scratch_schedule": scratch["shared_schedule"]}
    audit = {"assessment_prefixes": dict(Counter(r["cohort"] for r in assessed)),
             "stopping_prefixes": {k: len(v) for k, v in validation.items()},
             "stopping_too_short": short,
             "prior_scratch_blocks": len({s["opening"] for s in slots}),
             "prior_scratch_light_blocks": len(light["openings"])}
    return assessed + validation["progressive"] + validation["scratch"], sources, audit


def _candidates(scope, members, examples, first, directory, sgfs):
    if scope not in SCOPES:
        raise ValueError("Expected a development cohort")
    role = scope.removesuffix("_komi13")
    shards = examples["artifacts"][role]
    size = examples["config"]["shard_size"]
    # Each November 15 addition starts its own shard, even after a short game.
    starts = []
    for member in members:
        n = member["policy_actions"]
        if (member["role"] != role or member["exclusions"] or member["actions"] != n
                or shards[first]["rows"] != min(n, size)):
            raise ValueError("Development membership and shards disagree")
        if n > PLIES:
            starts.append((member, first))
        first += (n + size - 1) // size
    if first != len(shards):
        raise ValueError("Unaccounted development shards")

    def order(item):
        return digest([DOMAIN, scope, item[0]["source_url"]])

    for member, index in sorted(starts, key=order):
        shard = shards[index]
        stem = f"{role}/{index:05d}"
        if shard["metadata"] != stem + ".parquet" or shard["arrays"] != stem + ".npz":
            raise ValueError("Expected a role-specific development shard")
        metadata = _checked(directory / shard["metadata"], shard["metadata_sha256"])
        rows = next(pq.ParquetFile(metadata).iter_batches(batch_size=PLIES + 1, use_threads=False)).to_pylist()
        if (rows[0]["source_url"] != member["source_url"] or rows[0]["sgf_sha256"] not in sgfs
                or rows[0]["canonical_sha256"] != member["canonical_sha256"]):
            raise ValueError("Opening is outside the exposed development membership")
        path = _checked(directory / shard["arrays"], shard["arrays_sha256"])
        with np.load(path, allow_pickle=False) as data:
            column = examples["scalars"].index("mover_komi")
            if not data["policy_valid"][:PLIES].all() or not data["scalar_valid"][:PLIES + 1, column].all():
                raise ValueError("Opening contains masked actions or komi")
            for row, value in zip(rows, data["scalars"][:PLIES + 1, column], strict=True):
                row["komi_halfpoints"] = (-2 if row["mover"] == "B" else 2) * value
            opening = _opening(scope, rows, data["action"][:PLIES])
        if opening is not None:
            yield opening


def _deal(streams, excluded, pairs=PAIRS, *, population_only=()):
    seen = {key: {row[key] for row in excluded} for key in IDENTITIES}
    deck = []
    for stage, count in pairs.items():
        for i in range(count):
            scope = SCOPES[0 if stage in population_only else i % 2]
            for row in streams[scope]:
                if row["cohort"] != scope:
                    raise ValueError("Wrong development cohort")
                if all(row[key] not in seen[key] for key in IDENTITIES):
                    break
            else:
                raise ValueError(f"Too few unused openings in {scope}")
            for key in IDENTITIES:
                seen[key].add(row[key])
            deck.append({**row, "opening": len(deck) + 1, "stage": stage, "prior_joint_opening": None})
    return deck


def build_deck(*, pairs=PAIRS, additional=(), population_only=()) -> dict:
    excluded, sources, audit = _exclusions()
    excluded.extend(additional)
    release = _read(COLLECTION)
    refs = release["artifacts"]
    examples = _read(refs["examples_manifest"])
    split = _read(refs["split_manifest"])
    exposed = _read(refs["exposure"])
    parent = _read(examples["derivation"]["parent_examples"])
    if (examples["fixture_only"] or examples["rules"] != RULES
            or examples["split_sha256"] != refs["split_manifest"]["sha256"]
            or split["exposure_sha256"] != digest(exposed)
            or not release["checks"]["complete_games"] or not release["checks"]["legal_policy_labels"]):
        raise ValueError("Expected verified 6.5-komi development games")
    allowed = set(exposed["source_ids"]) - set(split["sealed_source_ids"])
    sgfs = set(exposed["sgf_hashes"])
    directory = (ROOT / refs["examples_manifest"]["path"]).parent
    streams, added, short = {}, {}, {}
    for scope in SCOPES:
        role = scope.removesuffix("_komi13")
        name = role + ".parquet"
        path = (ROOT / refs["split_manifest"]["path"]).with_name(name)
        members = pq.ParquetFile(_checked(path, split["membership_sha256"][name])).read(use_threads=False).to_pylist()
        members = members[release["counts"]["old"][role]["games"]:]
        if (len(members) != release["counts"]["new"][role]["games"]
                or any(m["source_url"] not in allowed for m in members)):
            raise ValueError("Unexpected or unexposed development source")
        added[scope] = len(members)
        short[scope] = sum(m["policy_actions"] <= PLIES for m in members)
        first = len(parent["artifacts"][role])
        if examples["artifacts"][role][:first] != parent["artifacts"][role]:
            raise ValueError("Earlier shards changed before the November 15 additions")
        streams[scope] = _candidates(scope, members, examples, first, directory, sgfs)
    deck = _deal(streams, excluded, pairs, population_only=population_only)
    sources.update(collection=COLLECTION, parent_examples=examples["derivation"]["parent_examples"],
                   **{k: refs[k] for k in ("examples_manifest", "split_manifest", "exposure")})
    prior = {k: {row[k] for row in excluded} for k in IDENTITIES}
    audit.update(domain=DOMAIN, development_additions=added, development_too_short=short,
                 excluded_prior_games=len(excluded), excluded_prior_blocks=len(prior["d4_sha256"]),
                 prior_overlap=sum(any(row[k] in prior[k] for k in IDENTITIES) for row in deck),
                 selected_by_stage={stage: dict(Counter(r["cohort"] for r in deck if r["stage"] == stage))
                                    for stage in pairs})
    return {"sources": sources, "opening_audit": audit, "openings": deck, "deck_sha256": digest(deck)}
