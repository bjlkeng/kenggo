"""Append the released KGS training games to the original own-rank fitting rows."""

import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from kenggo import canonical_data, history_data
from kenggo.checkpoints import file_hash, json_hash, save_json
from kenggo.continuation_data import path, read, reference
from kenggo.encoding import INPUT_KEYS, apply_normalizer, array_schema
from kenggo.examples import ExampleConfig, LABEL_SCHEMA, examples_for_game
from kenggo.kgs_eligibility import grouping_digest
from kenggo.supervised import TrainingData


BASE_CONFIG = {
    "path": "runs/e2-own-rank-2026-12-01/target-rank-16-epoch00/config.json",
    "sha256": "169b5df0ccae0769e24f38403f7ee604e0e280b3d0e63d88aa8aef14448f68b8",
}
RELEASE = {
    "path": "manifests/e2_rank_gap_followup_v1.json",
    "sha256": "e782eab4a2d9fbd3a82aab9ecdbd080f94faacbffc94c264f89dd1fadbd49f0d",
}
ORIGINAL_ROWS = 3_999_997
NEW_ROWS = 17_840
BASE_KEYS = ("examples", "history_training", "normalizer", "split")
VERSION = "kgs_gap_retrain_data_v1"


def old_memberships(release):
    train, population, validation, supplement = release["before"]["sources"]
    cohorts = []
    for ref in (train, population, validation):
        filename = path(ref)
        if file_hash(filename) != ref["sha256"]:
            raise ValueError("Original membership file changed")
        urls = pq.read_table(filename, columns=["source_url"]).column(0).to_pylist()
        cohorts.append(set(urls))
        if len(cohorts[-1]) != len(urls):
            raise ValueError("Duplicate original membership")
    cohorts.append({r["source_url"] for r in read(supplement)["accepted"]
                    if r["membership"]["role"] == "validation_development"})
    all_urls = set.union(*cohorts)
    if len(cohorts[0]) != 18_126 or len(all_urls) != sum(map(len, cohorts)):
        raise ValueError("Original training and development membership is ambiguous")
    return cohorts[0], all_urls - cohorts[0]


def admitted_sources():
    release = read(RELEASE)
    old = read(release["prior_release"])
    refs = {Path(ref["path"]): ref for ref in old["local_evidence"]}
    first = Path("runs/e2-rank-gaps-2026-12-12")
    history = read(refs[first / "history.json"])
    summaries = [refs[first / "expansion-intake/summary.json"]]
    summaries.extend(read(wave)["intake"] for wave in release["waves"])
    old_train, old_dev = old_memberships(release)
    urls = set(history["blocked_ids"]) | old_train | old_dev
    sgfs = set(history["blocked_sgfs"])
    sequences = set(history["blocked_sequences"])
    train = []
    development = set()
    for ref in summaries:
        summary = read(ref)
        files = {name: path(ref).parent / name for name in ("accepted.jsonl", "candidates.jsonl")}
        if any(file_hash(f) != summary["sha256"][name] for name, f in files.items()):
            raise ValueError("Released decisions or canonical records changed")
        with files["candidates.jsonl"].open() as stream:
            accepted = {r["source_url"]: r for r in map(json.loads, stream)
                        if r["status"] == "accepted"}
        if len(accepted) != summary["accepted_games"]:
            raise ValueError("Released admissions differ from the intake summary")
        with files["accepted.jsonl"].open() as stream:
            for row in map(json.loads, stream):
                url = row["source_url"]
                decision = accepted.pop(url)
                sgf = decision["sgf_sha256"]
                fingerprints = {decision["trajectory_sha256"], decision["audit_sequence_sha256"]}
                if url in urls or sgf in sgfs or fingerprints & sequences:
                    raise ValueError("A new game duplicates an earlier or protected source")
                urls.add(url)
                sgfs.add(sgf)
                sequences.update(fingerprints)
                if row["role"] != decision["role"] or row["eligible_colors"] != decision["eligible_colors"]:
                    raise ValueError("The canonical record and admission disagree on fitting eligibility")
                if row["role"] == "validation_development":
                    development.add(url)
                elif row["role"] == "train":
                    train.append((row, decision))
                else:
                    raise ValueError("Unexpected membership in a released collection")
        if accepted:
            raise ValueError("Missing an admitted canonical record")
    if (len(train) != 87 or len(development) != 40
            or len(train) + len(old_train) != release["now"]["train"]
            or len(development) + len(old_dev) != release["now"]["development"]):
        raise ValueError("Training and development counts differ from the verified release")
    # The acquisition kept the original cut dates and reserved cohorts, and used
    # the grown training registry for handle resolution, as did the fitted model.
    split = {**history["split"], "grouping_sha256": grouping_digest(history["groups"])}
    return sorted(train, key=lambda item: item[0]["source_url"]), split, summaries, development


def training_membership(row, decision, split):
    record = row["record"]
    eligible = record["eligibility"]
    groups = [eligible[f"{side}_group"] for side in ("black", "white")]
    sides = [eligible[f"{side}_identity_valid"] for side in ("black", "white")]
    moves = len(record["actions"])
    played = date.fromisoformat(record["metadata"]["DT"])
    if (row["role"] != "train" or set(row["eligible_colors"]) != {"B", "W"}
            or not date(2025, 1, 1) <= played < date.fromisoformat(split["train_before"])
            or decision["groups"] != groups or len(set(groups)) != 2
            or set(groups).intersection(split["validation_groups"]) or set(groups).intersection(split["test_groups"])
            or decision["eligible_moves"] != moves or record["source"]["sgf_sha256"] != decision["sgf_sha256"]
            or record["trajectory_sha256"] != decision["trajectory_sha256"]
            or record["source"]["source_url"] != row["source_url"] or canonical_data.digest(record) != row["canonical_sha256"]
            or record["sealed_final"] or record["structural_exclusions"] or not record["replay_validated"]
            or record["metadata"]["KM"] != 6.5 or record["metadata"]["RU"] != "Japanese"):
        raise ValueError("A supplemental record violates the frozen training membership")
    return {"role": "train", "source_url": row["source_url"], "canonical_sha256": row["canonical_sha256"],
            "groups": groups, "identity_valid": sides, "exclusions": [], "adaptation_colors": [],
            "known_persona_colors": [c for c, valid in zip(("B", "W"), sides, strict=True) if valid],
            "policy_actions": moves, "value_actions": moves if record["recorded_value_supported"] else 0}


def prepare(run):
    base = read(BASE_CONFIG)["inputs"]
    settings = ExampleConfig(**read(base["examples"])["config"])
    train, split, summaries, development = admitted_sources()
    if split != read(base["split"])["plan"]:
        raise ValueError("The acquired games and the original checkpoint use different splits")
    metadata = []
    raw = {name: [] for name in (*INPUT_KEYS, *LABEL_SCHEMA)}
    games = []
    for row, decision in train:
        membership = training_membership(row, decision, split)
        start = ORIGINAL_ROWS + len(metadata)
        for inputs, labels, meta in examples_for_game(row["record"], membership, split, settings, komi_study=True):
            metadata.append(meta)
            for name, value in (*inputs.items(), *labels.items()):
                raw[name].append(value)
        stop = ORIGINAL_ROWS + len(metadata)
        games.append({"source_url": row["source_url"], "canonical_sha256": row["canonical_sha256"],
                      "sgf_sha256": decision["sgf_sha256"], "pair": decision["pair"],
                      "stronger_color": decision["stronger_color"], "rows": stop-start, "start": start, "stop": stop})
    if len(metadata) != NEW_ROWS:
        raise ValueError("The supplemental positions differ from the two sealed admission totals")
    schema = {**array_schema(settings.history), **LABEL_SCHEMA}
    arrays = {k: np.asarray(raw[k], dtype=dtype).reshape((len(metadata),) + shape)
              for k, (dtype, shape) in schema.items()}
    inputs = apply_normalizer({k: arrays[k] for k in INPUT_KEYS}, read(base["normalizer"]))
    inputs.update(history_data.history_arrays(metadata, arrays["action"],
                  expected_counts={g["source_url"]: g["rows"] for g in games}))
    directory = Path(run) / "data"
    directory.mkdir(parents=True, exist_ok=False)
    payload = directory / "supplement.npz"
    with payload.open("xb") as stream:
        np.savez_compressed(stream, **inputs, **{k: arrays[k] for k in LABEL_SCHEMA})
    row_keys = [r["row_key"] for r in metadata]
    manifest = {"schema": VERSION, "release": RELEASE, "prior_release": read(RELEASE)["prior_release"],
                "old_training_config": BASE_CONFIG, "base_inputs": {k: base[k] for k in BASE_KEYS},
                "intake_summaries": summaries, "base_rows": ORIGINAL_ROWS, "added_rows": NEW_ROWS,
                "total_rows": ORIGINAL_ROWS + NEW_ROWS, "training_games": 18_213,
                "development_games": 4_546, "added_development_excluded": len(development),
                "excluded_development_urls_sha256": json_hash(sorted(development)), "games": games,
                "supplement": reference(payload), "row_keys_sha256": json_hash(row_keys)}
    return save_json(directory / "additions.json", manifest)


def load_training(base_inputs, additions_ref):
    """Return the single original sampler population with the new games at its end."""
    manifest = read(additions_ref)
    frozen = read(BASE_CONFIG)["inputs"]
    if (manifest["schema"] != VERSION or manifest["release"] != RELEASE
            or manifest["base_rows"] != ORIGINAL_ROWS or manifest["added_rows"] != NEW_ROWS
            or manifest["total_rows"] != ORIGINAL_ROWS + NEW_ROWS or len(manifest["games"]) != 87
            or any(base_inputs[k]["sha256"] != frozen[k]["sha256"] or
                   manifest["base_inputs"][k] != frozen[k] for k in BASE_KEYS)):
        raise ValueError("Supplemental data does not belong to the original fit")
    base = history_data.load_training(base_inputs)
    if len(base) != ORIGINAL_ROWS:
        raise ValueError("Incorrect number of original positions")
    extra_keys = []
    for g in manifest["games"]:
        if g["start"] != len(base) + len(extra_keys) or g["stop"] != g["start"] + g["rows"] or g["rows"] < 1:
            raise ValueError("Supplemental game offsets are inconsistent")
        extra_keys.extend(canonical_data.digest([g["source_url"], ply]) for ply in range(g["rows"]))
    if (len(extra_keys) != NEW_ROWS or len(set(extra_keys)) != NEW_ROWS
            or not set(extra_keys).isdisjoint(base.row_keys)
            or json_hash(extra_keys) != manifest["row_keys_sha256"]):
        raise ValueError("Supplemental row identities changed or overlap original training")
    payload = manifest["supplement"]
    if file_hash(path(payload)) != payload["sha256"]:
        raise ValueError("Supplemental training tensors changed")
    # Extend one array at a time so the loader only needs one full-size scratch array.
    with np.load(path(payload), allow_pickle=False) as extra:
        if set(extra.files) != set(base.inputs) | set(base.labels):
            raise ValueError("Supplemental tensors have unexpected fields")
        for group in (base.inputs, base.labels):
            for name, old in group.items():
                suffix = extra[name]
                if suffix.shape != (NEW_ROWS,) + old.shape[1:] or suffix.dtype != old.dtype:
                    raise ValueError(f"Supplemental rows disagree with the original {name} schema")
                combined = np.concatenate((old, suffix))
                combined.flags.writeable = False
                group[name] = combined
    split_sha = json_hash({"base_split": base.split_sha256, "added_membership": manifest["games"]})
    return TrainingData(base.inputs, base.labels, base.row_keys + tuple(extra_keys),
                        additions_ref["sha256"], base.normalizer_sha256, split_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    print(prepare(parser.parse_args().run))
