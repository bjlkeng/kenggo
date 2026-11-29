"""Pinned prior-move sidecars over unchanged continuation examples."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from kenggo import continuation_data as base_data
from kenggo.canonical_data import digest
from kenggo.checkpoints import file_hash, save_json
from kenggo.data_splits import read_membership
from kenggo.examples import read_shards
from kenggo.supervised import TrainingData


HISTORY = 64
SIDECAR_VERSION = "history_sidecar_v1"
DIAGNOSTIC_VERSION = "history_diagnostic_v1"
PREPARATION_VERSION = "history_preparation_v1"
HISTORY_FIELDS = {"history_actions": np.dtype("int16"), "history_colors": np.dtype("int8"),
                  "history_valid": np.dtype("bool")}
ROW_FIELDS = ("source_url", "canonical_sha256", "sgf_sha256", "role", "ply", "mover", "row_key")
ASSESSMENTS = {f"{role}_komi{komi}" for role in ("population_development", "validation_development")
               for komi in (1, 13)}


def _row_digest(keys):
    value = sha256()
    for key in keys:
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("History rows require canonical row keys")
        value.update(key.encode("ascii") + b"\n")
    return value.hexdigest()


def _same_ref(left, right):
    return base_data.path(left) == base_data.path(right) and left["sha256"] == right["sha256"]


def history_arrays(rows, actions, *, expected_counts=None, check_budget=lambda: None):
    """Recover strictly earlier actions in each complete, admitted game."""
    check_budget()
    actions = np.asarray(actions)
    if (not rows or actions.shape != (len(rows),) or actions.dtype != np.dtype("int16")
            or ((actions < 0) | (actions > 361)).any()):
        raise ValueError("History requires nonempty valid action labels aligned with rows")
    games, identities, keys = {}, {}, set()
    for index, row in enumerate(rows):
        if index % 8192 == 0:
            check_budget()
        if (not isinstance(row, dict) or not set(ROW_FIELDS) <= row.keys()
                or not isinstance(row["source_url"], str) or not row["source_url"]
                or type(row["ply"]) is not int or row["ply"] < 0 or row["mover"] not in ("B", "W")
                or row["role"] not in base_data.ALLOWED
                or any(not isinstance(row[field], str) or len(row[field]) != 64
                       or any(c not in "0123456789abcdef" for c in row[field])
                       for field in ("canonical_sha256", "sgf_sha256"))
                or row["row_key"] != digest([row["source_url"], row["ply"]])
                or row["row_key"] in keys):
            raise ValueError("History row identity, role, ply or uniqueness is invalid")
        keys.add(row["row_key"])
        source = row["source_url"]
        identity = (row["canonical_sha256"], row["sgf_sha256"], row["role"])
        if source in identities and identities[source] != identity:
            raise ValueError("A history game changed source identity or role")
        identities[source] = identity
        games.setdefault(source, []).append(index)
    if expected_counts is not None and Counter({source: len(indices) for source, indices in games.items()}) != Counter(expected_counts):
        raise ValueError("History must contain every action of the declared complete games")
    result = {name: np.empty((len(rows), HISTORY), dtype=dtype) for name, dtype in HISTORY_FIELDS.items()}
    offsets = np.arange(-HISTORY, 0)
    for indices in games.values():
        check_budget()
        indices = np.asarray(indices, dtype=np.int64)
        plies = np.asarray([rows[index]["ply"] for index in indices], dtype=np.int64)
        order = np.argsort(plies, kind="stable")
        indices, plies = indices[order], plies[order]
        if not np.array_equal(plies, np.arange(len(indices))):
            raise ValueError("History requires contiguous game plies starting at zero")
        colors = np.asarray([1 if rows[index]["mover"] == "B" else -1 for index in indices], dtype=np.int8)
        if colors[0] != 1 or np.any(colors[1:] == colors[:-1]):
            raise ValueError("History game colors differ from ordinary alternating play")
        previous = plies[:, None] + offsets
        valid = previous >= 0
        selected = previous.clip(min=0)
        result["history_actions"][indices] = np.where(valid, actions[indices[selected]], -1)
        result["history_colors"][indices] = np.where(valid, np.where(colors[selected] == colors[:, None], 1, -1), 0)
        result["history_valid"][indices] = valid
    check_budget()
    for array in result.values():
        array.flags.writeable = False
    return result


def _write_sidecar(output, base, role, rows, actions, *, fixture_only, expected_counts=None,
                   check_budget=lambda: None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    arrays = history_arrays(rows, actions, expected_counts=expected_counts, check_budget=check_budget)
    check_budget()
    with (output / "arrays.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    check_budget()
    manifest = {"version": SIDECAR_VERSION, "history_length": HISTORY, "fixture_only": fixture_only,
                "base": base, "role": role, "rows": len(rows),
                "row_keys_sha256": _row_digest(row["row_key"] for row in rows),
                "source_count": len({row["source_url"] for row in rows}),
                "arrays": base_data.reference(output / "arrays.npz")}
    save_json(output / "manifest.json", manifest)
    return base_data.reference(output / "manifest.json")


def _load_sidecar(ref, base, role, keys, *, fixture_only):
    manifest = base_data.read(ref)
    if (set(manifest) != {"version", "history_length", "fixture_only", "base", "role", "rows",
                          "row_keys_sha256", "source_count", "arrays"}
            or manifest["version"] != SIDECAR_VERSION or manifest["history_length"] != HISTORY
            or type(fixture_only) is not bool or manifest["fixture_only"] is not fixture_only
            or not _same_ref(manifest["base"], base) or manifest["role"] != role
            or manifest["rows"] != len(keys) or manifest["row_keys_sha256"] != _row_digest(keys)
            or type(manifest["source_count"]) is not int or not 0 < manifest["source_count"] <= len(keys)):
        raise ValueError("History sidecar changed its base sample, role or row order")
    arrays_ref = manifest["arrays"]
    if file_hash(base_data.path(arrays_ref)) != arrays_ref["sha256"]:
        raise ValueError("History arrays differ from their pin")
    with np.load(base_data.path(arrays_ref), allow_pickle=False) as saved:
        if set(saved.files) != set(HISTORY_FIELDS):
            raise ValueError("History sidecar contains unexpected arrays")
        arrays = {name: saved[name] for name in HISTORY_FIELDS}
    for name, dtype in HISTORY_FIELDS.items():
        if arrays[name].shape != (len(keys), HISTORY) or arrays[name].dtype != dtype:
            raise ValueError("History sidecar shape or dtype changed")
    for start in range(0, len(keys), 8192):
        actions, colors, valid = (arrays[name][start:start + 8192] for name in HISTORY_FIELDS)
        if (np.any((~valid) & ((actions != -1) | (colors != 0)))
                or np.any(valid & ((actions < 0) | (actions > 361) | ((colors != -1) & (colors != 1))))
                or np.any(valid[:, :-1] & ~valid[:, 1:])):
            raise ValueError("History padding, actions, colors or right alignment changed")
    for array in arrays.values():
        array.flags.writeable = False
    return arrays


def load_training(inputs, *, fixture_only=False):
    base = base_data.load_training({key: value for key, value in inputs.items() if key != "history_training"},
                                  fixture_only=fixture_only)
    arrays = _load_sidecar(inputs["history_training"], inputs["examples"], "train", base.row_keys,
                           fixture_only=fixture_only)
    return TrainingData({**base.inputs, **arrays}, base.labels, base.row_keys, base.examples_sha256,
                        base.normalizer_sha256, base.split_sha256)


def load_diagnostic(ref, purpose, normalizer_sha256, *, fixture_only=False):
    from kenggo.continuation_training import load_diagnostic as load_base
    wrapper = base_data.read(ref)
    if (wrapper.get("version") != DIAGNOSTIC_VERSION or wrapper.get("history_length") != HISTORY
            or type(fixture_only) is not bool or wrapper.get("fixture_only") is not fixture_only):
        raise ValueError("History diagnostic requires its own wrapper and fixture contract")
    original = base_data.read(wrapper["base"])
    if (original.get("version") != base_data.DIAGNOSTIC_VERSION
            or wrapper != {**original, "version": DIAGNOSTIC_VERSION, "base": wrapper["base"],
                           "history_sidecar": wrapper["history_sidecar"], "history_length": HISTORY,
                           "fixture_only": fixture_only}):
        raise ValueError("History wrapper changed the frozen diagnostic fields")
    base = load_base(wrapper["base"], purpose, normalizer_sha256, fixture_only=fixture_only)
    arrays = _load_sidecar(wrapper["history_sidecar"], wrapper["base"], original["role"],
                           tuple(row["row_key"] for row in base.rows), fixture_only=fixture_only)
    return replace(base, inputs={**base.inputs, **arrays}, sha256=ref["sha256"])


def _wrap_diagnostic(ref, output, normalizer_sha256, *, fixture_only, check_budget):
    from kenggo.continuation_training import load_diagnostic as load_base
    check_budget()
    original = base_data.read(ref)
    base = load_base(ref, original["purpose"], normalizer_sha256, fixture_only=fixture_only)
    if not base.labels["policy_valid"].all():
        raise ValueError("History diagnostics require all moves of complete games")
    sidecar = _write_sidecar(Path(output) / "history", ref, original["role"], base.rows,
        base.labels["action"], fixture_only=fixture_only,
        expected_counts=Counter(row["source_url"] for row in base.rows), check_budget=check_budget)
    wrapper = {**original, "version": DIAGNOSTIC_VERSION, "base": ref, "history_sidecar": sidecar,
               "history_length": HISTORY, "fixture_only": fixture_only}
    save_json(Path(output) / "manifest.json", wrapper)
    return base_data.reference(Path(output) / "manifest.json")


def prepare(base_preparation_ref, inputs, output, *, fixture_only=False, check_budget=lambda: None):
    """Attach common histories to one already admitted policy preparation."""
    check_budget()
    original = base_data.read(base_preparation_ref)
    if (original.get("schema") != "policy_preparation_v1" or original.get("status") != "completed"
            or original.get("protected_targets_decoded") is not False
            or original.get("selection_uses_targets_or_predictions") is not False
            or original.get("training_performed") is not False
            or not fixture_only and set(original["assessments"]) != ASSESSMENTS):
        raise ValueError("History preparation requires a completed, closed-target policy preparation")
    manifest, _ = base_data.validate_lineage(inputs, fixture_only=fixture_only)
    _, members = read_membership(base_data.path(inputs["split"]).parent, inputs["split"]["sha256"])
    training = {row["source_url"]: row for row in members["train"]}
    if (len(training) != len(members["train"])
            or any(row["exclusions"] or row["actions"] != row["policy_actions"] for row in training.values())):
        raise ValueError("History fitting requires complete admitted training games")
    expected = {source: row["actions"] for source, row in training.items()}
    if (original["counts"]["fitting_rows"] != sum(expected.values())
            or original["counts"]["fitting_games"] != len(expected)
            or manifest["counts"]["train"]["examples"] != sum(expected.values())):
        raise ValueError("History preparation changed the frozen fitting sample")
    rows, actions = [], []
    for arrays, metadata in read_shards(base_data.path(inputs["examples"]).parent,
            inputs["examples"]["sha256"], "train", komi_study=True):
        check_budget()
        if not arrays["policy_valid"].all():
            raise ValueError("History fitting cannot omit recorded policy actions")
        for row in metadata:
            if (row["source_url"] not in training
                    or row["canonical_sha256"] != training[row["source_url"]]["canonical_sha256"]):
                raise ValueError("History fitting source differs from its frozen membership")
            rows.append({key: row[key] for key in ROW_FIELDS})
        actions.append(arrays["action"])
    output = Path(output)
    sidecar = _write_sidecar(output / "training", inputs["examples"], "train", rows,
        np.concatenate(actions), fixture_only=fixture_only, expected_counts=expected, check_budget=check_budget)
    del rows, actions
    normalizer = inputs["normalizer"]["sha256"]
    wrapped = {name: _wrap_diagnostic(original[name], output / name, normalizer,
               fixture_only=fixture_only, check_budget=check_budget) for name in ("train_monitor", "epoch_validation")}
    wrapped["assessments"] = {name: _wrap_diagnostic(ref, output / "assessments" / name, normalizer,
                              fixture_only=fixture_only, check_budget=check_budget)
                              for name, ref in original["assessments"].items()}
    check_budget()
    return {**original, **wrapped, "schema": PREPARATION_VERSION, "base_preparation": base_preparation_ref,
            "history_training": sidecar, "history_length": HISTORY}
