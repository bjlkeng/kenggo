"""Reconcile the original screen and the two continuations of the same study."""

from pathlib import Path

from kenggo.checkpoints import json_hash
from kyu_cross_rank_runtime import fingerprint, read
from kyu_joint_evidence import verify_one

if __package__:
    from . import evidence
else:
    import evidence


PREVIOUS_INVOCATION = "26662d7e150b475cb2d36adf3c30912a"
PREVIOUS_COSTS_SHA256 = "302cd8d9cc88bac3750cb9c23d2184c04cc8af801e2f66142e00074320baa9f5"
PREVIOUS_ARCHIVE_SHA256 = "38668a110dc4299b7767e2b9a9391dfa2cba0bfa4d2f8b0427d20cfa8cce7819"
STOP_SNAPSHOT = "owner-stop-before-20261207T183652564059Z.json"


def _archive_hash(previous):
    """Pin the stopped service, every dispatch and every surviving game file, including partial journals."""
    entries = {}
    for name in ("blocks", "games", "invocations", "accounting", "schedules"):
        folder = previous / name
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f"Missing or linked historical directory: {name}")
        for path in (folder, *folder.rglob("*")):
            if path.is_symlink() or not (path.is_dir() or path.is_file()):
                raise ValueError(f"Unexpected entry in the stopped service archive: {path}")
            entries[path.relative_to(previous).as_posix()] = None if path.is_dir() else fingerprint(path)
    for name in (STOP_SNAPSHOT, "origin.json", "launch-request-v2.json", "progress.json"):
        path = previous / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked historical receipt: {name}")
        entries[name] = fingerprint(path)
    return json_hash(entries)


def _unsigned_rows(run, pin, slots, folder):
    if (folder / "done.json").exists():
        raise ValueError("A signed historical block lacks its archived native verification")
    inv = read(folder / "plan.json")["invocation"]
    return [verify_one((run, pin, slot, None, inv)) for slot in slots]


def _paths(parent, previous, run):
    paths = tuple(Path(d).resolve() for d in (parent, previous, run))
    for i, directory in enumerate(paths):
        if any(directory.is_relative_to(other) or other.is_relative_to(directory) for other in paths[:i]):
            raise ValueError("The original and both continuations need separate directories")
    return paths


def _history(parent, previous, pin):
    costs = read(previous / "owner-stop-costs-v1.json", PREVIOUS_COSTS_SHA256)
    production = costs["production"]
    account = read(previous / production["path"], production["sha256"])
    original_costs = costs["original"]
    read(parent / original_costs["path"], original_costs["sha256"])
    if (_archive_hash(previous) != PREVIOUS_ARCHIVE_SHA256 or
            any((previous / name).exists() or (previous / name).is_symlink()
                for name in ("selection.json", "confirmation-budget.json", "production-stop.json"))):
        raise ValueError("The previous screen differs from the owner-stop archive")
    service = account["service"]
    if (costs["freeze_sha256"] != pin or account["freeze_sha256"] != pin
            or production["invocation"] != PREVIOUS_INVOCATION or account["invocation"] != PREVIOUS_INVOCATION
            or service["InvocationID"] != PREVIOUS_INVOCATION or int(service["MainPID"]) != 0
            or int(service["NRestarts"]) != 0 or service["Result"] != "signal"
            or account["launch_request_sha256"] != fingerprint(previous / "launch-request-v2.json")):
        raise ValueError("The previous screen lacks its settled owner-stop service")
    old_remainder = read(previous / "remainder.json", account["remainder_sha256"])
    original = evidence.baseline(parent, previous, pin)
    frozen, screen, original_rows, _ = original
    formal, recorded = evidence.dispatch_rows(previous, pin, original, replay_fn=_unsigned_rows,
                    previous_invocations=(old_remainder["parent_invocation"],), settled_invocation=PREVIOUS_INVOCATION)
    actual = evidence._games(previous)
    if formal != screen or actual.intersection(original_rows) or not actual <= recorded.keys():
        raise ValueError("The previous continuation has duplicate or unexpected attempts")

    attempted = original_rows.keys() | actual
    rows = {s["id"]: recorded[s["id"]] for s in screen if s["id"] in attempted}
    remaining = [s for s in screen if s["id"] not in attempted]
    groups = evidence.dispatch_segments(screen, {s["id"] for s in remaining}, frozen["protocol"]["block_size"])
    remainder = {
        "schema": "kyu_joint_resume_v1", "freeze_sha256": pin, "screen_slots": len(screen),
        "technical_probes": old_remainder["technical_probes"], "parent_invocation": old_remainder["parent_invocation"],
        "parent_manifest_sha256": old_remainder["parent_manifest_sha256"],
        "parent_summary_sha256": old_remainder["parent_summary_sha256"],
        "previous_invocation": PREVIOUS_INVOCATION, "previous_costs_sha256": PREVIOUS_COSTS_SHA256,
        "previous_settlement_sha256": production["sha256"], "previous_archive_sha256": PREVIOUS_ARCHIVE_SHA256,
        "previous_remainder_sha256": account["remainder_sha256"],
        "failed_startup_invocation": costs["failed_startup"]["invocation"],
        "original_attempted": list(original_rows), "previous_attempted": [k for k in rows if k in actual],
        "attempted": list(rows), "remaining": [s["id"] for s in remaining],
        "unsigned": [k for k, r in rows.items() if r["reason"] in evidence.UNSIGNED],
        "screen_block_sizes": [len(segment) for _, segment in groups],
    }
    return remainder, (frozen, screen, rows, remaining)


def prepare(parent, previous, run, pin):
    parent, previous, run = _paths(parent, previous, run)
    remainder, (frozen, _, _, _) = _history(parent, previous, pin)
    return evidence.prepare_remainder(run, pin, frozen, remainder)


def _prepared(parent, previous, run, pin):
    remainder, result = _history(parent, previous, pin)
    evidence.check_remainder(run, pin, remainder)
    return remainder, result


def baseline(parent, previous, run, pin):
    """Return the freeze, full formal screen, actual prior attempts and never-attempted slots."""
    parent, previous, run = _paths(parent, previous, run)
    _, result = _prepared(parent, previous, run, pin)
    return result


def continued_rows(parent, previous, run, pin, *, replay=False, settled_invocation=None):
    """Return every admitted formal slot and the combined evidence in dispatch order."""
    parent, previous, run = _paths(parent, previous, run)
    remainder, result = _prepared(parent, previous, run, pin)
    invocations = (remainder["parent_invocation"], PREVIOUS_INVOCATION, remainder["failed_startup_invocation"])
    if settled_invocation in invocations:
        raise ValueError("The resumed screen must have a fresh service invocation")
    return evidence.dispatch_rows(run, pin, result, previous_invocations=invocations, replay=replay,
                                 settled_invocation=settled_invocation, allow_native_errors=True)
