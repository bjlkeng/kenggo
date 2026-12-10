"""Reconcile the sealed joint-calibration screen with its one-use continuation."""

from hashlib import sha256
import json
from pathlib import Path
import re

from kenggo.checkpoints import json_hash
from kyu_cross_rank_runtime import create, fingerprint, read
from kyu_joint_evidence import admitted, replay_block, signatures


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests/e4_joint_calibration_v1.json"
MANIFEST_SHA256 = "de581d0bab5c0f43a22df00c15680f2c223d515b9e052e1dd36196820671a8a2"
SUMMARY_SHA256 = "738099b37db66b8aa07daa8493a1fdfe034b9191fbb11e134d5a518aabb28d68"
UNSIGNED = {"missing_block_signature", "attempt_without_final_receipt"}


def dispatch_segments(slots, eligible_ids, size):
    """Keep each original block together while omitting previously attempted slots."""
    if type(size) is not int or size <= 0:
        raise ValueError("Block size must be a positive integer")
    offset = 0
    for start in range(0, len(slots), size):
        segment = slots[start:start + size]
        if eligible_ids is not None:
            segment = [s for s in segment if s["id"] in eligible_ids]
        if segment:
            yield offset, segment
            offset += len(segment)


def _games(run):
    directory = run / "games"
    paths = list(directory.iterdir()) if directory.exists() else []
    if any(p.is_symlink() or not p.is_dir() for p in paths):
        raise ValueError("Unexpected entry in the game directory")
    return {p.name for p in paths}


def _writing_temp(path):
    return re.fullmatch(r"\.writing-[a-z0-9_]+", path.name) and not path.is_symlink() and path.is_file()


def _origin(run, pin, *, origin_pin=None, startup_invocation=None):
    origin = read(run / "origin.json", origin_pin)
    inv = origin["invocation"]
    directory = run / "invocations"
    records = list(directory.glob("*.json"))
    if origin["freeze_sha256"] == pin:
        if (len(records) == 1 and records[0].name == f"{inv}.json" and not records[0].is_symlink()
                and fingerprint(records[0]) == fingerprint(run / "origin.json")):
            return inv
        if inv == startup_invocation and directory.is_dir() and all(_writing_temp(p) for p in directory.iterdir()):
            return inv
    raise ValueError("The original dispatch must belong to one recorded service invocation")


def _attempt(path, slot, inv, pin, receipt):
    attempt = read(path, receipt["attempt_sha256"] if receipt is not None else None)
    slot_pin = json_hash(slot)
    records = (attempt,) if receipt is None else (attempt, receipt)
    for record in records:
        if (record["id"] != slot["id"] or record["slot"] != slot or record["slot_sha256"] != slot_pin
                or record["invocation_id"] != inv or record["freeze_sha256"] != pin):
            raise ValueError(f"Game identity differs from its dispatch: {slot['id']}")


def _game_files(directory, slot, inv, pin, row, *, signed, check_artifacts, allow_partial_start=False,
                replay_error=False):
    receipt_path = directory / "receipt.json"
    receipt_pin = row.get("receipt_sha256")
    if bool(receipt_pin) != receipt_path.is_file():
        raise ValueError(f"Final receipt differs from recorded evidence: {slot['id']}")
    receipt = read(receipt_path, receipt_pin) if receipt_pin else None
    attempt_path = directory / "attempt.json"
    if allow_partial_start and not attempt_path.exists() and receipt is None and not signed:
        if any(not p.name.startswith(".writing-") or not p.is_file() for p in directory.iterdir()):
            raise ValueError("A game has evidence without its original attempt")
    else:
        _attempt(attempt_path, slot, inv, pin, receipt)
    if receipt is not None and check_artifacts:
        for name, expected in receipt["artifacts"].items():
            if name not in ("game.json.gz", "match.sgf", "moves.jsonl", "native.json"):
                raise ValueError("Unexpected original artifact name")
            if fingerprint(directory / name) != expected:
                raise ValueError(f"Changed {name} for {slot['id']}")
    if replay_error:
        if not signed or receipt is None or not isinstance(row.get("error"), str) or not row["error"]:
            raise ValueError("A native replay failure requires a signed receipt and its error")
        expected = {"id": slot["id"], "verified": False, "outcome": "U", "reason": "evidence_verification_error",
                    "error": row["error"], "receipt_sha256": receipt_pin, "placement_ok": None, "worker_wall_s": None}
    elif signed:
        if receipt is None:
            raise ValueError("Signed block has no final game receipt")
        expected = {"id": slot["id"], "verified": receipt["verified"],
                    "outcome": receipt["result"] if receipt["verified"] else "U",
                    "reason": receipt["reason"], "plies": receipt["plies"],
                    "placement_ok": bool(receipt["identity"]), "worker_wall_s": receipt["wall_s"],
                    "receipt_sha256": receipt_pin, "sgf_sha256": receipt["artifacts"].get("match.sgf")}
    else:
        expected = {"id": slot["id"], "verified": False, "outcome": "U",
                    "reason": "missing_block_signature" if receipt else "attempt_without_final_receipt",
                    "placement_ok": None, "worker_wall_s": None}
        if receipt is not None:
            expected["receipt_sha256"] = receipt_pin
    if row != expected:
        raise ValueError(f"Archived verification differs from the original game: {slot['id']}")


def _original(parent, pin):
    manifest = read(MANIFEST, MANIFEST_SHA256)
    frozen = read(parent / "freeze.json", pin)
    summary = read(parent / "publication/summary-v1.json", SUMMARY_SHA256)
    if (manifest["freeze_sha256"] != pin or summary["freeze_sha256"] != pin
            or summary["screen_lock"] is not None or summary["confirmation_budget"] is not None
            or summary["verification"]["verification_errors"]):
        raise ValueError("Expected the sealed, interrupted original screen")
    base = Path(manifest["summary"]["path"]).parents[1]
    block_pins = {Path(r["path"]).relative_to(base): r["sha256"] for r in manifest["original_blocks"]}
    blocks = parent / "blocks"
    if ({p.relative_to(parent) for p in blocks.iterdir()} != {p.parent for p in block_pins}
            or {p.relative_to(parent) for p in blocks.glob("*/*")} != set(block_pins)):
        raise ValueError("Original block directory differs from the published archive")
    for path, expected in block_pins.items():
        if fingerprint(parent / path) != expected:
            raise ValueError(f"Original block changed: {path}")
    if {p.relative_to(parent) for p in (parent / "accounting").iterdir()} != {
            Path(r["path"]).relative_to(base) for r in manifest["settled_service"]}:
        raise ValueError("Original service accounting differs from the published archive")
    for ref in manifest["stage_receipts"] + manifest["settled_service"]:
        read(parent / Path(ref["path"]).relative_to(base), ref["sha256"])
    stop = summary["production_stop"]
    account = read(parent / stop["accounting"]["path"], stop["accounting"]["sha256"])
    original_inputs = read(ROOT / manifest["input_manifest"]["path"], manifest["input_manifest"]["sha256"])
    origin_pin = next(r["sha256"] for r in original_inputs["receipts"] if Path(r["path"]) == base / "origin.json")
    inv = _origin(parent, pin, origin_pin=origin_pin)
    absent = ("selection.json", "confirmation-budget.json", "production-stop.json")
    if (account["invocation"] != inv or stop["invocation"] != inv or account["freeze_sha256"] != pin
            or fingerprint(parent / "launch-request.json") != account["launch_request_sha256"]
            or any((parent / name).exists() for name in absent)):
        raise ValueError("The sealed original service or its stage decisions changed")

    admissions = summary["admissions"]
    if ({p.relative_to(parent).as_posix() for p in (parent / "schedules").iterdir()}
            != {r["path"] for r in admissions}):
        raise ValueError("Original admissions changed")
    for ref in admissions:
        read(parent / ref["path"], ref["sha256"])
    slots = admitted(parent, frozen, pin)
    originals = summary["original_games"]
    if [s["id"] for s in slots] != [r["id"] for r in originals]:
        raise ValueError("Frozen admissions and the original verification have different slots")
    attempted = {r["id"] for r in originals if r["reason"] != "not_started"}
    if attempted != _games(parent):
        raise ValueError("Original attempts differ from the archived game directory")

    ref = next(r for r in manifest["quality_checks"] if Path(r["path"]).name == "unsigned-prefix-native-v1.json")
    prefixes = read(parent / Path(ref["path"]).relative_to(base), ref["sha256"])
    unsigned = {r["id"] for r in originals if r["reason"] in UNSIGNED}
    if {r["id"] for r in prefixes["rows"]} != unsigned:
        raise ValueError("Original unsigned attempts differ from the native journal check")
    for row in prefixes["rows"]:
        if fingerprint(parent / "games" / row["id"] / "moves.jsonl") != row["journal_sha256"]:
            raise ValueError("An original unsigned move journal changed")

    screen, rows, remaining = [], {}, []
    partial_attempts = {}
    for slot, row in zip(slots, originals, strict=True):
        key = slot["id"]
        if key in attempted:
            folder = parent / "games" / key
            _game_files(folder, slot, inv, pin, row, signed=key not in unsigned, check_artifacts=True)
            if "receipt_sha256" not in row:
                partial_attempts[key] = fingerprint(folder / "attempt.json")
        if slot["stage"] == "screen":
            screen.append(slot)
            if key in attempted:
                rows[key] = row
            else:
                remaining.append(slot)
        elif slot["stage"] != "probe" or not row["verified"]:
            raise ValueError("Only the original verified probes may be excluded from screening")
    remainder = {"schema": "kyu_joint_remainder_v1", "freeze_sha256": pin,
                 "parent_manifest_sha256": MANIFEST_SHA256, "parent_summary_sha256": SUMMARY_SHA256,
                 "parent_accounting_sha256": stop["accounting"]["sha256"], "parent_invocation": inv,
                 "admissions": admissions, "attempted": list(rows), "remaining": [s["id"] for s in remaining],
                 "unsigned": sorted(unsigned), "partial_attempts_sha256": partial_attempts,
                 "screen_slots": len(screen), "technical_probes": len(slots) - len(screen)}
    return remainder, (frozen, screen, rows, remaining)


def prepare(parent, run, pin):
    parent, run = Path(parent).resolve(), Path(run).resolve()
    if run.is_relative_to(parent) or parent.is_relative_to(run):
        raise ValueError("The continuation needs a directory separate from the original study")
    remainder, (frozen, _, _, _) = _original(parent, pin)
    return prepare_remainder(run, pin, frozen, remainder)


def prepare_remainder(run, pin, frozen, remainder):
    run.mkdir(parents=True, exist_ok=True)
    state = ("remainder.json", "origin.json", "launch-request.json", "launch-submission.json", "invocations",
             "schedules", "blocks", "games", "selection.json", "confirmation-budget.json", "production-stop.json")
    if any((run / name).exists() for name in state):
        raise FileExistsError("The continuation was already prepared or dispatched")
    try:
        create(run / "freeze.json", frozen)
    except FileExistsError:
        pass  # A prior preparation can stop after publishing the byte-identical freeze.
    read(run / "freeze.json", pin)
    create(run / "remainder.json", remainder)
    return remainder


def baseline(parent, run, pin):
    """Return all formal screen slots, attempted original rows and eligible slots in order."""
    remainder, result = _original(Path(parent), pin)
    check_remainder(Path(run), pin, remainder)
    return result


def check_remainder(run, pin, remainder):
    read(run / "freeze.json", pin)
    expected = (json.dumps(remainder, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    read(run / "remainder.json", sha256(expected).hexdigest())


def _confirmation(run, frozen, pin):
    schedules = run / "schedules"
    published = {p for p in schedules.iterdir() if not _writing_temp(p)} if schedules.exists() else set()
    if not published:
        return []
    path = schedules / "03-confirm.json"
    if published != {path} or path.is_symlink() or not path.is_file():
        raise ValueError("Unexpected continuation schedule")
    spec = read(path)
    lock_path = run / "selection.json"
    lock, budget = read(lock_path), read(run / "confirmation-budget.json")
    methods = frozen["protocol"]["controls"] + ([lock["selected"]] if lock["selected"] else [])
    if (lock["freeze_sha256"] != pin or budget["freeze_sha256"] != pin
            or budget["selection_sha256"] != fingerprint(lock_path)
            or spec["stage"] != "confirm" or spec["offset"] != 0 or spec["methods"] != methods
            or budget["methods"] != methods or spec["pairs"] != budget["pairs"]
            or budget["pairs"] not in frozen["protocol"]["confirm_pairs"]):
        raise ValueError("Confirmation is not bound to the locked selection and budget")
    return admitted(run, frozen, pin)


def _block_rows(run, pin, inv, folder, segment, *, replay, replay_fn, allow_native_errors):
    plan_pin = fingerprint(folder / "plan.json")
    done, saved = folder / "done.json", folder / "verified.json"
    signed = {}
    if done.exists():
        archive = read(done)
        if archive["plan_sha256"] != plan_pin:
            raise ValueError("Result signatures belong to a different continuation plan")
        signed = signatures(archive["execution"], segment)
    archived = None
    if saved.exists():
        record = read(saved)
        if (record["freeze_sha256"] != pin or record["plan_sha256"] != plan_pin
                or record["done_sha256"] != fingerprint(done)):
            raise ValueError("Verification does not match the original continuation block")
        archived = record["rows"]
    must_replay = (replay or archived is None or
                   (allow_native_errors and any(r["reason"] == "evidence_verification_error" for r in archived)))
    rows = replay_fn(run, pin, segment, folder) if must_replay else archived
    if archived is not None and rows != archived:
        raise ValueError("Fresh replay differs from the saved continuation verification")
    if [r["id"] for r in rows] != [s["id"] for s in segment]:
        raise ValueError("Continuation verification changed the dispatched slots")
    for slot, row in zip(segment, rows, strict=True):
        key = slot["id"]
        directory = run / "games" / key
        if key in signed and (not signed[key] or row.get("receipt_sha256") != signed[key]):
            raise ValueError("Verification lost the signed continuation receipt")
        if directory.exists():
            replay_error = allow_native_errors and row["reason"] == "evidence_verification_error"
            _game_files(directory, slot, inv, pin, row, signed=key in signed,
                        check_artifacts=not replay or key not in signed or replay_error,
                        allow_partial_start=True, replay_error=replay_error)
        elif key in signed or row["reason"] != "not_started" or row["outcome"] != "U" or row["verified"]:
            raise ValueError("A continued game is missing its evidence")
    return rows, saved.exists()


def continued_rows(parent, run, pin, *, replay=False, settled_invocation=None):
    """Return all admitted formal slots and the original plus continuation dispatch rows."""
    run = Path(run)
    history = baseline(parent, run, pin)
    previous = read(run / "remainder.json")["parent_invocation"]
    return dispatch_rows(run, pin, history, previous_invocations=(previous,), replay=replay,
                         settled_invocation=settled_invocation)


def dispatch_rows(run, pin, history, *, previous_invocations, replay=False, settled_invocation=None,
                  replay_fn=None, allow_native_errors=False):
    frozen, screen, old_rows, remaining = history
    rows = dict(old_rows)
    confirm = _confirmation(run, frozen, pin)
    blocks = run / "blocks"
    folders = sorted(blocks.iterdir()) if blocks.exists() else []
    inv = None
    if folders or confirm or (run / "origin.json").exists() or any((run / "invocations").glob("*.json")):
        startup_only = (settled_invocation and not folders and not confirm and not _games(run)
                        and not any((run / name).exists() for name in ("gpu-preflight.json", "progress.json",
                                    "selection.json", "confirmation-budget.json", "production-stop.json")))
        inv = _origin(run, pin, startup_invocation=settled_invocation if startup_only else None)
        if inv in previous_invocations or (settled_invocation and inv != settled_invocation):
            raise ValueError("The continuation needs its own service invocation")

    size = frozen["protocol"]["block_size"]
    screen_blocks = list(dispatch_segments(screen, {s["id"] for s in remaining}, size))
    stages = [("screen", off, part, run / "remainder.json") for off, part in screen_blocks]
    stages.extend(("confirm", off, part, run / "schedules/03-confirm.json")
                  for off, part in dispatch_segments(confirm, None, size))
    if len(folders) > len(stages):
        raise ValueError("The continuation has extra dispatch blocks")
    dispatched = set()
    signed_screen_blocks = 0
    for i, (folder, (stage, offset, segment, schedule)) in enumerate(zip(folders, stages), 1):
        if folder.name != f"{i:04d}" or folder.is_symlink() or not folder.is_dir():
            raise ValueError("Continuation blocks must have consecutive numbers")
        plan_path = folder / "plan.json"
        if not plan_path.exists() and i == len(folders):
            if any(not p.name.startswith(".writing-") or not p.is_file() for p in folder.iterdir()):
                raise ValueError("Continuation block has evidence without a dispatch plan")
            break
        plan = read(plan_path)
        keys = [s["id"] for s in segment]
        if (plan["freeze_sha256"] != pin or plan["invocation"] != inv or plan["stage"] != stage
                or type(plan["offset"]) is not int or plan["offset"] != offset or plan["slots"] != keys
                or plan["schedule_sha256"] != fingerprint(schedule) or set(keys).intersection(rows)):
            raise ValueError("Continuation dispatch differs from the next eligible original slots")
        verified, complete = _block_rows(run, pin, inv, folder, segment, replay=replay,
                                         replay_fn=replay_fn or replay_block, allow_native_errors=allow_native_errors)
        if i < len(folders) and not complete:
            raise ValueError("Another block followed an unfinished continuation block")
        if stage == "screen" and complete:
            signed_screen_blocks += 1
        rows.update((r["id"], r) for r in verified)
        dispatched.update(keys)
    if _games(run) - dispatched:
        raise ValueError("A continued game has no eligible dispatch")
    if confirm and signed_screen_blocks != len(screen_blocks):
        raise ValueError("Confirmation was admitted before screening finished")
    return screen + confirm, rows
