"""Reconstruct both calibration stages from the original signed games and native histories."""

from kenggo.rank_gap_study import study_for
from kyu_cross_rank_runtime import fingerprint, read
from kyu_joint_runtime import _active_pids, unit_fields
from rank_gap_retrain_games import replay_block, session_lock, submission
from rank_gap_retrain_gpu import validate_preflight
from scratch_light_study import BLOCK, assignment_digest, choices, load_inputs, lock_record, same_or_create, schedule_record, screening_rows_at_lock, totals


def original_service(run, pin):
    matches = run / "matches"
    _, _, submit_pin = submission(run, pin)
    started = read(run / "operations/started-matches.json")
    costs = read(matches / "service-costs.json")
    service = unit_fields(study_for(run).unit("matches"))
    if (costs["unit"] != study_for(run).unit("matches") or costs["phase"] != "matches"
            or costs["invocation_id"] != started["systemd"]["InvocationID"] or costs["boot_id"] != started["boot_id"]
            or started["request_sha256"] != submit_pin or service.get("LoadState") != "not-found" and _active_pids(service)):
        raise ValueError("Original game service has not settled")
    origin_path = matches / "origin.json"
    origin = read(origin_path) if origin_path.exists() else None
    if origin and (origin["invocation"] != costs["invocation_id"] or origin["submitted_sha256"] != submit_pin
                   or origin["freeze_sha256"] != pin or origin["boot_id"] != costs["boot_id"]
                   or origin["systemd"]["Id"] != costs["unit"]):
        raise ValueError("Original process, freeze and accounting must agree")
    path = matches / "gpu-preflight.json"
    preflight_pin = fingerprint(path) if path.exists() else None
    broker = validate_preflight(read(path, preflight_pin), read(matches / "freeze.json", pin), pin, origin) if preflight_pin else None
    stopped = matches / "production-stop.json"
    terminal = read(stopped) if stopped.exists() else None
    if terminal and (terminal["freeze_sha256"] != pin or terminal["invocation"] != costs["invocation_id"]):
        raise ValueError("Terminal receipt differs from the original invocation")
    return {"invocation": costs["invocation_id"], "broker": broker, "preflight_sha256": preflight_pin,
            "origin_sha256": fingerprint(origin_path) if origin else None, "submit_sha256": submit_pin,
            "service_costs_sha256": fingerprint(matches / "service-costs.json"),
            "stop_sha256": fingerprint(stopped) if terminal else None,
            "stop_reason": terminal["reason"] if terminal else "process_ended_without_stop"}


def reconstruct(run, stage, slots, pin, frozen, service):
    matches = run / "matches"
    blocks = matches / "blocks" / stage
    schedule = run / "schedules" / f"{stage}.json"
    schedule_pin = fingerprint(schedule) if schedule.is_file() else None
    expected = {f"{1 + i // BLOCK:04d}" for i in range(0, len(slots), BLOCK)}
    if {p.name for p in blocks.glob("*")} - expected:
        raise ValueError("A block is outside the declared schedule")
    rows, evidence = [], {}
    completed = 0
    for offset in range(0, len(slots), BLOCK):
        segment = slots[offset:offset + BLOCK]
        folder = blocks / f"{1 + offset // BLOCK:04d}"
        plan = folder / "plan.json"
        if plan.exists():
            data = read(plan)
            if data["stage"] != stage or data["schedule_sha256"] != schedule_pin:
                raise ValueError("Block plan differs from the original stage or schedule")
        elif any((matches / "games" / s["id"]).exists() for s in segment):
            raise ValueError("Attempted game has no original block plan")
        fresh = replay_block(matches, folder, segment, offset, pin, service["invocation"], service["broker"],
                             service["preflight_sha256"])
        archive = folder / "verified.json"
        if archive.exists():
            first = read(archive)
            if (first["plan_sha256"] != fingerprint(plan) or first["done_sha256"] != fingerprint(folder / "done.json")
                    or [r["id"] for r in first["rows"]] != [s["id"] for s in segment]):
                raise ValueError(f"Original block references or slot order differ in {archive}")
            for i, (before, after) in enumerate(zip(first["rows"], fresh, strict=True)):
                if before != after:
                    fresh[i] = {**after, "outcome": "U", "verified": False, "reason": "conflicting_original_replay",
                                "first_replay": before, "final_replay": after}
            completed += 1
        rows.extend(fresh)
        evidence.update({str(p.relative_to(matches)): fingerprint(p) for p in sorted(folder.glob("*.json"))})
    result = {**{k: v for k, v in service.items() if k != "broker"}, "schema": "scratch_light_verified_v1",
              "stage": stage, "freeze_sha256": pin, "schedule_sha256": schedule_pin, "checkpoint": frozen["checkpoint"],
              "attempted": sum((matches / "games" / s["id"]).is_dir() for s in slots),
              "blocks_complete": completed, "original_sha256": evidence, **totals(rows), "rows": rows}
    same_or_create(matches / f"verified-{stage}.json", result)
    return result


def confirm_schedule(run, frozen, design, screen, screen_result, pin):
    lock = run / "selection.json"
    schedule = run / "schedules/confirm.json"
    if not lock.exists():
        if schedule.exists():
            raise ValueError("Confirmation schedule appeared without a screening lock")
        return None, []
    if (screen_result["blocks_complete"] != (len(screen) + BLOCK - 1) // BLOCK
            or screen_result["attempted"] != len(screen)):
        raise ValueError("Selection was made from incomplete screening")
    first_rows = screening_rows_at_lock(screen_result["rows"])
    expected = lock_record(design, screen, first_rows, pin, frozen["screen_schedule_sha256"])
    if read(lock) != expected:
        raise ValueError("Fresh screening-only optimization differs from the locked choice")
    if not schedule.exists():
        return expected, []
    if expected["ladder"] is None:
        raise ValueError("Confirmation was admitted without an eligible ladder")
    slots = choices.confirm_slots(design, expected["ladder"])
    if assignment_digest(slots) != frozen["confirm_assignment_sha256"]:
        raise ValueError("Reconstructed confirmation assignments differ from the original freeze")
    if read(schedule) != schedule_record(frozen["design_sha256"], "confirm", slots, fingerprint(lock)):
        raise ValueError("Fresh confirmation assignments differ")
    return expected, slots


def verify(run, pin):
    matches = run / "matches"
    frozen, design, screen = load_inputs(run, pin)
    with session_lock(matches):
        service = original_service(run, pin)
        if {p.name for p in (matches / "blocks").glob("*")} - {"screen", "confirm"}:
            raise ValueError("Unknown stage in the original archive")
        verified = reconstruct(run, "screen", screen, pin, frozen, service)
        selection, confirm = confirm_schedule(run, frozen, design, screen, verified, pin)
        ids = {s["id"] for s in screen + confirm}
        if len(ids) != len(screen) + len(confirm) or {p.name for p in (matches / "games").glob("*")} - ids:
            raise ValueError("Unexpected or repeated game outside the two schedules")
        confirmed = reconstruct(run, "confirm", confirm, pin, frozen, service)
        if service["stop_reason"] == "schedule_finished" and (not confirm or len(confirm) != confirmed["attempted"]
                or confirmed["blocks_complete"] != (len(confirm) + BLOCK - 1) // BLOCK):
            raise ValueError("Normal stop requires both complete original stages")
    return design, selection, confirm, confirmed["rows"]
