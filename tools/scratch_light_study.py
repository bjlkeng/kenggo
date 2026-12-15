"""Bind the calibration to the existing scratch weights, game engines and exact assignments."""

from collections import Counter
from pathlib import Path

from kenggo.rank_gap_study import LIGHT, SCRATCH
from kyu_cross_rank_runtime import CPUS, create, fingerprint, read
from kyu_joint_human import human_inputs
from kyu_joint_schedule import digest
from kyu_joint_statistics import CELLS, target_score
from rank_gap_retrain_gpu import selected_policy
from run_rank_gap_retrain import frozen_root, source_receipt
import scratch_light_design as choices

ROOT = Path(__file__).resolve().parents[1]
SCRATCH_FREEZE = "dfa58dded8188f945eb7db28831549d277cd8cfb7aa8e44f1c6cb9987449f8ca"
SELECTED = "fed92a0946a32b9f0a3d5996fe6ad4d47f79a796a2d71d4f19de83f65a9bc6e2"
CHECKPOINT = "73c56a9961bae458423646cef66e55ead8c804d8861956ebece16ffe4173fb95"
GAME_END = "2026-12-16T06:33:00Z"
REPORT_END = "2026-12-16T12:33:00Z"
BLOCK = 92
STAGE_COUNTS = {"screen": 10720, "confirm": 9200}
INPUTS = "manifests/e4_scratch_light_calibration_inputs_v1.json"
SCRATCH_RELEASE = "35839850ab0148b6a724ecf0fc30e92ec0812ce8918db9e632502ae64ed92205"


def assignment_digest(slots):
    """Freeze both holdout arms' roles, seeds, colors and starts before any choice of recipe."""
    return digest([{k: v for k, v in s.items() if k not in ("strong_arm", "weak_arm", "recipes")} for s in slots])


def input_manifest(design, screen, model):
    incumbent = {rank: "incumbent" for rank in design["ranks"]}
    confirmation = choices.confirm_slots(design, incumbent)
    prior_report = "manifests/e2_rank_gap_scratch_v1.json"
    if fingerprint(ROOT / prior_report) != SCRATCH_RELEASE:
        raise ValueError("The prior comparison or training history changed")
    return {"schema": "scratch_light_inputs_v1", "bead": "kenggo-0nb.12", "base": LIGHT.base,
            "plan": {"path": LIGHT.plan, "sha256": fingerprint(ROOT / LIGHT.plan)},
            "earlier_results": {"path": prior_report, "sha256": SCRATCH_RELEASE},
            "model_and_engines": model, "opening_sources": design["sources"], "opening_audit": design["opening_audit"],
            "design_digest": digest(design), "opening_deck_sha256": design["deck_sha256"],
            "arm_order": design["arm_order"], "recipes": design["recipes"], "pairs": design["pairs"],
            "target_by_panel_and_edge": {f"{p}/{e}": target_score(p, e) for p, e in CELLS},
            "scheduled": STAGE_COUNTS, "screen_slots_sha256": digest(screen),
            "confirm_assignment_sha256": assignment_digest(confirmation), "game_cutoff_utc": GAME_END,
            "report_cutoff_utc": REPORT_END, "seed_domain": design["seed_domain"]}


def schedule_record(design_pin, stage, slots, lock_pin=None):
    ids = [s["id"] for s in slots]
    if len(ids) != STAGE_COUNTS[stage] or len(set(ids)) != len(ids):
        raise ValueError(f"Wrong number of unique {stage} slots")
    if any(s["stage"] != stage for s in slots) or (lock_pin is None) != (stage == "screen"):
        raise ValueError("Schedule stage or selection identity changed")
    return {"schema": "scratch_light_schedule_v1", "stage": stage, "design_sha256": design_pin,
            "selection_sha256": lock_pin, "slots_sha256": digest(slots), "slots": ids}


def original_policy():
    old_run = ROOT / "runs" / SCRATCH.name
    old = read(old_run / "matches/freeze.json", SCRATCH_FREEZE)
    selected = read(old_run / "training/selected.json", SELECTED)
    policy = selected_policy(old_run, selected, old["old_checkpoint"])
    if (any(old[k] != value for k, value in policy.items()) or policy["checkpoint"]["sha256"] != CHECKPOINT
            or old["selected"]["sha256"] != SELECTED or old["human_inputs"] != human_inputs()):
        raise ValueError("Scratch policy or original opponent changed")
    for relative, expected in (old["code_sha256"] | old["human_inputs"]["files"]).items():
        if fingerprint(ROOT / relative) != expected:
            raise ValueError(f"Original game engine or opponent asset changed: {relative}")
    return {**policy, "engine_code_sha256": old["code_sha256"], **{k: old[k] for k in ("selected", "gpu_referee", "human_inputs", "gpu", "precision",
                                              "policy_batch", "workers", "affinity")}}


def freeze_record(run, source_pin, design, design_pin, screen_pin, slots):
    if ROOT != frozen_root(run, "matches", source_pin):
        raise ValueError("Use the immutable calibration source")
    source = read(source_receipt(run, "matches"), source_pin)
    model = original_policy()
    inputs = read(ROOT / INPUTS)
    if inputs != input_manifest(design, slots, model):
        raise ValueError("The versioned input manifest differs from the checkpoint, deck or assignments")
    if (model["affinity"] != CPUS or model["precision"] != "FP32"
            or model["workers"] != 4 or model["policy_batch"] != 1):
        raise ValueError("Original placement differs from the protocol")
    return {"schema": "scratch_light_game_freeze_v1", **model,
            "prior_scratch_freeze_sha256": SCRATCH_FREEZE, "source_sha256": source_pin,
            "inputs": {"path": INPUTS, "sha256": fingerprint(ROOT / INPUTS)},
            "confirm_assignment_sha256": inputs["confirm_assignment_sha256"],
            "source_commit": source["commit"], "source_tree": source["tree"], "plan_sha256": source["plan_sha256"],
            "design_sha256": design_pin, "screen_schedule_sha256": screen_pin, "screen_slots_sha256": digest(slots),
            "game_cutoff_utc": GAME_END, "report_cutoff_utc": REPORT_END, "scheduled": STAGE_COUNTS,
            "block_size": BLOCK, "name": LIGHT.name}


def prepare(run, source_pin):
    if ROOT != frozen_root(run, "matches", source_pin):
        raise ValueError("Prepare must use the registered immutable checkout")
    deck = choices.build_design()
    screen = choices.screen_slots(deck)
    (run / "schedules").mkdir()
    (run / "matches").mkdir()
    create(run / "design.json", deck)
    design_pin = fingerprint(run / "design.json")
    schedule = run / "schedules/screen.json"
    create(schedule, schedule_record(design_pin, "screen", screen))
    freeze = run / "matches/freeze.json"
    create(freeze, freeze_record(run, source_pin, deck, design_pin, fingerprint(schedule), screen))
    return fingerprint(freeze)


def load_inputs(run, pin):
    frozen = read(run / "matches/freeze.json", pin)
    design = read(run / "design.json", frozen["design_sha256"])
    if design != choices.build_design():
        raise ValueError("The prespecified recipes or local opening sources changed")
    screen = choices.screen_slots(design)
    schedule = read(run / "schedules/screen.json", frozen["screen_schedule_sha256"])
    if (schedule != schedule_record(frozen["design_sha256"], "screen", screen)
            or frozen != freeze_record(run, frozen["source_sha256"], design, frozen["design_sha256"],
                                       frozen["screen_schedule_sha256"], screen)):
        raise ValueError("Frozen inputs or screen assignments differ")
    return frozen, design, screen


def screening_rows_at_lock(rows):
    """Recover only what the optimizer could see when it sealed the ladder."""
    original = []
    for row in rows:
        if row["reason"] == "conflicting_original_replay":
            first, final = row["first_replay"], row["final_replay"]
            if (row["outcome"] != "U" or row["verified"] or first["id"] != row["id"]
                    or final["id"] != row["id"] or first == final):
                raise ValueError("Replay disagreement lacks two distinct results for the original slot")
            original.append(first)
        else:
            original.append(row)
    return original


def lock_record(design, screen, rows, freeze_pin, schedule_pin):
    result = choices.select(design, screen, rows)
    return {**result, "freeze_sha256": freeze_pin, "screen_schedule_sha256": schedule_pin,
            "screen_rows_sha256": digest(rows)}


def totals(rows):
    return {"scheduled": len(rows), "verified_games": sum(r["verified"] for r in rows),
            "resolved": sum(r["outcome"] != "U" for r in rows),
            "outcomes": dict(Counter(r["outcome"] for r in rows)),
            "unresolved_reasons": dict(Counter(r["reason"] for r in rows if r["outcome"] == "U"))}


def same_or_create(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Reconstruction differs from {path}")
    else:
        create(path, data)
    return fingerprint(path)


def play_stages(run, pin, frozen, design, slots, run_stage, progress):
    rows = run_stage("screen", slots)
    progress("selecting", **totals(rows))
    selection = lock_record(design, slots, rows, pin, frozen["screen_schedule_sha256"])
    lock = run / "selection.json"
    create(lock, selection)
    if selection["ladder"] is None:
        return "no_eligible_ladder"
    confirm = choices.confirm_slots(design, selection["ladder"])
    if assignment_digest(confirm) != frozen["confirm_assignment_sha256"]:
        raise ValueError("Confirmation player assignments differ from the pre-screen freeze")
    if {s["id"] for s in slots}.intersection(s["id"] for s in confirm):
        raise ValueError("Confirmation overlaps original screening slots")
    schedule = schedule_record(frozen["design_sha256"], "confirm", confirm, fingerprint(lock))
    create(run / "schedules/confirm.json", schedule)
    run_stage("confirm", confirm)
    return "schedule_finished"
