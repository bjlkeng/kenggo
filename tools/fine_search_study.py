"""Bind the fine calibration to a single model, three schedules and two saved decisions."""

from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable

from kenggo.rank_gap_study import FINE, LIGHT, SCRATCH, SIX
import fine_search_design as choices
from kyu_cross_rank_runtime import create, fingerprint, read
from kyu_joint_human import human_inputs
from kyu_joint_schedule import digest
from kyu_joint_statistics import CELLS, RANKS, target_score
from rank_gap_retrain_games import session_lock
from rank_gap_retrain_gpu import selected_policy
from run_rank_gap_retrain import frozen_root, source_receipt
from scratch_light_study import (BLOCK, CHECKPOINT, SCRATCH_FREEZE, SELECTED, assignment_digest,
                                 screening_rows_at_lock, totals)
from verify_scratch_light import original_service, reconstruct


ROOT = Path(__file__).resolve().parents[1]
INPUTS = "manifests/e4_fine_search_inputs_v1.json"
PREVIOUS = "f9b8ac9f740e929b1ce6356701d2589b10152b11dd825ac238a29828a09b5cea"
GAME_END = "2026-12-18T14:33:00Z"
REPORT_END = "2026-12-18T20:33:00Z"
STAGE_COUNTS = choices.COUNTS
LOCKS = {"refine": "shortlist.json", "confirm": "selection.json"}


def model_inputs():
    prior = read(ROOT / "runs" / LIGHT.name / "matches/freeze.json", PREVIOUS)
    run = ROOT / "runs" / SCRATCH.name
    original = read(run / "matches/freeze.json", SCRATCH_FREEZE)
    policy = selected_policy(run, read(run / "training/selected.json", SELECTED), original["old_checkpoint"])
    if (policy["checkpoint"]["sha256"] != CHECKPOINT or any(prior[k] != v for k, v in policy.items())
            or prior["selected"]["sha256"] != SELECTED or prior["human_inputs"] != human_inputs()
            or prior["precision"] != "FP32" or prior["policy_batch"] != 1):
        raise ValueError("Previous scratch policy, precision or opponent changed")
    changed = {"tools/" + name + ".py" for name in ("kyu_gpu_batch", "kyu_joint_evidence", "kyu_joint_human",
                                                    "rank_gap_retrain_gpu", "rank_gap_retrain_games")}
    pins = prior["engine_code_sha256"]
    for path, expected in (pins | prior["human_inputs"]["files"]).items():
        if path not in changed and fingerprint(ROOT / path) != expected:
            raise ValueError(f"Earlier gameplay or engine asset changed: {path}")
    files = set(pins) | {"src/kenggo/rank_gap_study.py", "tools/kyu_parallel_judge.py"}
    return {**policy, **{k: prior[k] for k in ("selected", "gpu_referee", "human_inputs", "gpu", "precision",
                                                "policy_batch")}, "affinity": list(SIX.cpus), "workers": SIX.workers,
            "engine_code_sha256": {f: fingerprint(ROOT / f) for f in sorted(files)}}


def input_manifest(design, screen):
    pins = {"screen": assignment_digest(screen)}
    for stage, arm in (("refine", "step1"), ("confirm", "incumbent")):
        slots = choices.stage_slots(design, stage, dict.fromkeys(RANKS, arm))
        pins[stage] = assignment_digest(slots)
    return {"schema": "fine_search_inputs_v1", "base": FINE.base, "bead": "kenggo-0nb.13",
            "plan": {"path": FINE.plan, "sha256": fingerprint(ROOT / FINE.plan)},
            "prior_game_freeze_sha256": PREVIOUS, "model_and_engines": model_inputs(),
            "design_digest": digest(design), "opening_deck_sha256": design["deck_sha256"],
            "opening_audit": design["opening_audit"], "sources": design["sources"],
            "seed_domain": design["seed_domain"], "seed_audit": design["seed_audit"],
            "recipes": design["recipes"], "pairs": design["pairs"], "scheduled": STAGE_COUNTS,
            "targets": {f"{p}/{e}": target_score(p, e) for p, e in CELLS},
            "assignment_sha256": pins, "screen_slots_sha256": digest(screen),
            "game_cutoff_utc": GAME_END, "report_cutoff_utc": REPORT_END}


@dataclass(frozen=True)
class SearchStages:
    """Keep the same freeze, selection boundaries and replay checks for both search grids."""

    name: str
    schema: str
    inputs: str
    choices: ModuleType
    manifest: Callable

    def schedule_record(self, stage, slots, design_pin, lock_pin=None):
        if (len(slots) != self.choices.COUNTS[stage] or any(s["stage"] != stage for s in slots)
                or len({s["id"] for s in slots}) != len(slots) or (stage == "screen") != (lock_pin is None)):
            raise ValueError("Invalid stage, decision or assignment count")
        return {"schema": self.schema + "_schedule_v1", "stage": stage, "slots": [s["id"] for s in slots],
                "slots_sha256": digest(slots), "selection_sha256": lock_pin, "design_sha256": design_pin}

    def freeze_record(self, run, source_pin, design, screen):
        if ROOT != frozen_root(run, "matches", source_pin):
            raise ValueError("Use the registered source tree")
        source = read(source_receipt(run, "matches"), source_pin)
        inputs = read(ROOT / self.inputs)
        if inputs != self.manifest(design, screen) or source["plan_sha256"] != inputs["plan"]["sha256"]:
            raise ValueError("Model, plan, openings or assignments differ from versioned inputs")
        return {"schema": self.schema + "_game_freeze_v1", "name": self.name, **inputs["model_and_engines"],
                "source_sha256": source_pin, "source_commit": source["commit"], "source_tree": source["tree"],
                "plan_sha256": source["plan_sha256"], "inputs": {"path": self.inputs, "sha256": fingerprint(ROOT / self.inputs)},
                "assignment_sha256": inputs["assignment_sha256"], "design_sha256": fingerprint(run / "design.json"),
                "screen_schedule_sha256": fingerprint(run / "schedules/screen.json"),
                "game_cutoff_utc": inputs["game_cutoff_utc"], "report_cutoff_utc": inputs["report_cutoff_utc"],
                "scheduled": self.choices.COUNTS, "block_size": BLOCK}

    def prepare(self, run, source_pin):
        if ROOT != frozen_root(run, "matches", source_pin):
            raise ValueError("Prepare must use the registered source tree")
        design = self.choices.build_design()
        screen = self.choices.stage_slots(design, "screen")
        (run / "schedules").mkdir()
        (run / "matches").mkdir()
        create(run / "design.json", design)
        create(run / "schedules/screen.json", self.schedule_record("screen", screen, fingerprint(run / "design.json")))
        freeze = run / "matches/freeze.json"
        create(freeze, self.freeze_record(run, source_pin, design, screen))
        return fingerprint(freeze)

    def load_inputs(self, run, pin):
        frozen = read(run / "matches/freeze.json", pin)
        design = read(run / "design.json", frozen["design_sha256"])
        if design != self.choices.build_design():
            raise ValueError("The original development sample or menu changed")
        screen = self.choices.stage_slots(design, "screen")
        schedule = read(run / "schedules/screen.json", frozen["screen_schedule_sha256"])
        if (schedule != self.schedule_record("screen", screen, frozen["design_sha256"])
                or frozen != self.freeze_record(run, frozen["source_sha256"], design, screen)):
            raise ValueError("Search freeze or assignments differ")
        return frozen, design, screen

    def decision(self, design, previous, shortlist, pin, schedule_pin):
        result = self.choices.select(design, previous["screen"], refine=previous.get("refine"),
                                shortlist=shortlist["ladder"] if shortlist else None)
        return {**result, "freeze_sha256": pin, "schedule_sha256": schedule_pin,
                "rows_sha256": {stage: digest(rows) for stage, (_, rows) in previous.items()}}

    def next_schedule(self, frozen, design, stage, ladder, lock):
        slots = self.choices.stage_slots(design, stage, ladder)
        if assignment_digest(slots) != frozen["assignment_sha256"][stage]:
            raise ValueError("Players, seeds or positions changed after screening")
        return slots, self.schedule_record(stage, slots, frozen["design_sha256"], fingerprint(lock))

    def play_stages(self, run, pin, frozen, design, slots, run_stage, progress):
        previous, shortlist = {}, None
        for stage, following in (("screen", "refine"), ("refine", "confirm")):
            rows = run_stage(stage, slots)
            progress("selecting", stage=stage, **totals(rows))
            previous[stage] = slots, rows
            record = self.decision(design, previous, shortlist, pin, fingerprint(run / "schedules" / f"{stage}.json"))
            lock = run / LOCKS[following]
            create(lock, record)
            if record["ladder"] is None:
                return "no_eligible_ladder"
            if stage == "screen":
                shortlist = record
            slots, schedule = self.next_schedule(frozen, design, following, record["ladder"], lock)
            create(run / "schedules" / f"{following}.json", schedule)
        run_stage("confirm", slots)
        return "schedule_finished"

    def verify(self, run, pin, loaded):
        matches = run / "matches"
        frozen, design, slots = loaded
        with session_lock(matches):
            service = original_service(run, pin)
            stages, first, locks = {}, {}, {}
            ids, complete = set(), True
            for stage in self.choices.COUNTS:
                schedule = run / "schedules" / f"{stage}.json"
                if stage in LOCKS:
                    lock = run / LOCKS[stage]
                    slots = []
                    if lock.exists():
                        if not complete:
                            raise ValueError("Selection without a complete development stage")
                        preceding = "screen" if stage == "refine" else "refine"
                        record = self.decision(design, first, locks.get("refine"), pin,
                                          fingerprint(run / "schedules" / f"{preceding}.json"))
                        if read(lock) != record:
                            raise ValueError("Original decision differs from development-only reconstruction")
                        locks[stage] = record
                    if schedule.exists():
                        ladder = locks.get(stage, {}).get("ladder")
                        if not ladder:
                            raise ValueError("Schedule without a valid preceding decision")
                        slots, expected = self.next_schedule(frozen, design, stage, ladder, lock)
                        if read(schedule) != expected:
                            raise ValueError("Schedule differs from the selected recipes")
                result = reconstruct(run, stage, slots, pin, frozen, service)
                stages[stage] = slots, result["rows"]
                first[stage] = slots, screening_rows_at_lock(result["rows"])
                ids.update(s["id"] for s in slots)
                complete &= (len(slots) == result["attempted"] == self.choices.COUNTS[stage]
                             and result["blocks_complete"] == (len(slots) + BLOCK - 1) // BLOCK)
            if ({p.name for p in (matches / "blocks").glob("*")} - set(self.choices.COUNTS)
                    or {p.name for p in (matches / "games").glob("*")} - ids
                    or service["stop_reason"] == "schedule_finished" and not complete):
                raise ValueError("Incomplete normal stop or original game outside the admitted schedules")
        return design, locks.get("refine"), locks.get("confirm"), stages


_stages = SearchStages(FINE.name, "fine_search", INPUTS, choices, input_manifest)
schedule_record = _stages.schedule_record
prepare = _stages.prepare
load_inputs = _stages.load_inputs
decision = _stages.decision
play_stages = _stages.play_stages


def verify(run, pin):
    return _stages.verify(run, pin, load_inputs(run, pin))
