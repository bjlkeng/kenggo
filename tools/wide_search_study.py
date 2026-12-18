"""Freeze the joint grid, its paired assignments and the unchanged scratch model."""

from kenggo.rank_gap_study import CONFIRM, TEN, WIDE
from fine_search_study import ROOT, SearchStages, model_inputs
from kyu_cross_rank_runtime import fingerprint, read
from kyu_joint_schedule import digest
from kyu_joint_statistics import CELLS, RANKS, target_score
from scratch_light_study import assignment_digest
import wide_search_design as choices


INPUTS = "manifests/e4_wide_search_inputs_v1.json"
PREVIOUS = "4f3ead7abaeeeee6541e848265dde33f92ec9a6d559197fd325fbd95aea09458"
RELEASE = {"path": "manifests/e4_12k_confirmation_v1.json",
           "sha256": "0159159ba612c3c1b0d4070845df31a3f1192f92d02aa4431502f5a54e36f1c7"}
GAME_END = "2026-12-22T02:00:00Z"
REPORT_END = "2026-12-22T12:00:00Z"
STAGE_COUNTS = choices.COUNTS


def input_manifest(design, screen):
    prior = read(ROOT / "runs" / CONFIRM.name / "matches/freeze.json", PREVIOUS)
    read(ROOT / RELEASE["path"], RELEASE["sha256"])
    model = model_inputs()
    files = model["engine_code_sha256"]
    placement = "src/kenggo/rank_gap_study.py"
    if (any(prior[k] != v for k, v in model.items() if k != "engine_code_sha256")
            or prior["engine_code_sha256"] | {placement: files[placement]} != files):
        raise ValueError("The previous scratch model, inference or game settings changed")
    model.update(affinity=list(TEN.cpus), workers=TEN.workers)
    pins = {"screen": assignment_digest(screen)}
    for stage, example in (("refine", ["step1", "step2"]), ("confirm", "incumbent")):
        slots = choices.stage_slots(design, stage, dict.fromkeys(RANKS, example))
        pins[stage] = assignment_digest(slots)
    return {"schema": "wide_search_inputs_v1", "base": WIDE.base, "bead": "kenggo-0nb.15",
            "plan": {"path": WIDE.plan, "sha256": fingerprint(ROOT / WIDE.plan)},
            "prior_game_freeze_sha256": PREVIOUS, "prior_release": RELEASE, "model_and_engines": model,
            "design_digest": digest(design), "opening_deck_sha256": design["deck_sha256"],
            "opening_audit": design["opening_audit"], "sources": design["sources"],
            "seed_domain": design["seed_domain"], "seed_audit": design["seed_audit"],
            "recipes": design["recipes"], "pairs": design["pairs"], "scheduled": STAGE_COUNTS,
            "targets": {f"{p}/{e}": target_score(p, e) for p, e in CELLS},
            "assignment_sha256": pins, "screen_slots_sha256": digest(screen),
            "game_cutoff_utc": GAME_END, "report_cutoff_utc": REPORT_END}


_stages = SearchStages(WIDE.name, "wide_search", INPUTS, choices, input_manifest)
schedule_record = _stages.schedule_record
prepare = _stages.prepare
load_inputs = _stages.load_inputs
decision = _stages.decision
play_stages = _stages.play_stages


def verify(run, pin):
    return _stages.verify(run, pin, load_inputs(run, pin))
