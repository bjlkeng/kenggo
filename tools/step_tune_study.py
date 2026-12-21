"""Freeze the two level adjustments on the existing ten-worker scratch setup."""

from kenggo.rank_gap_study import STEP, TEN, WIDE
from fine_search_study import ROOT, SearchStages, model_inputs
from kyu_cross_rank_runtime import fingerprint, read
from kyu_joint_schedule import digest
from kyu_joint_statistics import RANKS, target_score
from scratch_light_study import assignment_digest
import step_tune_design as choices


INPUTS = "manifests/e4_step_tune_inputs_v1.json"
PREVIOUS = "3597c9b305faba84ebe91f9a15fcb48a5f219bfb87f20ec75e153fb62defd958"
RELEASE = {"path": "manifests/e4_wide_search_v1.json",
           "sha256": "99dbbe0c66c3158c138fa0b91487eacd7e609c20c8b2ea968b9fb66eda3bc411"}
SUMMARY = {"path": f"runs/{WIDE.name}/publication-v1/summary.json",
           "sha256": "451fc217c4e48b7c9679e7de4a8ec6bf094de5b2eabbb727a7148e65a4d6212d"}
GAME_END = "2026-12-22T18:00:00Z"
REPORT_END = "2026-12-23T02:00:00Z"
STAGE_COUNTS = choices.COUNTS
SEED = 2026122101
DRAWS = 20000
MIN_GAIN = .02


def input_manifest(design, screen):
    prior = read(ROOT / "runs" / WIDE.name / "matches/freeze.json", PREVIOUS)
    read(ROOT / RELEASE["path"], RELEASE["sha256"])
    summary = read(ROOT / SUMMARY["path"], SUMMARY["sha256"])
    model = dict(model_inputs(), affinity=list(TEN.cpus), workers=TEN.workers)
    files = model["engine_code_sha256"]
    placement = "src/kenggo/rank_gap_study.py"
    if (any(prior[k] != v for k, v in model.items() if k != "engine_code_sha256")
            or prior["engine_code_sha256"] | {placement: files[placement]} != files
            or summary["checkpoint"] != model["checkpoint"]
            or summary["locked_ladder"] != read(ROOT / choices.LOCK["path"], choices.LOCK["sha256"])["ladder"]):
        raise ValueError("Expected the wide study’s policy, locked proposal, engines and placement")
    shortlist = dict.fromkeys(choices.EDGES, ["step1", "step2"])
    ladder = {r: "step1" if r in choices.EDGES else choices.BASE for r in RANKS}
    pins = {"screen": assignment_digest(screen)}
    for stage, example in (("refine", shortlist), ("confirm", ladder)):
        pins[stage] = assignment_digest(choices.stage_slots(design, stage, example))
    return {"schema": "step_tune_inputs_v1", "base": STEP.base, "bead": "kenggo-0nb.16",
            "plan": {"path": STEP.plan, "sha256": fingerprint(ROOT / STEP.plan)},
            "prior_game_freeze_sha256": PREVIOUS, "prior_release": RELEASE, "prior_summary": SUMMARY,
            "model_and_engines": model, "design_digest": digest(design), "opening_deck_sha256": design["deck_sha256"],
            "opening_audit": design["opening_audit"], "sources": design["sources"],
            "seed_domain": design["seed_domain"], "seed_audit": design["seed_audit"],
            "recipes": design["recipes"], "openings_per_stage": choices.PAIRS, "scheduled": STAGE_COUNTS,
            "pairs_per_confirmation_opening": choices.REPEATS,
            "reference_scores": {f"{p}/{e}": target_score(p, e) for p, e in choices.MATCHUPS},
            "bands_bp": {k: list(v) for k, v in choices.BANDS.items()}, "min_imbalance_reduction": MIN_GAIN,
            "paired_draws": DRAWS, "resample_seed": SEED, "one_sided_alpha": .025,
            "assignment_sha256": pins, "screen_slots_sha256": digest(screen),
            "game_cutoff_utc": GAME_END, "report_cutoff_utc": REPORT_END}


_stages = SearchStages(STEP.name, "step_tune", INPUTS, choices, input_manifest)
schedule_record = _stages.schedule_record
prepare = _stages.prepare
load_inputs = _stages.load_inputs
decision = _stages.decision
play_stages = _stages.play_stages


def verify(run, pin):
    return _stages.verify(run, pin, load_inputs(run, pin))
