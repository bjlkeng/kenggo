"""Pin one change to the scratch model's 12k move rule and replay both matchups."""

from pathlib import Path

from kenggo.rank_gap_study import CONFIRM, FINE, LIGHT
import fine_search_design as fine
from fine_search_study import model_inputs
from kyu_cross_rank_runtime import create, fingerprint, read
from kyu_joint_game import JointGameWorker, validate_slot
from kyu_joint_schedule import digest, make_slots
from kyu_joint_statistics import RANKS, target_score
from rank_gap_retrain_games import session_lock
from run_rank_gap_retrain import frozen_root, source_receipt
from scratch_light_study import BLOCK
from verify_scratch_light import original_service, reconstruct


ROOT = Path(__file__).resolve().parents[1]
INPUTS = "manifests/e4_12k_confirmation_inputs_v1.json"
PREVIOUS = "runs/" + FINE.name + "/"
PRIOR = {
    "design.json": "b6155553a4a66e3f2f9bb65a6f7e86b900812205cd659f78f4817e4d3e9d2e4d",
    "selection.json": "af50048193faae38a95434473270f4650cc2d202bc3aae58bec09d0859b3b7a2",
    "matches/freeze.json": "5b003cd8d73565e38dab9db47405fea696aa5fec4dbb3c852b8eb0bf6d916b07",
    "publication-v1/summary.json": "5169a0fc36f27b478e0d17aa8de7264581fed5d9f93faa4fd2546ad4dc6bdac0",
}
RELEASE = "manifests/e4_fine_search_v1.json"
RELEASE_PIN = "0e1f7541f8aef7b689785cf0d2d73e5c2850b7ecad92ea6a72b5e5422c79449a"
DOMAIN = "e4-12k-confirmation-20261217-v1"
MATCHUPS = (("sl", "12k"), ("self", "12k-11k"))
METHODS = ("incumbent", "locked")
PAIRS = 600
STAGE_COUNTS = {"confirm": PAIRS * 8}
GAME_END = "2026-12-18T06:05:00Z"
REPORT_END = "2026-12-18T10:05:00Z"
DRAWS = 20_000
SEED = 2026121701
TOLERANCE = .05


def prior_file(name):
    return read(ROOT / PREVIOUS / name, PRIOR[name])


def recipes(prior, ladder):
    current = {rank: prior["recipes"][rank]["incumbent"] for rank in RANKS}
    changed = prior["recipes"]["12k"][ladder["12k"]]
    if (current["12k"] != [["raw", 150], ["greedy", 850]]
            or changed != [["raw", 150], ["greedy", 750], ["direct5", 100]]
            or current["11k"] != [["raw", 120], ["greedy", 824], ["direct5", 56]]
            or ladder["11k"] != "incumbent"):
        raise ValueError("Expected the two previously tested 12k rules with unchanged 11k")
    return {"incumbent": current, "locked": {**current, "12k": changed}}


def stage_slots(design):
    protocol = {"seed_domain": DOMAIN, "controls": list(METHODS), "candidate_order": [],
                "screen_pairs": [0], "confirm_pairs": [PAIRS]}
    inputs = {"openings": [None, None, *design["openings"]], "protocol": protocol, "recipes": design["recipes"]}
    options = JointGameWorker.options_for_game()
    slots = []
    for index in range(PAIRS):
        for slot in make_slots(inputs, "confirm", METHODS, 1, offset=index):
            if (slot["panel"], slot["edge"]) not in MATCHUPS:
                continue
            same = slot["panel"] == "sl"
            slot.update(strong_arm=slot["method"] if same else "incumbent",
                        weak_arm=None if same else slot["method"])
            validate_slot(slot, options)
            slots.append(slot)
    if len(slots) != STAGE_COUNTS["confirm"] or len({s["id"] for s in slots}) != len(slots):
        raise ValueError("Missing or repeated assignment")
    return slots


def build_design():
    from fine_openings import build_deck
    prior = prior_file("design.json")
    choice = prior_file("selection.json")
    deck = build_deck(pairs={"confirm": PAIRS}, additional=prior["openings"])
    design = {"schema": "confirm_12k_design_v1", **deck, "seed_domain": DOMAIN, "pairs": PAIRS,
              "recipes": recipes(prior, choice["ladder"]), "prior_sha256": PRIOR}
    slots = stage_slots(design)
    light = read(ROOT / "runs" / LIGHT.name / "design.json", fine.PRIOR_DESIGN)
    used = fine.previous_scratch_seeds(light)
    used.update(v for phase in fine.PAIRS for s in fine.base_slots(prior, phase) for v in s["seeds"].values())
    seeds = [{v for s in slots if s["method"] == m for v in s["seeds"].values()} for m in METHODS]
    if len(seeds[0]) != len(slots) or seeds[0] != seeds[1] or used.intersection(seeds[0]):
        raise ValueError("Missing, reused or previously exposed player seeds")
    design["seed_audit"] = {"unique_player_seeds": len(seeds[0]), "excluded_seeds": len(used), "overlap": 0}
    return design, slots


def input_manifest(design, slots):
    model = model_inputs()
    prior = prior_file("matches/freeze.json")
    read(ROOT / RELEASE, RELEASE_PIN)
    report = prior_file("publication-v1/summary.json")
    if (report["checkpoint"] != model["checkpoint"]
            or any(prior[k] != v for k, v in model.items() if k != "engine_code_sha256")
            or prior["engine_code_sha256"] | {"src/kenggo/rank_gap_study.py":
                model["engine_code_sha256"]["src/kenggo/rank_gap_study.py"]} != model["engine_code_sha256"]):
        raise ValueError("The scratch model, engines or placement changed")
    return {"schema": "confirm_12k_inputs_v1", "base": CONFIRM.base, "bead": "kenggo-0nb.14",
            "plan": {"path": CONFIRM.plan, "sha256": fingerprint(ROOT / CONFIRM.plan)},
            "prior_release": {"path": RELEASE, "sha256": RELEASE_PIN}, "prior_files": PRIOR,
            "model_and_engines": model, "design_digest": digest(design), "slots_sha256": digest(slots),
            "scheduled": STAGE_COUNTS, "pairs": PAIRS, "recipes": design["recipes"],
            "opening_deck_sha256": design["deck_sha256"], "opening_audit": design["opening_audit"],
            "sources": design["sources"], "seed_domain": DOMAIN, "seed_audit": design["seed_audit"],
            "targets": {f"{p}/{e}": target_score(p, e) for p, e in MATCHUPS}, "resamples": DRAWS,
            "resample_seed": SEED, "one_sided_alpha": .025, "observed_error_limit": TOLERANCE,
            "game_cutoff_utc": GAME_END, "report_cutoff_utc": REPORT_END}


def schedule_record(slots, design_pin):
    return {"schema": "confirm_12k_schedule_v1", "stage": "confirm", "slots": [s["id"] for s in slots],
            "slots_sha256": digest(slots), "selection_sha256": None, "design_sha256": design_pin}


def freeze_record(run, source_pin, design, slots):
    if ROOT != frozen_root(run, "matches", source_pin):
        raise ValueError("Use the registered source tree")
    source = read(source_receipt(run, "matches"), source_pin)
    inputs = read(ROOT / INPUTS)
    if inputs != input_manifest(design, slots) or source["plan_sha256"] != inputs["plan"]["sha256"]:
        raise ValueError("Model, plan, starts or assignments differ from versioned inputs")
    return {"schema": "confirm_12k_game_freeze_v1", "name": CONFIRM.name, **inputs["model_and_engines"],
            "source_sha256": source_pin, "source_commit": source["commit"], "source_tree": source["tree"],
            "plan_sha256": source["plan_sha256"], "inputs": {"path": INPUTS, "sha256": fingerprint(ROOT / INPUTS)},
            "slots_sha256": inputs["slots_sha256"], "design_sha256": fingerprint(run / "design.json"),
            "confirm_schedule_sha256": fingerprint(run / "schedules/confirm.json"),
            "game_cutoff_utc": GAME_END, "report_cutoff_utc": REPORT_END, "scheduled": STAGE_COUNTS,
            "block_size": BLOCK}


def prepare(run, source_pin):
    if ROOT != frozen_root(run, "matches", source_pin):
        raise ValueError("Prepare must use the registered source tree")
    design, slots = build_design()
    (run / "schedules").mkdir()
    (run / "matches").mkdir()
    create(run / "design.json", design)
    create(run / "schedules/confirm.json", schedule_record(slots, fingerprint(run / "design.json")))
    freeze = run / "matches/freeze.json"
    create(freeze, freeze_record(run, source_pin, design, slots))
    return fingerprint(freeze)


def load_inputs(run, pin):
    frozen = read(run / "matches/freeze.json", pin)
    design, slots = build_design()
    if (read(run / "design.json", frozen["design_sha256"]) != design
            or read(run / "schedules/confirm.json", frozen["confirm_schedule_sha256"])
            != schedule_record(slots, frozen["design_sha256"])
            or frozen != freeze_record(run, frozen["source_sha256"], design, slots)):
        raise ValueError("Original freeze or assignments differ")
    return frozen, design, slots


def play_stages(run, pin, frozen, design, slots, run_stage, progress):
    run_stage("confirm", slots)
    return "schedule_finished"


def verify(run, pin):
    matches = run / "matches"
    frozen, design, slots = load_inputs(run, pin)
    with session_lock(matches):
        service = original_service(run, pin)
        result = reconstruct(run, "confirm", slots, pin, frozen, service)
        complete = result["attempted"] == len(slots) and result["blocks_complete"] == (len(slots) + BLOCK - 1) // BLOCK
        if ({p.name for p in (matches / "blocks").glob("*")} - set(STAGE_COUNTS)
                or {p.name for p in (matches / "games").glob("*")} - {s["id"] for s in slots}
                or service["stop_reason"] == "schedule_finished" and not complete):
            raise ValueError("Unexpected games or incomplete normal stop")
    return design, slots, result["rows"]
