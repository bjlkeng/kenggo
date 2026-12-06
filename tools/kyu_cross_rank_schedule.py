"""Freeze the approved two-panel KengGo self-play schedule and its measured inputs."""

import argparse
from pathlib import Path
import re
import subprocess

from kenggo.canonical_data import digest
from kenggo.checkpoints import file_hash, json_hash, read_json, save_json
from kenggo.go import ACTION_LIMIT, Game, PASS, RULES, SIZE, opponent
from kyu_gpu_engine import CONFIG as REFEREE_CONFIG, MODEL as REFEREE_MODEL, NATIVE, RUNTIME
from kyu_selfplay_openings import dihedral_key, SCOPES
from kyu_selfplay_projection import ANCHORS, NEIGHBORS, OPENING_PLIES, PANELS


ROOT = Path(__file__).resolve().parents[1]
BASE = "d47dae0f7c045190dfa718cef302b6a02b04cd09"
PREFLIGHT = {"path": "manifests/e4_four_core_preflight_v1.json",
             "sha256": "7887a05409e0770d42330209efcef8c0abf40d58a1395297de8201cb69dc7ecf"}
OLD = "runs/e4-cross-rank-preflight-2026-12-05"
START_UTC = "2026-12-06T02:00:00Z"
GAME_DEADLINE_UTC = "2026-12-07T13:00:00Z"
DEADLINE_UTC = "2026-12-07T14:00:00Z"
SEED_DOMAIN = "e4-cross-rank-selfplay-player-v1"
COST_CHECKPOINT_SLOTS = 128
FREEZE_SCHEMA = "kyu_cross_rank_freeze_v1"
SCHEDULE_SCHEMA = "kyu_cross_rank_schedule_v1"


def _read(ref):
    return read_json(ROOT / ref["path"], ref["sha256"])


def _reference(index, path):
    return {"path": path, "sha256": index[path]}


def validate_openings(deck, expected_digest):
    rows = deck["openings"]
    if (deck["schema"] != "kyu_selfplay_openings_v1" or deck["plies"] != OPENING_PLIES
            or deck["selected"] != len(rows) or len(rows) != 64
            or digest(rows) != deck["deck_sha256"] or deck["deck_sha256"] != expected_digest):
        raise ValueError("Expected the sealed 64-opening, eight-ply deck")
    identities = {key: set() for key in ("source_id_sha256", "canonical_sha256", "sgf_sha256", "d4_sha256")}
    for i, row in enumerate(rows):
        actions = row["actions"]
        if (row["opening"] != i + 1 or row["cohort"] != SCOPES[i % len(SCOPES)]
                or len(actions) != OPENING_PLIES or any(type(a) is not int or not 0 <= a < PASS for a in actions)
                or digest(dihedral_key(actions)) != row["d4_sha256"]):
            raise ValueError("Opening order, cohort or action prefix differs from its contract")
        for key, seen in identities.items():
            value = row[key]
            if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) or value in seen:
                raise ValueError(f"Invalid or repeated opening {key}")
            seen.add(value)
        game = Game.new(komi_halfpoints=13)
        for action in actions:
            game = game.play(game.position.to_play, action)
        if game.status != "playing" or game.snapshot != row["snapshot"]:
            raise ValueError("Opening does not reproduce its neutral full-history snapshot")
    return rows


def _inputs(*, verify_assets=False):
    preflight = _read(PREFLIGHT)
    prior = preflight["protocol"]["previous_release"]
    checked = _read(prior)
    index = {r["path"]: r["sha256"] for r in checked["evidence_files"]}
    refs = {"four_core_preflight": PREFLIGHT, "gpu_preflight": prior,
            "match_plan": _reference({r["path"]: r["sha256"] for r in preflight["prior_and_protocol"]},
                                     "plan/e4_cross_rank_selfplay_v1.md"),
            "calibration": _reference(index, "manifests/e4_kyu_calibration_v1.json"),
            "config": _reference(index, "configs/e4_kyu_calibration_v1.json"),
            "deck": _reference(index, f"{OLD}/openings-v1.json"),
            "profile": _reference(index, f"{OLD}/engine/profile-v1.json")}
    original, config, deck, profile = [_read(refs[k]) for k in ("calibration", "config", "deck", "profile")]
    refs.update(selection=original["selection"], request=config["base_request"])
    selected = _read(refs["selection"])["selected"]
    request = _read(refs["request"])
    learned = request["learned_artifacts"]
    refs["checkpoint"] = {"path": learned["checkpoint_manifest"], "sha256": learned["checkpoint_sha256"]}
    refs["model_config"] = {"path": learned["config_path"], "sha256": learned["config_sha256"]}
    refs["normalizer"] = {"path": learned["normalizer_path"], "sha256": learned["normalizer_sha256"]}
    weights = _read(refs["checkpoint"])
    refs["weights"] = {"path": str(Path(learned["checkpoint_manifest"]).with_name(weights["file"])),
                       "sha256": weights["sha256"]}
    files = {"engine": RUNTIME / "usr/bin/katago", "model": REFEREE_MODEL, "config": REFEREE_CONFIG, "native": NATIVE}
    for name, path in files.items():
        refs["referee_" + name] = {"path": str(path.relative_to(ROOT)), "sha256": profile["artifacts"][name]}
    if verify_assets:
        for key in ("match_plan", "weights", "model_config", "normalizer", *("referee_" + k for k in files)):
            if file_hash(ROOT / refs[key]["path"]) != refs[key]["sha256"]:
                raise ValueError(f"Frozen input has changed: {key}")
    if (preflight["recommended_modes"] != {"raw": "four1", "search": "four1", "judge": "four"}
            or preflight["proposed_wall_cap_h"] != 36 or selected != original["selected"]
            or set(selected) != {f"{n}k" for n in range(1, 13)}
            or set(selected.values()) - config["arms"].keys() or config["arms"]["raw"] is not None
            or not learned["model_config"]["target_rank_only"] or weights["step"] != 250008
            or learned["checkpoint_sha256"] != checked["trained_checkpoint_sha256"]
            or checked["gpu_profile_sha256"] != refs["profile"]["sha256"]
            or profile["pass_visits"] != [32, 128] or profile["cleanup_visits"] != [32, 128]):
        raise ValueError("Prior releases do not describe the approved four-core GPU study")
    openings = validate_openings(deck, checked["opening_deck"]["ordering_sha256"])
    settings = {"inputs": refs, "selected_rules": selected, "arm_budgets": config["arms"],
                "checkpoint_step": weights["step"], "deck_sha256": deck["deck_sha256"],
                "gpu": profile["cuda_device_name"], "precision": "FP32", "workers": 4, "max_batch": 1,
                "cpu_affinity": preflight["protocol"]["cpu_affinity"], "physical_cores": 4,
                "max_judge_workers": 4, "match_limits": request["match_limits"],
                "referee_limits": profile["limits"], "referee_profile_id": profile["profile_id"]}
    return settings, openings


def _player_seeds(edge, opening, stronger_color, ranks):
    return {color: int(digest([SEED_DOMAIN, edge, opening, stronger_color, color, rank])[:8], 16)
            for color, rank in ranks.items()}


def build_slots(openings, selected):
    edges = [(w, s, "adjacent") for w, s in NEIGHBORS] + [(w, s, "wider") for w, s in ANCHORS]
    slots = []
    for row in openings:
        number = row["opening"]
        shift = 5 * (number - 1) % len(edges)
        rotated = edges[shift:] + edges[:shift]
        for swap in (0, 1):
            for i, (weaker, stronger, kind) in enumerate(rotated):
                panels = list(PANELS)
                if (i + number) % 2 == 0:
                    panels.reverse()
                edge = f"{weaker}-{stronger}"
                for panel in panels:
                    if number > PANELS[panel][int(kind == "wider")]:
                        continue
                    color = "BW"[(i + number + swap + int(panel == "rank_and_search")) % 2]
                    ranks = {color: stronger, opponent(color): weaker}
                    slots.append({"id": f"{panel}--{edge}--o{number:02d}--{color.lower()}",
                                  "panel": panel, "edge": edge, "kind": kind, "weaker": weaker, "stronger": stronger,
                                  "opening": number, "cohort": row["cohort"], "opening_actions": row["actions"],
                                  "opening_sha256": row["d4_sha256"], "stronger_color": color, "ranks": ranks,
                                  "arms": {c: "raw" if panel == "rank_only" else selected[r] for c, r in ranks.items()},
                                  "seeds": _player_seeds(edge, number, color, ranks)})
    seed_owners = {}
    for slot in slots:
        for color, seed in slot["seeds"].items():
            owner = (slot["edge"], slot["opening"], slot["stronger_color"], color)
            if seed_owners.setdefault(seed, owner) != owner:
                raise ValueError("Player seed collision between independent roles")
    if (len(slots) != 2512 or len({s["id"] for s in slots}) != len(slots)
            or any((i < COST_CHECKPOINT_SLOTS) != (s["opening"] <= 2) for i, s in enumerate(slots))):
        raise ValueError("The full schedule or two-pair cost checkpoint is incomplete")
    return slots


def _manifest(settings, source_commit, source_tree, schedule_pin):
    if not all(isinstance(value, str) and re.fullmatch("[a-f0-9]{40}", value) for value in (source_commit, source_tree)):
        raise ValueError("The source commit and tree must be full Git object IDs")
    return {**settings, "schema": FREEZE_SCHEMA, "bead": "kenggo-0nb.8", "review_base": BASE,
            "source_commit": source_commit, "source_tree": source_tree,
            "start_utc": START_UTC, "game_deadline_utc": GAME_DEADLINE_UTC, "deadline_utc": DEADLINE_UTC,
            "schedule": {"path": "schedule.json", "sha256": schedule_pin},
            "scheduled_games": {"rank_only": 1648, "rank_and_search": 864}, "cost_checkpoint_slots": COST_CHECKPOINT_SLOTS,
            "cost_checkpoint": {"opening_pairs_per_edge_per_panel": 2, "max_fault_or_unverified_fraction": 0.10,
                                "stop": "Stop on wrong GPU or CPU placement, or a fault/unverified fraction above 10%. "
                                        "Exclude verified unresolved endings from this fault rate.",
                                "projection": "Check throughput and remaining time from costs and failure reasons. "
                                              "A slower projection keeps the scheduled order until the game cutoff."},
            "rules": {"contract": RULES, "size": SIZE, "komi_halfpoints": 13, "opening_plies": OPENING_PLIES,
                      "action_limit": ACTION_LIMIT, "candidate": "stronger_color", "pass_correction": False,
                      "resignation": False, "judging": "exact first, then pinned GPU referee",
                      "mover_input": "own rank, missing clocks", "search_rollout_rank": "searching player's rank"},
            "seeds": {"domain": SEED_DOMAIN, "input": ["domain", "edge", "opening", "stronger_color", "color", "rank"],
                      "method": "First four SHA256 bytes of compact sorted-key JSON, unsigned big-endian. "
                                "The dealt opening consumes no player RNG draws; both panels share seeds."},
            "statistics": {"bootstrap_seed": 2026120608, "resamples": 100000, "pointwise_alpha": 0.05,
                           "adjusted_alpha": 0.05 / 11, "max_unresolved": 0.10, "require_verified_coverage": True,
                           "seed_derivation": "First eight SHA256 bytes of compact JSON [base,edge,analysis], big-endian. "
                                              "Analysis is rank_only, rank_and_search or shared.",
                           "resampling": "Resample whole color pairs within opening cohort. Share draws across panels "
                                         "for paired differences. Use the bounded-mean fallback for constant endpoints.",
                           "decisions": "For each primary adjacent raw edge, compare the adjusted two-sided interval "
                                        "with 50%. Every missing, faulty or unverified game counts as unresolved. "
                                        "Report both endpoint assignments for unresolved games and give each draw half a point. "
                                        "Wider edges and the search panel are descriptive."}}


def _source(expected):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True, timeout=30).strip()
    head, tree = git("rev-parse", "HEAD", "HEAD^{tree}").splitlines()
    if expected is not None and head != expected:
        raise ValueError("The checkout differs from the requested source commit")
    if git("status", "--short", "--untracked-files=all"):
        raise ValueError("Freeze from the clean reviewed production checkout")
    return head, tree


def _schedule(openings, settings, commit, tree):
    return {"schema": SCHEDULE_SCHEMA, "source_commit": commit, "source_tree": tree,
            "slots": build_slots(openings, settings["selected_rules"])}


def write_freeze(run, expected_source=None):
    run = Path(run)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "freeze.json").exists():
        raise FileExistsError(run / "freeze.json")
    settings, openings = _inputs(verify_assets=True)
    commit, tree = _source(expected_source)
    schedule = _schedule(openings, settings, commit, tree)
    try:
        pin = save_json(run / "schedule.json", schedule)
    except FileExistsError:
        # An interruption may leave the complete schedule before the freeze is linked.
        pin = json_hash(schedule)
        read_json(run / "schedule.json", pin)
    return save_json(run / "freeze.json", _manifest(settings, commit, tree, pin))


def load_schedule(run, freeze_sha256):
    run = Path(run)
    frozen = read_json(run / "freeze.json", freeze_sha256)
    settings, openings = _inputs()
    commit, tree = frozen["source_commit"], frozen["source_tree"]
    schedule = _schedule(openings, settings, commit, tree)
    schedule_pin = json_hash(schedule)
    if frozen != _manifest(settings, commit, tree, schedule_pin):
        raise ValueError("The freeze does not match the approved inputs or schedule")
    record = read_json(run / "schedule.json", schedule_pin)
    return frozen, record["slots"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source-commit", help="Require this exact clean source revision")
    args = parser.parse_args()
    print(write_freeze(args.run, args.source_commit))


if __name__ == "__main__":
    main()
