import csv
from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import report_scratch_light as report
from test_report_rank_gap_retrain import diagnostics, save


def fixtures(screen_pairs, confirm_pairs):
    study = report.study
    ranks = report.paired.RANKS
    openings = [{"opening": i + 1, "cohort": list(report.COHORTS)[i % 2], "d4_sha256": report.paired.digest(i),
                 "actions": [i, 11, 22, 33, 44, 55, 66, 77]}
                for i in range(screen_pairs + confirm_pairs)]
    return {"openings": openings, "seed_domain": "test-standalone-report",
            "recipes": study._recipes({r: [["raw", 350], ["greedy", 650]] for r in ranks})}


def training_history(root):
    p = report.paired
    selected = save(root / "selected.json", {"fit": "scratch"})
    checkpoint = save(root / "checkpoint.json", {"fixture": "checkpoint"})
    checkpoints, intervals = [], []
    for i in range(13):
        step = i * 7_813
        checkpoints.append({"round": i, "sampler_step": step, "lifetime_updates": step,
                            "training_monitor": diagnostics(i, 421), "validation": diagnostics(i, 573)})
        if i:
            intervals.append({"epoch": i, "next_step": step, "policy_loss": 2.3, "value_loss": 1.4})
    series = {"completed_updates": step, "epoch_metrics": intervals, "validation_metrics": checkpoints,
              "selected_sampler_step": step, "final_checkpoint": checkpoint}
    fit = report.learning_review.normalize({"bundle_id": selected["sha256"], "training": {"scratch": series},
                                            "evaluations": {}}, {"source": selected})
    history = {"schema": "learning_review_v1", "runs": [fit], "history_sources": [], "catalog": None}
    page = root / "review.html"
    page.write_text(report.learning_review.insert("<main></main>", history))
    prior = {"outputs": [p.ref(page)], "overall": {k: {arm: {"bounds": [.035, .04]} for arm in p.ARMS}
                                                   for k in ("sl", "self", "joint")}}
    release = save(root / "release.json", {"model": selected, "comparisons": {"warm": prior, "original": prior},
                                           "report": p.ref(page)})
    return release, checkpoint


def reduced(slot, outcome):
    return {"id": slot["id"], "outcome": outcome, "verified": True, "reason": "fixture",
            "slot_sha256": report.paired.digest(slot)}


def archive(root, *, interrupted=False):
    run = root / "run"
    release, checkpoint = training_history(root)
    p, study = report.paired, report.study
    design = fixtures(study.PAIRS["screen"], study.PAIRS["confirm"])
    design_pin = save(run / "design.json", design)
    screen, confirm, attempted = study.screen_slots(design), [], set()
    def schedule_record(stage, slots, lock_pin):
        return {"stage": stage, "design_sha256": design_pin["sha256"], "selection_sha256": lock_pin,
                "slots_sha256": p.digest(slots), "slots": [s["id"] for s in slots]}
    screen_pin = save(run / "schedules/screen.json", schedule_record("screen", screen, None))
    freeze = save(run / "matches/freeze.json", {"design_sha256": design_pin["sha256"], "checkpoint": checkpoint,
                                                "screen_schedule_sha256": screen_pin["sha256"]})
    stop = "process_ended_without_stop" if interrupted else "schedule_finished"
    stop_pin = None if interrupted else save(run / "matches/production-stop.json", {"reason": stop})["sha256"]
    costs = save(run / "matches/service-costs.json", {"cpu_seconds": 400., "elapsed_seconds": 102.,
                                                       "gpu_reservation_seconds": 100., "exit_status": 0, "result": "success"})
    lock, lock_pin, confirm_rows = None, {"sha256": None}, []
    for stage in ("screen", "confirm"):
        slots = screen if stage == "screen" else confirm
        if slots:
            schedule = save(run / f"schedules/{stage}.json", schedule_record(stage, slots, lock_pin["sha256"]))
        else:
            schedule = {"sha256": None}
        rows = []
        for index, s in enumerate(slots):
            good = s["strong_arm"] == "soft" and s["weak_arm"] in (None, "soft")
            outcome = "L" if good and s["stronger_color"] == "W" else "W"
            if stage == "confirm" and index == 0:
                outcome = "U"
            if completed := (not interrupted or index < 5):
                (run / "matches/games" / s["id"]).mkdir(parents=True)
                attempted.add(s["id"])
            rows.append(reduced(s, outcome) if completed else dict(reduced(s, "U"), verified=False, reason="not_started"))
        save(run / f"matches/verified-{stage}.json", {"stage": stage, "freeze_sha256": freeze["sha256"],
             "schedule_sha256": schedule["sha256"], "service_costs_sha256": costs["sha256"], "checkpoint": checkpoint,
             "stop_sha256": stop_pin, "origin_sha256": None,
             "stop_reason": stop, "scheduled": len(slots), "attempted": sum(s["id"] in attempted for s in slots), "rows": rows})
        if stage == "screen" and not interrupted:
            lock = {**study.select(design, slots, rows), "freeze_sha256": freeze["sha256"],
                    "screen_schedule_sha256": schedule["sha256"], "screen_rows_sha256": p.digest(rows)}
            lock_pin = save(run / "selection.json", lock)
            confirm = study.confirm_slots(design, lock["ladder"])
        if stage == "confirm":
            confirm_rows = rows
    return release, (run, design, lock, confirm, confirm_rows)


class ScratchLightReportTests(unittest.TestCase):
    def test_rejects_changed_trial_role_recipe_and_original_identity(self):
        pairs = {"screen": 2, "confirm": 4}
        with patch.object(report.study, "PAIRS", pairs):
            design = fixtures(2, 4)
            ladder = {r: "soft" for r in report.paired.RANKS}
            slots = report.study.confirm_slots(design, ladder)
            rows = [reduced(s, "D") for s in slots]
            i = next(i for i, s in enumerate(slots) if s["method"] == "locked" and s["panel"] == "self")
            for field, value in (("seeds", {"B": 999, "W": 234}), ("cohort", "different"),
                    ("block_sha256", "different"), ("arms", {"B": "human", "W": "mixture"}),
                    ("recipes", {"B": [["raw", 1000]], "W": [["greedy", 1000]]}), ("weak_arm", "five")):
                changed = deepcopy(slots)
                changed[i][field] = value
                with self.subTest(field=field), self.assertRaises(ValueError):
                    report.confirmation(design, ladder, changed, rows, draws=20)
            for fault in ({"id": rows[1]["id"]}, {"outcome": "L", "verified": False}):
                with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, "ordered replay"):
                    report.confirmation(design, ladder, slots, [dict(rows[0], **fault), *rows[1:]], draws=20)
            self.assertTrue(all(r["id"] == s["id"] for r, s in zip(rows, slots, strict=True)))

    def test_family_bounds_use_shared_opening_draws_and_unresolved_assignments(self):
        with patch.object(report.study, "PAIRS", {"screen": 2, "confirm": 16}):
            design = fixtures(2, 16)
            ladder = {r: "five" for r in report.paired.RANKS}
            slots = report.study.confirm_slots(design, ladder)
        rng = np.random.default_rng(2345)
        cells = report.paired.CELLS
        values = np.zeros((16, 2, len(cells), 2))
        rows = []
        for s in slots:
            mi = report.METHODS.index(s["method"])
            ci = cells.index((s["panel"], s["edge"]))
            score = rng.choice(["W", "L", "D", "U"], p=[.36 + .21 * mi, .50 - .21 * mi, .09, .05]).item()
            rows.append(reduced(s, score))
            values[s["opening"] - 3, mi, ci] += np.asarray(report.SCORES[score]) / 2
        draws = 560
        before = deepcopy(rows)
        result = report.confirmation(design, ladder, slots, rows, draws=draws)
        self.assertEqual(rows, before)
        independent = np.random.default_rng(report.paired.SEED)
        resampled = np.zeros((draws, 2, len(cells), 2))
        for start in (0, 1):
            subset = values[start::2]
            pick = independent.integers(0, len(subset), size=(draws, len(subset)))
            resampled += subset[pick].mean(axis=1) / 2
        target = report.paired.TARGETS
        def gains(scores):
            lo, hi = scores[..., 0], scores[..., 1]
            errors = np.stack((np.maximum(0., np.maximum(lo - target, target - hi)),
                               np.maximum(abs(lo - target), abs(hi - target))), axis=-1)
            a, b = errors[..., :12, :].mean(axis=-2), errors[..., 12:, :].mean(axis=-2)
            both = np.stack((a, b, np.maximum(a, b)), axis=-2)
            return both[..., 0, :, 0] - both[..., 1, :, 1]
        sample = gains(resampled)
        expected = np.minimum(np.quantile(sample, .05 / 3, axis=0), gains(values.mean(axis=0)))
        bound = result["promotion_bounds"]
        np.testing.assert_allclose([bound["sl_regression_upper"], bound["self_regression_upper"],
                                    bound["joint_improvement_lower"]], [-expected[0], -expected[1], expected[2]])
        self.assertEqual(result["coverage"]["locked"]["U"], sum(r["outcome"] == "U" and s["method"] == "locked"
                                                                for r, s in zip(rows, slots, strict=True)))

    def test_promotion_requires_simultaneous_thresholds_quality_and_all_original_games(self):
        b = {"joint_improvement_lower": .001, "sl_regression_upper": .05, "self_regression_upper": .04}
        result = {"quality_failures": {"incumbent": [], "locked": []}, "promotion_bounds": b}
        for candidate, identical, complete, finished, recommended in (
                (result, False, True, True, "locked"), (result, False, False, True, "incumbent"),
                (result, False, True, False, "incumbent"), (result, True, True, True, "incumbent"),
                (dict(result, quality_failures={"locked": ["self: more than 20% unresolved"]}), False, True, True, "incumbent"),
                (dict(result, promotion_bounds=dict(b, sl_regression_upper=.051)), False, True, True, "incumbent"),
                (dict(result, promotion_bounds=dict(b, joint_improvement_lower=0)), False, True, True, "incumbent")):
            self.assertEqual(report.decide(candidate, identical, complete, finished)["recommended"], recommended)

    def test_completed_holdout_with_a_screen_replay_disagreement_keeps_the_original_lock_and_control(self):
        pairs = {"screen": 2, "confirm": 4}
        with patch.object(report.study, "PAIRS", pairs), patch.object(report, "SCREEN_GAMES", 335 * 4), \
                patch.object(report, "COHORTS", {k: 2 for k in report.COHORTS}), TemporaryDirectory() as tmp:
            release, args = archive(Path(tmp))
            run = args[0]
            path = run / "matches/verified-screen.json"
            data = report.paired.read(path)
            first = data["rows"][0]
            fresh = {**first, "outcome": "L" if first["outcome"] == "W" else "W"}
            data["rows"][0] = {**fresh, "verified": False, "outcome": "U", "reason": "conflicting_original_replay",
                               "first_replay": first, "final_replay": fresh}
            path.write_text(json.dumps(data))
            original_lock = (run / "selection.json").read_bytes()
            with patch.object(report, "RELEASE", release):
                report.publish(*args)
            result = report.paired.read(run / "publication-v1/summary.json")
            self.assertEqual(result["decision"]["recommended"], "incumbent")
            self.assertEqual(result["decision"]["replay_conflicts"], 1)
            self.assertEqual(result["screen"]["U"], 1)
            self.assertEqual((run / "selection.json").read_bytes(), original_lock)

    def test_publication_reproduces_all_games_and_handles_unadmitted_confirmation(self):
        pairs = {"screen": 2, "confirm": 4}
        with patch.object(report.study, "PAIRS", pairs), patch.object(report, "SCREEN_GAMES", 335 * 4), \
                patch.object(report, "COHORTS", {k: 2 for k in report.COHORTS}):
            for interrupted in (False, True):
                with self.subTest(interrupted=interrupted), TemporaryDirectory() as tmp:
                    release, args = archive(Path(tmp), interrupted=interrupted)
                    run, design, lock, slots, rows = args
                    with patch.object(report, "RELEASE", release):
                        manifest = report.paired.pinned(report.publish(*args))
                        with self.assertRaises(FileExistsError):
                            report.publish(*args)
                        copy = report.paired.pinned(report.publish(*args, name="audit"))
                        self.assertEqual(copy["artifacts"], manifest["artifacts"])
                        if rows:
                            changed = [dict(rows[0], reason="substituted"), *rows[1:]]
                            with self.assertRaisesRegex(ValueError, "original native replay"):
                                report.publish(run, design, lock, slots, changed, name="bad")
                            self.assertFalse((run / "bad").exists())
                    folder = run / "publication-v1"
                    summary = report.paired.read(folder / "summary.json")
                    html = (folder / "review.html").read_text()
                    self.assertIn('id="learning-review"', html)
                    self.assertEqual(summary["history"]["new_training_updates"], 0)
                    with (folder / "screen.csv").open() as f:
                        self.assertEqual(len(list(csv.DictReader(f))), 335)
                    with (folder / "recipes.csv").open() as f:
                        recipes = list(csv.DictReader(f))
                    self.assertEqual(len(recipes), 12)
                    self.assertEqual(json.loads(recipes[0]["recommended_recipe_per_1000"]),
                                     summary["recommended_recipes_per_1000"][recipes[0]["rank"]])
                    with (folder / "games.csv").open() as f:
                        games = list(csv.DictReader(f))
                    self.assertEqual(len({g["id"] for g in games}), len(games))
                    self.assertEqual(len(games), report.SCREEN_GAMES + len(slots))
                    self.assertEqual(sum(g["attempted"] == "True" for g in games), 5 if interrupted else len(games))
                    compact = (folder / "matched-scores.html").read_text()
                    self.assertEqual(compact.count('class="fill"'), 0 if interrupted else 46)
                    if interrupted:
                        self.assertIsNone(summary["confirmation"])
                        self.assertIsNone(summary["locked_ladder"])
                        self.assertEqual(summary["decision"]["recommended"], "incumbent")
                    else:
                        self.assertEqual(summary["confirmation"]["bootstrap_draws"], 20_000)
                        self.assertEqual(set(summary["locked_ladder"].values()), {"soft"})
                        self.assertEqual([g["id"] for g in games if g["stage"] == "confirm"], [s["id"] for s in slots])
                    for pin in manifest["artifacts"]:
                        self.assertEqual(pin["sha256"], report.paired.fingerprint(folder / pin["path"]))


if __name__ == "__main__":
    unittest.main()
