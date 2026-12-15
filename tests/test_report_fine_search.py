import csv
from functools import partial
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import fine_search_study as study
import report_fine_search as report
from test_fine_search import fixture
from test_report_scratch_light import reduced, save, training_history


def archive(run, checkpoint, *, partial_stage=None, conflicts=()):
    design = {**fixture(), "opening_audit": {"prior_overlap": 1}}
    design_pin = save(run / "design.json", design)["sha256"]
    stop = "game_deadline" if partial_stage else "schedule_finished"
    stop_pin = save(run / "matches/production-stop.json", {"reason": stop})["sha256"]
    costs = save(run / "matches/service-costs.json", {"cpu_seconds": 80, "elapsed_seconds": 20,
                 "gpu_reservation_seconds": 20, "exit_status": 0, "result": "success"})
    locks, stages, lock_pin, ladder = {}, {}, None, None
    for stage in study.STAGE_COUNTS:
        slots = study.choices.stage_slots(design, stage, ladder)
        schedule = save(run / f"schedules/{stage}.json", study.schedule_record(stage, slots, design_pin, lock_pin))
        if stage == "screen":
            freeze = save(run / "matches/freeze.json", {"design_sha256": design_pin, "checkpoint": checkpoint,
                          "screen_schedule_sha256": schedule["sha256"]})
        rows = []
        attempted = 3 if stage == partial_stage else len(slots)
        for i, s in enumerate(slots):
            changed = "incumbent" not in (s["strong_arm"], s["weak_arm"])
            score = "W" if changed and s["stronger_color"] == "B" else "L"
            if stage == "confirm" and s["opening"] == 3 and s["stronger_color"] == "W":
                score = "D"
            if i < attempted:
                (run / "matches/games" / s["id"]).mkdir(parents=True)
                rows.append(reduced(s, score))
            else:
                rows.append(dict(reduced(s, "U"), verified=False, reason="not_started"))
        stages[stage] = slots, rows
        save(run / f"matches/verified-{stage}.json", {"stage": stage, "freeze_sha256": freeze["sha256"],
             "schedule_sha256": schedule["sha256"], "service_costs_sha256": costs["sha256"], "checkpoint": checkpoint,
             "stop_sha256": stop_pin, "origin_sha256": None, "stop_reason": stop, "scheduled": len(slots),
             "attempted": attempted, "rows": rows})
        if stage == partial_stage or stage == "confirm":
            break
        lock = study.decision(design, stages, locks.get("screen"), freeze["sha256"], schedule["sha256"])
        locks[stage] = lock
        ladder = lock["ladder"]
        lock_pin = save(run / report.LOCKS[stage], lock)["sha256"]
    for stage in study.STAGE_COUNTS:
        stages.setdefault(stage, ([], []))
    for stage in conflicts:
        path = run / f"matches/verified-{stage}.json"
        data = study.read(path)
        first = data["rows"][0]
        final = dict(first, outcome="D")
        stages[stage][1][0] = data["rows"][0] = dict(final, outcome="U", verified=False,
                reason="conflicting_original_replay", first_replay=first, final_replay=final)
        save(path, data)
    return run, design, locks.get("screen"), locks.get("refine"), stages


class FineSearchReportTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.run = root / "run"
        release, self.checkpoint = training_history(root)
        overall = {p: {m: {"bounds": [.04, .05]} for m in report.light.METHODS} for p in ("joint", "sl", "self")}
        prior = save(root / "prior.json", {"checkpoint": self.checkpoint, "decision": {"recommended": "incumbent"},
                                          "confirmation": {"overall": overall}})
        pairs = {"screen": 1, "refine": 1, "confirm": 4}
        self.enterContext(patch.dict(study.choices.PAIRS, pairs))
        self.enterContext(patch.dict(study.choices.COUNTS, {"screen": 147 * 2, "refine": 68 * 2, "confirm": 46 * 8}))
        self.enterContext(patch.object(report, "PRIOR", prior))
        self.enterContext(patch.multiple(report.light, RELEASE=release, COHORTS=dict.fromkeys(report.light.COHORTS, 2),
                                         confirmation=partial(report.light.confirmation, draws=100)))
        self.output = self.run / "publication-v1"

    def table(self, key):
        with (self.output / f"{key}.csv").open() as stream:
            return list(csv.DictReader(stream))

    def test_full_publication_preserves_three_stages_and_history(self):
        args = archive(self.run, self.checkpoint)
        manifest = report.paired.pinned(report.publish(*args))
        with self.assertRaises(FileExistsError):
            report.publish(*args)
        self.assertEqual(manifest["artifacts"], report.paired.pinned(report.publish(*args, name="copy"))["artifacts"])
        for pin in manifest["artifacts"]:
            self.assertEqual(pin["sha256"], study.fingerprint(self.output / pin["path"]))
        result = study.read(self.output / "summary.json")
        self.assertEqual(result["decision"]["recommended"], "locked")
        self.assertEqual(result["locked_ladder"], args[3]["ladder"])
        self.assertEqual(result["history"]["new_training_updates"], 0)
        self.assertEqual(result["history"]["prior_search"]["source"], manifest["prior_search"])
        self.assertEqual(result["opening_audit"], args[1]["opening_audit"])
        for row in self.table("recipes"):
            self.assertEqual(json.loads(row["recommended_recipe_per_1000"]),
                             result["recommended_recipes_per_1000"][row["rank"]])
        self.assertEqual([len(self.table(k)) for k in ("screen", "refine", "recipes", "matchups")], [147, 68, 12, 23])
        self.assertEqual([r["id"] for r in self.table("games")], [s["id"] for slots, _ in args[4].values() for s in slots])
        self.assertEqual((self.output / "matched-scores.html").read_text().count('class="fill"'), 46)
        html = (self.output / "review.html").read_text()
        for tag in ('id="learning-review"', "Training monitor", "Validation", "historical context", "refine.csv", "contain 1 of"):
            self.assertIn(tag, html)

    def test_conflicts_keep_incumbent_and_separate_final_counts_from_original_fit(self):
        args = archive(self.run, self.checkpoint, conflicts=("screen", "refine"))
        report.publish(*args)
        result = study.read(self.output / "summary.json")
        self.assertEqual(result["decision"]["recommended"], "incumbent")
        self.assertEqual(result["decision"]["replay_conflicts"], 2)
        for stage, lock in zip(report.LOCKS, args[2:4], strict=True):
            self.assertEqual(study.read(self.run / report.LOCKS[stage]), lock)
            changed, = [r for r in self.table(stage) if r["U"] == "1"]
            self.assertEqual(changed["U_at_lock"], "0")
            self.assertEqual(changed["N"], "2")
            self.assertEqual(changed["fit_games_at_lock"], "2" if stage == "screen" else "4")
            self.assertTrue(changed["fitted_loss_at_lock"])
        self.assertTrue(all(r["recommended_arm"] == "incumbent" for r in self.table("recipes")))

    def test_partial_refinement_retains_unplayed_slots_without_confirmation(self):
        args = archive(self.run, self.checkpoint, partial_stage="refine")
        report.publish(*args)
        result = study.read(self.output / "summary.json")
        self.assertEqual(result["refine"]["attempted"], 3)
        self.assertEqual(result["refine"]["U"], result["refine"]["scheduled"] - 3)
        self.assertIsNone(result["locked_ladder"])
        self.assertIsNone(result["confirmation"])
        self.assertEqual(result["decision"]["recommended"], "incumbent")
        self.assertEqual(self.table("matchups"), [])
        self.assertTrue(all(not r["fitted_loss_at_lock"] for r in self.table("refine")))

    def test_incomplete_confirmation_keeps_all_games_and_rejects_adoption(self):
        args = archive(self.run, self.checkpoint, partial_stage="confirm")
        report.publish(*args)
        result = study.read(self.output / "summary.json")
        self.assertFalse(result["decision"]["all_planned_games_attempted"])
        self.assertEqual(result["decision"]["recommended"], "incumbent")
        self.assertEqual(result["confirm"]["unresolved_reasons"]["not_started"], study.STAGE_COUNTS["confirm"] - 3)
        self.assertEqual(len(self.table("matchups")), 23)

    def test_rejects_substituted_schedule_lock_or_final_replay(self):
        args = archive(self.run, self.checkpoint)
        slots, rows = args[4]["refine"]
        for obj, key in ((slots[0], "opening_sha256"), (args[2], "stage"), (rows[0], "reason")):
            with self.subTest(key=key), patch.dict(obj, {key: "substituted"}), self.assertRaises(ValueError):
                report.publish(*args)
            self.assertFalse(self.output.exists())
        path = self.run / "matches/verified-refine.json"
        rows[0]["reason"] = "changed after lock"
        save(path, dict(study.read(path), rows=rows))
        with self.assertRaisesRegex(ValueError, "inconsistent refine lock"):
            report.publish(*args)
