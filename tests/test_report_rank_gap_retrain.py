import csv
from copy import deepcopy
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
import report_rank_gap_retrain as report
from export_rank_gap_scores import export as export_score_chart
from kyu_cross_rank_statistics import SCORES


def frozen():
    return {"protocol": report.read(report.ROOT / "configs/e4_joint_calibration_v1.json"),
            "recipes": {report.METHOD: {rank: [["greedy", 1000]] for rank in report.RANKS}},
            "openings": [{"opening": i, "cohort": list(report.COHORTS)[i % 2], "d4_sha256": report.digest(i),
                          "actions": list(range(8))} for i in range(1, 74)]}


def outcomes(slots, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for s in slots:
        score = rng.choice(["W", "L", "D", "U"], p=[.54, .40, .04, .02]).item()
        rows.append({"id": s["id"], "verified": score != "U", "reason": "fixture", "outcome": score})
    return {"scheduled": len(rows), "verified_games": sum(r["verified"] for r in rows), "rows": rows}


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False))
    return report.ref(path)


def diagnostics(i, sample):
    return {"diagnostic_sha256": report.digest(sample), "aggregate_ranks": ["2k", "1k"], "rows": 20,
            "policy_count": 20, "value_count": 18, "excluded_rank_rows": 2, "evaluated_rows": 22,
            "weighting": "equal ranks, game sides, valid moves", "nll": 3.0 - i / 10, "top1": .4 + i / 100, "value_mse": 1.2}


def fixture_run(root):
    run = root / "run"
    old = root / "old"
    freeze = frozen()
    old_freeze = save(old / "freeze.json", freeze)
    slots = report.make_slots(freeze, "confirm", [report.METHOD], 50, offset=4)
    old_cp = save(old / "old-checkpoint.json", {"id": "old"})
    pin = report.digest(slots)
    old_schedule = save(old / "schedule-v1.json", {"slots": [s["id"] for s in slots]})
    design = save(old / "inputs.json", {"checkpoint": old_cp, "schedule": {"slots_sha256": pin}})
    before, after = outcomes(slots, 9), outcomes(slots, 10)
    old_cells = report._prepare(slots, report.receipts(slots, before), (report.METHOD,)).cells
    before.update(schema="light_direct_100_summary_v1", inputs_sha256=design["sha256"], scheduled=2300,
                  schedule_sha256=old_schedule["sha256"], method=report.METHOD, analysis={"cells": old_cells})
    old_summary = save(old / "summary.json", before)
    training = run / "training"
    new_state = training / "checkpoint/state.pt"
    new_state.parent.mkdir(parents=True)
    new_state.write_bytes(bytes([80, 75, 0, 255, 128, 3]))
    state_pin = report.fingerprint(new_state)
    new_cp = save(new_state.with_name("manifest.json"), {"file": "state.pt", "sha256": state_pin})
    additions = save(training / "additions.json", {"games": list(range(87)), "base_rows": 3_999_997,
                                                   "added_rows": 17_840, "total_rows": 4_017_837})
    intervals, old_checkpoints = [], []
    for i in range(13):
        step = i * 7813
        record = {"interval": i, "updates": step, "lifetime_updates": 156252 + step, "training_monitor": diagnostics(i, 1),
                  "validation": diagnostics(i, 2), "online_training": None, "checkpoint": new_cp}
        if i:
            record["online_training"] = {"updates": 7813, "presented_examples": 7813 * 128, "policy_count": 7813 * 128,
                                         "value_count": 800000, "policy_loss": 1.8, "value_loss": 1.1, "added_rows": 45}
        intervals.append(save(training / f"interval-{i}.json", record))
        old_checkpoints.append({"round": i, "sampler_step": step, "lifetime_updates": record["lifetime_updates"],
                                "training_monitor": record["training_monitor"], "validation": record["validation"]})
    series = {"completed_updates": step, "training_rows": 3_999_997, "validation_metrics": old_checkpoints,
              "selected_sampler_step": step, "selected_round": 12, "final_checkpoint": old_cp}
    previous = report.learning_review.normalize({"bundle_id": "prior", "training": {"old": series}, "evaluations": {}}, {})
    history = {"schema": "learning_review_v1", "runs": [previous], "catalog": None, "history_sources": [], "history_status": "available"}
    old_page = old / "review-v1.html"
    old_page.write_text(report.learning_review.insert("<main></main>", history))
    release = old / "release.json"
    save(release, {"summary": old_summary, "input_manifest": design, "publication": [report.ref(old_page)],
                   "service_evidence": [old_schedule, old_freeze]})
    selected = save(training / "selected.json", {"interval": 12, "intervals": intervals, "checkpoint": new_cp,
                                                 "additions": additions, "updates": 93756, "lifetime_updates": 250008})
    common = {"old_freeze": old_freeze, "old_schedule": old_schedule, "old_summary": old_summary, "checkpoint": new_cp,
              "selected": selected, "slots_sha256": pin, "method": report.METHOD, "state_sha256": state_pin, "weights_sha256": report.digest(789)}
    new_freeze = save(run / "matches/freeze.json", common)
    for phase in ("training", "matches"):
        save(run / "operations" / f"started-{phase}.json", {"boot_id": "fixture", "systemd": {"Id": phase, "InvocationID": phase}})
        save(run / phase / "service-costs.json", {"schema": "rank_gap_retrain_service_costs_v1", "phase": phase,
             "cpu_seconds": 5, "elapsed_seconds": 7, "gpu_reservation_seconds": 7, "unit": phase, "invocation_id": phase,
             "boot_id": "fixture", "exit_status": 0, "result": "success"})
    save(run / "matches/verified.json", {"schema": "rank_gap_retrain_verified_v1", **common, **after, "attempted": 2300,
        "freeze_sha256": new_freeze["sha256"], "stop_reason": "schedule_finished",
        "service_costs_sha256": report.fingerprint(run / "matches/service-costs.json")})
    return run, release


class PairedRankReportTest(unittest.TestCase):
    def test_signs_unresolved_bounds_and_cluster_covariance(self):
        slots = report.make_slots(frozen(), "confirm", [report.METHOD], 12, offset=4)
        before, after = outcomes(slots, 11), outcomes(slots, 15)
        draws = 353
        result = report.compare(slots, before, after, draws=draws)
        # Reconstruct a single edge independently from the two original colors in each block.
        row = next(c for c in result["cells"] if c["edge"] == "7k-6k")
        groups = {}
        for slot, a, b in zip(slots, before["rows"], after["rows"], strict=True):
            if slot["edge"] == row["edge"]:
                unit = groups.setdefault(slot["cohort"], {}).setdefault(slot["opening"], [])
                unit.append([SCORES[a["outcome"]], SCORES[b["outcome"]]])
        rng = np.random.default_rng(report.SEED)
        sampled = np.zeros((draws, 2, 2))
        observed = np.zeros((2, 2))
        for name in sorted(groups):
            pairs = np.array([np.mean(groups[name][block], axis=0) for block in sorted(groups[name])])
            indices = rng.integers(len(pairs), size=(draws, len(pairs)))
            sampled += pairs[indices].mean(axis=1) / 2
            observed += pairs.mean(axis=0) / 2
        for i, arm in enumerate(report.ARMS):
            np.testing.assert_allclose(row[arm]["score"]["bounds"], observed[i])
        score_changes = sampled[:, 1] - sampled[:, 0, ::-1]
        np.testing.assert_allclose(row["score_change"]["interval95"], np.quantile(score_changes, [.025, .975], axis=0).diagonal(), atol=1e-12)
        def difference(scores):
            t = row["target"]
            nearest = np.maximum(0, np.maximum(scores[..., 0] - t, t - scores[..., 1]))
            farthest = np.max(abs(scores - t), axis=-1)
            return np.stack([nearest[..., 0] - farthest[..., 1], farthest[..., 0] - nearest[..., 1]], axis=-1)
        np.testing.assert_allclose(row["improvement"]["bounds"], difference(observed))
        ci = np.quantile(difference(sampled), [.025, .975], axis=0).diagonal()
        np.testing.assert_allclose(row["improvement"]["interval95"], ci)
        swapped = report.compare(slots, after, before, draws=draws)
        for metric in report.METRICS:
            for key in ("bounds", "interval95"):
                np.testing.assert_allclose(result["overall"][metric]["improvement"][key],
                                           -np.array(swapped["overall"][metric]["improvement"][key])[::-1], atol=1e-12)

    def test_blinded_identical_scores_keep_constant_endpoint_uncertainty(self):
        slots = report.make_slots(frozen(), "confirm", [report.METHOD], 8)
        a = outcomes(slots, 5)
        for row in a["rows"]:
            row.update(outcome="D", verified=True)
        a["verified_games"] = len(slots)
        b = deepcopy(a)
        score = report.compare(slots, a, b, draws=70)
        self.assertEqual(score["verdict"], "unclear")
        for cell in score["cells"]:
            self.assertEqual(cell["improvement"]["bounds"], [0., 0.])
            self.assertEqual(cell["score_change"]["methods"], ["hoeffding", "hoeffding"])
            self.assertLess(cell["score_change"]["interval95"][0], 0)
            self.assertGreater(cell["score_change"]["interval95"][1], 0)
        self.assertEqual(score["overall"]["joint"]["improvement"]["methods"], ["logical_bound", "logical_bound"])
        for row in b["rows"]:
            row.update(outcome="U", verified=False)
        b["verified_games"] = 0
        score = report.compare(slots, a, b, draws=70)
        self.assertEqual(score["verdict"], "quality")
        self.assertEqual(score["cells"][0]["score_change"]["bounds"], [-.5, .5])
        self.assertEqual(score["cells"][0]["improvement"]["bounds"], [-.5, 0.])

    def test_requires_each_full_original_identity_and_unverified_slots_receive_no_points(self):
        slots = report.make_slots(frozen(), "confirm", [report.METHOD], 3)
        data = outcomes(slots, 12)
        for edit in (lambda row: row.update(id=slots[-1]["id"]), lambda row: row.update(verified=False, outcome="W")):
            damaged = deepcopy(data)
            edit(damaged["rows"][0])
            with self.assertRaisesRegex(ValueError, "original ordered slot"):
                report.compare(slots, data, damaged, draws=10)

    def test_publication_joins_2300_slots_checks_pins_and_preserves_exports(self):
        with TemporaryDirectory() as text:
            root = Path(text)
            run, old_release = fixture_run(root)
            with patch.object(report, "OLD_RELEASE", old_release):
                manifest = report.pinned(report.publish(run))
                out = run / "publication/review-v1"
                s = report.read(out / "summary.json")
                self.assertEqual(s["bootstrap_draws"], 20000)
                self.assertEqual(s["cohort_pairs"], report.COHORTS)
                self.assertEqual(s["training"]["added_presentations"], 12 * 45)
                page = (out / "review.html").read_text()
                self.assertEqual(page.count('class="match"'), 23)
                self.assertEqual(page.count('class="fill"'), 46)
                self.assertEqual(page.count('data-focus="true"'), 6)
                self.assertIn('id="learning-review"', page)
                self.assertIn('id="match-filter"', page)
                compact = export_score_chart(out).read_text()
                labels = re.findall(r'<span class="value">([^<]+)</span>', compact)
                scores = [c[arm]["score"]["bounds"] for c in s["cells"] for arm in report.ARMS]
                self.assertEqual(len(labels), 46)
                self.assertTrue(any(".5%" in label for label in labels))
                for label, (low, high) in zip(labels, scores, strict=True):
                    numbers = [float(x.removesuffix("%")) for x in label.split(" to ")]
                    self.assertAlmostEqual(numbers[0], 100 * low)
                    self.assertAlmostEqual(numbers[-1], 100 * high)
                with self.assertRaises(FileExistsError):
                    export_score_chart(out)
                with (out / "games.csv").open() as f:
                    games = list(csv.DictReader(f))
                self.assertEqual(len(games), 2300)
                self.assertEqual(len({g["id"] for g in games}), 2300)
                self.assertEqual(sum(g["new_outcome"] == "U" for g in games), s["coverage"]["new"]["U"])
                with (out / "cells.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 23)
                self.assertEqual(float(rows[0]["improvement_95_low"]), s["cells"][0]["improvement"]["interval95"][0])
                for r in manifest["artifacts"]:
                    self.assertEqual(report.fingerprint(out / r["path"]), r["sha256"])
                with self.assertRaises(FileExistsError):
                    report.publish(run)
                state = run / "training/checkpoint/state.pt"
                original_state = state.read_bytes()
                state.write_bytes(bytes([0, 128, 255]))
                with self.assertRaisesRegex(ValueError, "binary checkpoint"):
                    report.publish(run, output=root / "unpublished")
                state.write_bytes(original_state)
                verified = run / "matches/verified.json"
                broken = report.read(verified)
                broken["old_schedule"]["sha256"] = "0" * 64
                save(verified, broken)
                with self.assertRaisesRegex(ValueError, "original schedule"):
                    report.publish(run, output=root / "unpublished")
                self.assertFalse((root / "unpublished").exists())


if __name__ == "__main__":
    unittest.main()
