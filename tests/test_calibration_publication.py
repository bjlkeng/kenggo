import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kenggo.calibration_statistics import cell_summary, choose_arm, confirmation_verdict, paired_difference
from kenggo.checkpoints import save_json
from kenggo.continuation_data import read, reference
from kenggo.learning_review import normalize, read_review
from tools import finish_kyu_calibration, review_kyu_calibration as publication


def fixture(run, *, config=None):
    """A fabricated two-wave example for checking the export, without loading a model."""
    source = {"commit": "a" * 40, "patch_sha256": "b" * 64}
    if config is None:
        previous = run / "earlier.json"
        save_json(previous, {"inputs": {"source_model": reference(__file__), "checkpoint": reference(__file__)}})
        controls = {"simulations": 6, "width": 3, "depth": 3, "exploration_points": 12, "margin_points": 2}
        config = {"schema": "e4_kyu_calibration_v1", "ranks": ["12k", "1k"], "arm_order": ["raw", "greedy", "margin2"],
                  "arms": {"raw": None, "greedy": dict(controls, simulations=0, margin_points=0), "margin2": controls},
                  "historical_pilot": reference(previous)}
    cfg = run / "config.json"
    save_json(cfg, config)
    freeze = run / "freeze.json"
    save_json(freeze, {"config": reference(cfg), "source": source})
    sgf = run / "sample.sgf"
    sgf.write_text("(;GM[1]SZ[19])")
    rec = run / "record.json"
    save_json(rec, {"fixture": True})
    screen, confirmed, human, verdicts, choices, chosen, comparisons = {}, {}, {}, {}, {}, {}, {}
    games = {k: [] for k in publication.STAGES}
    for i, rank in enumerate(config["ranks"]):
        pairs = {}
        arms = config["arm_order"]
        absent = rank == config["ranks"][-1]
        screen[rank] = {}
        agreement = {"estimate": .5, "interval": [.4, .6]}
        info = {a: {"agreement": agreement, "paired_difference_vs_greedy": {"estimate": 0., "interval": [-.1, .1]}} for a in arms}
        info["raw"]["expected_agreement"] = {"estimate": .4, "interval": [.3, .5]}
        cohort = {"positions": 4, "games": 1, "arms": info}
        human[rank] = ({"overall": info, "cohorts": {"population_development_komi13": cohort,
                 "validation_development_komi13": cohort}, "positions": 8, "games": 2}
                 if not absent else {"overall": {}, "cohorts": {}, "positions": 0, "games": 0})
        for stage in publication.STAGES:
            if stage == "confirmation":
                choices[rank] = choose_arm(screen[rank], {a: .5 for a in arms}, arms)
                chosen[rank] = choices[rank]["confirmation_arm"]
            for arm in (arms if stage == "screen" else [chosen[rank]]):
                pair = {} if absent else {"B": "D", "W": "D"} if arm == "greedy" else {"B": "U", "W": "W"}
                cell = cell_summary([pair], 34)
                cell.update(arm=arm, eligible=not absent, measurements={"candidate_moves": 0}, coverage={
                    "verified": 0 if absent else 2, "missing_or_unverified": 2 if absent else 0, "faults": 0, "failed_jobs": int(absent)})
                if stage == "screen":
                    pairs[arm] = [pair]
                    screen[rank][arm] = cell
                else:
                    confirmed[rank] = {arm: cell}
                    verdicts[rank] = confirmation_verdict(choices[rank], cell)
                for color in ("B", "W"):
                    games[stage].append({"rank": rank, "arm": arm, "wave": 1, "color": color,
                            "seed": (1 << 62) + i + 1000 * (stage == "screen"), "result": pair.get(color, "U"),
                            "reason": "fixture_reason", "verified": not absent,
                            "sgf": None if absent else reference(sgf), "record": None if absent else reference(rec)})
        comparisons[rank] = {a: {b: paired_difference(pairs[a], pairs[b], 34) for b in ("raw", "greedy") if a != b} for a in arms}
    selection = {"selected": chosen, "decisions": choices}
    selection_path = run / "selection.json"
    save_json(selection_path, selection)
    stop = run / "production-stop.json"
    save_json(stop, {"freeze_sha256": reference(freeze)["sha256"], "selection": reference(selection_path),
                     "usage": {"cpu_usage_usec": 12345}, "gpu_seconds": 0})
    summary = {"schema": "kyu_calibration_results_v1", "source": source, "freeze": reference(freeze),
               "config": reference(cfg), "stop": reference(stop), "human": human, "selection": selection,
               "screen": screen, "confirmation": confirmed, "verdicts": verdicts, "games": games, "contrasts": comparisons}
    return config, summary


def stub_history(config, current):
    old = normalize(dict(current, bundle_id="previous"), {"id": "old", "title": "Previous"})
    fresh = normalize(current, current)
    fresh["current"] = True
    return ({"schema": "learning_review_v1", "runs": [old, fresh], "catalog": None, "history_sources": [],
             "history_status": "fixture"}, "old", [], {"selected_sampler_step": 2, "selected_lifetime_updates": 3})


class CalibrationPublicationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config, self.data = fixture(self.root)
        self.source = self.root / "summary.json"
        self.output = self.root / "publication" / "review-v1.html"
        self.pin = save_json(self.source, self.data)

    def test_local_metrics_include_every_cell_and_the_pinned_costs(self):
        costs = {"schema": "kyu_calibration_resources_v1", "freeze": self.data["freeze"],
                 "cpu_seconds": 10.5, "gpu_seconds": 0, "elapsed_seconds": 30,
                 "production_cpu_nsec": 9_000_000_000, "auxiliary_cpu_usec": 1_500_000,
                 "as_of_utc": "2026-12-04T00:00:00Z", "scope": "Fixture"}
        cost_path = self.root / "costs.json"
        cost_pin = save_json(cost_path, costs)
        directory = self.root / "tracking"
        with patch.dict("sys.modules", {"wandb": None}):
            finish_kyu_calibration.tracking(self.root, self.data, self.pin, directory, cost_path, cost_pin)
        record = read(reference(directory / "reference.json"))
        self.assertEqual(record["mode"], "local")
        metrics = read(record["metrics"])
        self.assertEqual(metrics["resource_snapshot_sha256"], cost_pin)
        self.assertEqual(metrics["cpu_seconds"], 10.5)
        self.assertEqual(metrics["summary_sha256"], self.pin)
        expected = {(phase, rank, arm) for phase in ("screen", "confirmation")
                    for rank, arms in self.data[phase].items() for arm in arms}
        self.assertEqual({(r["stage"], r["rank"], r["arm"]) for r in metrics["cells"]}, expected)
        self.assertEqual(len(metrics["cells"]), len(expected))

    def test_report_preserves_fallback_unverified_games_and_large_seed(self):
        with patch.object(publication, "summarize_history", stub_history):
            refs = publication.export(self.root, self.source, self.output, self.pin,
                                      report=self.root / "reports" / "summary.md")
        data, _ = read_review(refs["review"])
        missing = [g for g in data["games"]["screen"] if g["rank"] == "1k"]
        self.assertTrue(all(g["result"] == "U" and g["sgf"] is None for g in missing))
        self.assertEqual(data["games"]["screen"][0]["seed"], str((1 << 62) + 1000))
        with Path(refs["csv"]["path"]).open() as stream:
            entries = list(csv.DictReader(stream))
        self.assertEqual(len(entries), 8)
        fallback, = [c for c in entries if c["rank"] == "1k" and c["stage"] == "confirmation"]
        self.assertEqual((fallback["diagnostic_fallback"], fallback["confirmed_recommendation"]), ("True", "False"))
        self.assertEqual((fallback["N"], fallback["U"], fallback["human_agreement"]), ("2", "2", ""))
        draw, = [c for c in entries if c["rank"] == "12k" and c["stage"] == "screen" and c["arm"] == "greedy"]
        self.assertEqual((draw["D"], draw["score_low"], draw["B_D"], draw["W_D"]), ("2", "0.5", "1", "1"))
        self.assertEqual((draw["unseen_positions"], draw["population_games"], draw["human_minus_greedy"]), ("4", "1", "0.0"))
        self.assertIn("../publication/review-v1.html", Path(refs["report"]["path"]).read_text())
        with self.assertRaisesRegex(ValueError, "unused"):
            publication.export(self.root, self.source, self.output, self.pin)

    def test_modified_sgf_blocks_export(self):
        (self.root / "sample.sgf").write_text("(;GM[1]SZ[13])")
        with self.assertRaisesRegex(ValueError, "Original game artifact changed"):
            publication.export(self.root, self.source, self.output, self.pin)
        self.assertFalse(self.output.exists())

    def test_standalone_chart_identifies_fallback_verdict_pairs_and_coverage(self):
        rows = publication.recommendation_rows(self.data, self.config)
        fallback = next(row for row in rows if row["fallback"])
        chart = publication.forest([fallback])
        self.assertIn("Screening fallback", chart)
        self.assertIn("Unavailable", chart)
        self.assertIn("1 fresh pair", chart)
        self.assertIn("0/2 games verified", chart)

    def test_corrected_export_links_to_intended_release(self):
        release = self.root / "manifests" / "calibration-corrected.json"
        output = self.output.with_name("review-v2.html")
        with patch.object(publication, "summarize_history", stub_history):
            refs = publication.export(self.root, self.source, output, self.pin, release_manifest=release)
        for kind in ("review", "report"):
            self.assertIn("../manifests/calibration-corrected.json", Path(refs[kind]["path"]).read_text())

    def test_missing_slot_does_not_disappear_from_denominator(self):
        self.data["games"]["screen"].pop()
        with self.assertRaisesRegex(ValueError, "Game totals differ"):
            publication.check_games(self.data, self.config, self.root, self.output)

    def test_reused_confirmation_seed_is_rejected(self):
        original = self.data["games"]["screen"][0]["seed"]
        for g in self.data["games"]["confirmation"]:
            if g["rank"] == "12k":
                g["seed"] = original
        with self.assertRaisesRegex(ValueError, "reused a screening seed"):
            publication.check_games(self.data, self.config, self.root, self.output)

    def test_empty_confirmation_stage_reports_no_scheduled_pairs(self):
        self.data["games"]["confirmation"] = []
        for rank, arm in self.data["selection"]["selected"].items():
            cell = cell_summary([], 34)
            cell.update(arm=arm, eligible=False, coverage={"verified": 0, "missing_or_unverified": 0, "faults": 0, "failed_jobs": 0},
                        measurements={})
            self.data["confirmation"][rank][arm] = cell
            self.data["verdicts"][rank] = confirmation_verdict(self.data["selection"]["decisions"][rank], cell)
        pin = save_json(self.source, self.data, replace=True)
        cost = self.root / "usage.json"
        save_json(cost, {"cpu_seconds": 7200, "gpu_seconds": 0, "elapsed_seconds": 5400, "scope": "Fixture scope."})
        with patch.object(publication, "summarize_history", stub_history):
            refs = publication.export(self.root, self.source, self.output, pin, costs_ref=reference(cost))
        self.assertEqual(Path(refs["chart"]["path"]).read_text().count("No fresh pairs"), 2)
        report = Path(refs["report"]["path"]).read_text()
        self.assertIn("0 fresh waves scheduled 0 games", report)
        self.assertIn("2.000 CPU-hours, 0.000 GPU-hours and 1.50 elapsed hours. Fixture scope.", report)
