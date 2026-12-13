"""Exercise both paired exports using three distinct sets of fixture outcomes."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from test_report_rank_gap_retrain import fixture_run, frozen, outcomes, report, save
import report_rank_gap_scratch as scratch


def bind_games(run, freeze, verified, selected):
    freeze["selected"] = selected
    verified.update(freeze, freeze_sha256=save(run / "matches/freeze.json", freeze)["sha256"])
    return save(run / "matches/verified.json", verified)


class ScratchReportTests(unittest.TestCase):
    def test_two_control_exports_share_one_scratch_arm(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            warm, original_release = fixture_run(root)
            scratch_run = root / scratch.SCRATCH.name
            (scratch_run / "training").mkdir(parents=True)
            normalizer = save(root / "normalizer.json", {})
            warm_fit = report.read(warm / "training/selected.json")
            warm_fit["normalizer"] = normalizer
            warm_selected = save(warm / "training/selected.json", warm_fit)
            warm_freeze = report.read(warm / "matches/freeze.json")
            warm_verified = bind_games(warm, warm_freeze, report.read(warm / "matches/verified.json"), warm_selected)
            with patch.object(report, "OLD_RELEASE", original_release):
                report.publish(warm)
            previous = warm / "publication/review-v1"
            warm_release = save(root / "warm.json", {
                "bead": "kenggo-ydo.24", "selected": warm_selected, "native_verified_games": warm_verified,
                "checkpoint": warm_fit["checkpoint"], "official_game_freeze": report.ref(warm / "matches/freeze.json"),
                "publications": [report.ref(previous / name) for name in ("review.html", "summary.json")]})
            manifest = save(root / "design.json", {
                "warm_release": warm_release, "warm_verified": warm_verified, "full_slots_sha256": warm_freeze["slots_sha256"],
                "expanded_data": warm_fit["additions"], "original_games": warm_freeze["old_summary"],
                "shared_schedule": warm_freeze["old_schedule"], "original_game_release": report.ref(original_release)})
            state = scratch_run / "training/state.pt"
            state.write_bytes(b"distinct fixture state")
            checkpoint = save(state.with_name("manifest.json"), {"sha256": report.fingerprint(state), "file": "state.pt"})
            intervals = []
            for i, pin in enumerate(warm_fit["intervals"]):
                row = report.pinned(pin)
                row.update(lifetime_updates=row["updates"], checkpoint=checkpoint)
                intervals.append(save(scratch_run / f"training/interval-{i}.json", row))
            selected = save(scratch_run / "training/selected.json", dict(
                warm_fit, initialization="seeded_random", lifetime_updates=93756, intervals=intervals, checkpoint=checkpoint))
            for phase in ("training", "matches"):
                for rel in (f"operations/started-{phase}.json", f"{phase}/service-costs.json"):
                    save(scratch_run / rel, report.read(warm / rel))
            slots = report.make_slots(frozen(), "confirm", [report.METHOD], 50, offset=4)
            played = dict(report.pinned(warm_verified), **outcomes(slots, 25))
            copied = dict(warm_freeze, state_sha256=report.fingerprint(state), weights_sha256=report.digest(25),
                          checkpoint=checkpoint)
            bind_games(scratch_run, copied, played, selected)
            output = root / "publication"
            with patch.object(scratch, "INPUTS", manifest), patch.object(report, "OLD_RELEASE", original_release):
                release = report.pinned(scratch.publish(scratch_run, output))
                with self.assertRaises(FileExistsError):
                    scratch.publish(scratch_run, output)
            self.assertEqual(release["primary"], "warm")
            self.assertEqual(release["scratch_slots_shared_between_comparisons"], 2300)
            games = []
            for key in ("warm", "original"):
                with (output / key / "games.csv").open() as file:
                    games.append(list(csv.DictReader(file)))
                summary = report.read(output / key / "summary.json")
                self.assertEqual(len(summary["cells"]), 23)
                self.assertEqual(summary["bootstrap_draws"], 20_000)
                self.assertEqual(summary["training"]["initialization"], "seeded_random")
                self.assertIn(scratch.LABELS[key], (output / key / "matched-scores-v1.html").read_text())
                self.assertNotIn("same interval-zero weights", (output / key / "review.html").read_text().split("id=\"learning-review\"")[0])
            self.assertEqual(len(games[0]), 2300)
            self.assertEqual([(r["id"], r["new_outcome"]) for r in games[0]],
                             [(r["id"], r["new_outcome"]) for r in games[1]])
            self.assertNotEqual([r["old_outcome"] for r in games[0]], [r["old_outcome"] for r in games[1]])
