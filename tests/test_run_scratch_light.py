from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import run_scratch_light as runner
import scratch_light_study as study
import verify_scratch_light as replay
from kenggo.rank_gap_study import LIGHT, SCRATCH, WARM, study_for


class ScratchLightProductionTests(unittest.TestCase):
    def test_three_production_units_have_distinct_names(self):
        for experiment in (LIGHT, SCRATCH, WARM):
            self.assertIs(study_for(Path(experiment.name)), experiment)
        self.assertEqual(len({e.unit(p) for e in (LIGHT, SCRATCH, WARM) for p in ("queue", "matches")}), 6)

    def test_schedule_binds_player_assignment_selection_and_order(self):
        slots = [{"id": f"s{i}", "stage": "screen", "seeds": [i, i + 10]} for i in range(4)]
        with patch.dict(study.STAGE_COUNTS, screen=4):
            original = study.schedule_record("deck", "screen", slots)
            self.assertNotEqual(study.schedule_record("deck", "screen", slots[::-1]), original)
            changed = [*slots[:-1], {**slots[-1], "seeds": [99, 88]}]
            self.assertNotEqual(study.schedule_record("deck", "screen", changed)["slots_sha256"], original["slots_sha256"])
            with self.assertRaises(ValueError):
                study.schedule_record("deck", "screen", [slots[0]] * 4)
            with self.assertRaises(ValueError):
                study.schedule_record("deck", "screen", slots, "a-lock")

    def test_never_reopens_an_attempted_game(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            for name in ("matches/blocks", "matches/games/test", "schedules"):
                (run / name).mkdir(parents=True)
            study.create(run / "schedules/screen.json", {})
            monitor, window = Mock(), Mock()
            monitor.wait_for_device.return_value = True
            with patch.object(runner, "run_pool") as pool, self.assertRaisesRegex(ValueError, "already attempted"):
                runner.dispatch(run, "screen", [{"id": "test"}], None, monitor, window, {}, {}, "", "", Mock())
            pool.assert_not_called()

    def test_final_replay_keeps_all_missing_slots_unresolved(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "matches").mkdir()
            slots = [{"id": "game-1"}, {"id": "game-2"}]
            service = {"invocation": "original", "broker": None, "preflight_sha256": None}
            result = replay.reconstruct(run, "screen", slots, "pin", {"checkpoint": {}}, service)
            self.assertEqual([r["id"] for r in result["rows"]], [s["id"] for s in slots])
            self.assertEqual(result["outcomes"], {"U": 2})
            self.assertEqual(result["unresolved_reasons"], {"not_started": 2})
            self.assertEqual((result["attempted"], result["blocks_complete"]), (0, 0))
            (run / "matches/games/game-1").mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "no original block plan"):
                replay.reconstruct(run, "screen", slots, "pin", {"checkpoint": {}}, service)

    def test_disagreeing_native_replays_keep_both_records_and_publish_u(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "matches/blocks/screen/0001"
            folder.mkdir(parents=True)
            (run / "schedules").mkdir()
            (run / "matches/games/slot").mkdir(parents=True)
            study.create(run / "schedules/screen.json", {"slots": ["slot"]})
            study.create(folder / "plan.json", {"stage": "screen", "schedule_sha256":
                         study.fingerprint(run / "schedules/screen.json")})
            study.create(folder / "done.json", {})
            first = {"id": "slot", "outcome": "U", "verified": False, "reason": "evidence_verification_error"}
            final = {"id": "slot", "outcome": "W", "verified": True, "reason": "verified_score"}
            study.create(folder / "verified.json", {"plan_sha256": study.fingerprint(folder / "plan.json"),
                         "done_sha256": study.fingerprint(folder / "done.json"), "rows": [first]})
            with patch.object(replay, "replay_block", return_value=[final]):
                verified = replay.reconstruct(run, "screen", [{"id":"slot"}], "freeze", {"checkpoint": {}},
                           {"invocation":"origin", "broker":None, "preflight_sha256":None})
            row = verified["rows"][0]
            self.assertEqual((row["outcome"],row["verified"],verified["unresolved_reasons"]),
                             ("U",False,{"conflicting_original_replay":1}))
            self.assertEqual(row["first_replay"],first)
            self.assertEqual(row["final_replay"],final)
            self.assertEqual(study.screening_rows_at_lock([row]),[first])

    def test_partial_screen_cannot_supply_a_ladder_and_confirm_needs_a_lock(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "schedules").mkdir()
            self.assertEqual(replay.confirm_schedule(run, {}, {}, [], {}, "pin"), (None, []))
            study.create(run / "schedules/confirm.json", {})
            with self.assertRaisesRegex(ValueError, "without a screening lock"):
                replay.confirm_schedule(run, {}, {}, [], {}, "pin")
            study.create(run / "selection.json", {"ladder": {"1k": "top"}})
            with self.assertRaisesRegex(ValueError, "incomplete screening"):
                replay.confirm_schedule(run, {}, {}, [{"id": "s"}], {"blocks_complete": 0, "attempted": 0}, "pin")

    def test_final_selection_rejects_a_holdout_substitution(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "schedules").mkdir()
            slots = [{"id": "s"}]
            data = {"attempted": 1, "blocks_complete": 1, "rows": [{"id": "s", "reason": "score"}]}
            study.create(run / "selection.json", {"ladder": {"1k": "five"}})
            with patch.object(replay, "lock_record", return_value={"ladder": {"1k": "top"}}):
                with self.assertRaisesRegex(ValueError, "screening-only"):
                    replay.confirm_schedule(run, {"screen_schedule_sha256": "a"}, {}, slots, data, "pin")


if __name__ == "__main__":
    unittest.main()
