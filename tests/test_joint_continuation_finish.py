import csv
from hashlib import sha256
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from finish_kyu_joint import artifact
from joint_continuation import finish, publication
from joint_continuation.run import confirmation_cost
from kyu_cross_rank_runtime import create, fingerprint, read
from kyu_joint_evidence import admit
from kyu_joint_schedule import digest
from kyu_joint_statistics import analyze, select_method
from test_review_kyu_joint import PageParser, fixture


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    create(path, value)
    return fingerprint(path)


def sample(root):
    parent, _, _, sealed_page = fixture(root)
    frozen = read(parent / "freeze.json")
    cfg = {"screen_pairs": [2], "confirm_pairs": [2, 4], "controls": ["raw", "legacy"],
           "candidate_order": ["graduated", "direct_strong"], "cost_safety_factor": 1.3,
           "seed_domain": "test", "game_cutoff_utc": "2026-12-07T23:53:30Z"}
    methods = cfg["controls"] + cfg["candidate_order"]
    frozen.update(protocol=cfg, recipes={m: frozen["recipes"]["raw"] for m in methods},
                  openings=[{"opening": i, "cohort": str(i % 2), "d4_sha256": digest(i), "actions": [*range(7), i+7]}
                            for i in range(1, 9)])
    (parent / "freeze.json").unlink()
    pin = write(parent / "freeze.json", frozen)
    original_inv, new_inv = "0"*32, "1"*32
    original_account = parent / "accounting/service-original.json"
    old_account_pin = write(original_account, {"invocation": original_inv})
    original_stop = {"reason": "interrupted_service_exit-code", "invocation": original_inv,
                     "accounting": artifact(original_account, parent)}
    (parent / "schedules").mkdir()
    probes = admit(parent, frozen, pin, "00-probe", {"stage": "probe", "pairs": 2, "methods": [], "offset": 0})
    screen = admit(parent, frozen, pin, "01-screen-gate", {"stage": "screen", "pairs": 2, "methods": methods, "offset": 0})
    gate = {"freeze_sha256": pin, "boot_id": "boot", "continue": True, "elapsed_s": 10., "monotonic_s": 100.,
            "screen_pairs_total": 2}
    write(parent / "cost-checkpoint.json", gate)
    run = root / "continued"
    run.mkdir()
    receipt_pin = sha256(b"{}").hexdigest()

    def row(slot):
        return {"id": slot["id"], "outcome": "W" if slot["stronger_color"] == "B" else "L",
                "reason": "finished", "verified": True, "worker_wall_s": 2., "placement_ok": True,
                "receipt_sha256": receipt_pin}

    previous, last = screen[:-1], screen[-1]
    screen_rows = {s["id"]: row(s) for s in screen}
    unsigned = next(s["id"] for s in previous if s["method"] == "raw")
    screen_rows[unsigned].update(verified=False, outcome="U", reason="missing_block_signature",
                                 worker_wall_s=None, placement_ok=None)
    missing = {"id": last["id"], "outcome": "U", "verified": False, "reason": "not_started"}
    old = {"production_stop": original_stop, "original_games": [*[row(s) for s in probes],
           *[screen_rows[s["id"]] for s in previous], missing],
           "admissions": [artifact(p, parent) for p in sorted((parent / "schedules").glob("*.json"))]}
    summary_pin = write(parent / "publication/summary-v1.json", old)
    archive_page = parent / "publication/review-v1/review-v1.html"
    archive_page.parent.mkdir()
    archive_page.write_bytes(sealed_page.read_bytes())
    remainder = {"attempted": [s["id"] for s in previous], "remaining": [last["id"]]}
    rem_pin = write(run / "remainder.json", remainder)
    origin = {"boot_id": "boot", "utc": "2026-12-07T23:50:00+00:00", "monotonic_s": 150.}
    write(run / "origin.json", origin)
    block = run / "blocks/0001"
    pp = write(block / "plan.json", {"stage": "screen", "slots": [last["id"]], "monotonic_s": 151.})
    dp = write(block / "done.json", {"plan_sha256": pp})
    write(block / "verified.json", {"plan_sha256": pp, "done_sha256": dp, "freeze_sha256": pin,
                                     "boot_id": "boot", "monotonic_s": 199.})
    select = select_method(screen, screen_rows, cfg["candidate_order"])
    lock = {**select, "screen_pairs": 2, "monotonic_s": 200., "boot_id": "boot", "freeze_sha256": pin,
            "invocation": new_inv, "screen_verification": 1, "original_screen_attempts": len(previous), "continued_screen_slots": 1,
            "parent_summary_sha256": summary_pin, "remainder_sha256": rem_pin}
    lock_pin = write(run / "selection.json", lock)
    budget = {**confirmation_cost(cfg, screen, screen_rows, gate, lock, 159.),
              "selection_sha256": lock_pin, "freeze_sha256": pin, "boot_id": "boot", "invocation": new_inv,
              "utc": "2026-12-07T23:50:51+00:00", "monotonic_s": 201.}
    write(run / "confirmation-budget.json", budget)
    (run / "schedules").mkdir()
    confirm = admit(run, frozen, pin, "03-confirm",
                    {"stage": "confirm", "pairs": budget["pairs"], "methods": budget["methods"], "offset": 0})
    hold_plan = write(run / "blocks/0002/plan.json", {"stage": "confirm", "monotonic_s": 202., "slots": [s["id"] for s in confirm]})
    write(run / "blocks/0002/done.json", {"plan_sha256": hold_plan})
    rows = {**screen_rows, **{s["id"]: row(s) for s in confirm}}
    for base, slots in ((parent, [*probes, *previous]), (run, [last, *confirm])):
        for s in slots:
            directory = base / "games" / s["id"]
            directory.mkdir(parents=True)
            (directory / "receipt.json").write_bytes(b"{}")
    write(run / "production-stop.json", {"reason": "schedule_finished", "invocation": new_inv,
                                          "freeze_sha256": pin, "boot_id": "boot", "monotonic_s": 299.,
                                          "block": 2, "new_signed": len(confirm)+1, "new_verified": len(confirm)+1})
    account = {"invocation": new_inv, "remainder_sha256": rem_pin, "boot_id": "boot",
               "service": {"ExecMainStartTimestampMonotonic": "150000000", "ExecMainExitTimestampMonotonic": "300000000",
                           "Result": "success", "ExecMainStatus": "0"},
               "continuation_source": {"commit": "1"*40}, "cpu_ns": 123000000000, "gpu_reserved_seconds": 50.}
    service_file = run / "accounting" / ("service-" + new_inv + ".json")
    acc_pin = write(service_file, account)
    write(run / "launch-request-v2.json", {"freeze_sha256": pin})
    failed_path = "accounting/service-startup.json"
    failed = {"invocation": "2" * 32, "cpu_ns": 1000000000, "gpu_reserved_seconds": .25}
    failed_pin = write(run / failed_path, failed)
    old_cost = {"freeze_sha256": pin, "production": {"sha256": old_account_pin}, "cpu_seconds": 10., "gpu_reserved_seconds": 5.}
    old_cost_pin = write(parent / "publication/costs.json", old_cost)
    cost = {"schema": "kyu_joint_continuation_costs_v1", "freeze_sha256": pin, "as_of_utc": "2026-12-07T23:55:00Z",
            "original": {"path": "publication/costs.json", "sha256": old_cost_pin, "cpu_seconds": 10., "gpu_reserved_seconds": 5.},
            "production": {"path": str(service_file.relative_to(run)), "sha256": acc_pin, "invocation": new_inv,
                           "cpu_ns": account["cpu_ns"], "gpu_reserved_seconds": account["gpu_reserved_seconds"]},
            "failed_startup": {"sha256": failed_pin, "path": failed_path, **failed},
            "operations": [], "cpu_seconds": 134., "gpu_reserved_seconds": 55.25,
            "elapsed_since_allowance_start_seconds": 200., "scope": "Test fixture."}
    write(run / "costs.json", cost)
    return parent, run, pin, account, old, [*screen, *confirm], rows


class ContinuationFinishTests(unittest.TestCase):
    def test_completed_stages_keep_original_u_and_publish_fresh_cells_and_receipts(self):
        with TemporaryDirectory() as tmp:
            parent, run, pin, account, old, formal, rows = sample(Path(tmp))
            summary_path = run / "summary-v2.json"
            old_pin = fingerprint(parent / "publication/summary-v1.json")
            with (patch.object(finish, "PARENT_SUMMARY", old_pin), patch.object(publication, "PARENT_SUMMARY", old_pin),
                  patch.object(finish, "PARENT_SETTLEMENT", old["production_stop"]["accounting"]["sha256"]),
                  patch.object(finish, "PARENT_GATE", fingerprint(parent / "cost-checkpoint.json")),
                  patch.object(finish, "settled_stop", return_value=old["production_stop"]),
                  patch("joint_continuation.runtime.settled_receipt", return_value=account),
                  patch("joint_continuation.runtime.FAILED_ACCOUNT", "accounting/service-startup.json"),
                  patch("joint_continuation.runtime.FAILED_ACCOUNT_PIN", fingerprint(run / "accounting/service-startup.json")),
                  patch("joint_continuation.evidence.continued_rows", return_value=(formal, rows)) as replay,
                  patch.object(finish, "analyze", side_effect=lambda *args, **kw: analyze(*args, repeats=64, **kw))):
                summary = finish.summarize(parent, run, summary_path, pin)
                replay.assert_called_once_with(parent, run, pin, replay=True, settled_invocation=account["invocation"])
                with self.assertRaisesRegex(ValueError, "new summary path"):
                    finish.summarize(parent, run, summary_path, pin)
                groups = summary["continuation"]["groups"]
                self.assertEqual(groups["original_probe"]["slots"], 8)
                self.assertEqual(groups["original_screen_attempts"]["unresolved_reasons"], {"missing_block_signature": 1})
                self.assertEqual(groups["remaining_screen"]["verified"], 1)
                self.assertEqual(groups["fresh_confirmation"]["slots"], 276)
                self.assertEqual(summary["verification"]["admitted_with_probe"], len(formal) + 8)
                self.assertEqual(summary["verification"]["verified_with_probe"], len(formal) + 7)
                self.assertEqual(summary["confirmation_budget"]["screen_elapsed_s"], 110.)
                self.assertEqual(summary["analysis"]["confirmation"]["verdict"], "descriptive_only")
                self.assertEqual(summary["analysis"]["selection"]["selected"], "graduated")
                out, report = run / "review-v2", Path(tmp) / "delivery.md"
                result = publication.publish(parent, run, summary_path, out, pin, run / "costs.json", report)
                html = (out / "review-v2.html").read_text()
                parsed = PageParser()
                parsed.feed(html)
                self.assertTrue(all((out / ref).is_file() for ref in parsed.links))
                self.assertEqual(len(parsed.rows), (3 + 4) * 23)
                self.assertEqual(parsed.learning["runs"][-1]["training"], {})
                self.assertIn("2k vs 3k", html)
                self.assertIn("1k vs 2k", report.read_text())
                self.assertIn("including the time between services", html)
                for name, ref in result["files"].items():
                    self.assertEqual(fingerprint(out / name), ref["sha256"])
                with (out / "games-v2.csv").open() as f:
                    games = list(csv.DictReader(f))
                self.assertEqual(len(games), len({r["id"] for r in games}))
                self.assertEqual(len(games), len(formal) + 8)
                self.assertTrue(all((out / row["receipt"]).is_file() for row in games))
                self.assertEqual(sum(r["source"] == "continuation" for r in games), 277)
                with (out / "comparisons-v2.csv").open() as f:
                    self.assertEqual(sum(bool(r["simultaneous_upper"]) for r in csv.DictReader(f)), 6)
                self.assertEqual(fingerprint(parent / "publication/summary-v1.json"), old_pin)
                with self.assertRaisesRegex(ValueError, "new publication directory"):
                    publication.publish(parent, run, summary_path, out, pin, run / "costs.json")

                budget = read(run / "confirmation-budget.json")
                for field, wrong in (("screen_elapsed_s", 60.), ("pairs", 4), ("game_seconds_left", 500.)):
                    with self.subTest(field=field), self.assertRaisesRegex(ValueError, "sizing|grid"):
                        finish.verify_budget(read(parent / "freeze.json")["protocol"], read(parent / "cost-checkpoint.json"),
                            read(run / "selection.json"), {**budget, field: wrong}, [s for s in formal if s["stage"] == "screen"],
                            {s["id"]: rows[s["id"]] for s in formal if s["stage"] == "screen"}, read(run / "origin.json"))

    def test_interrupted_continuation_keeps_unstarted_and_unsigned_games(self):
        def slot(key, stage, color):
            return {"id": key, "stage": stage, "stronger_color": color}
        formal = [slot("old", "screen", "B"), slot("new", "screen", "W"), slot("pending", "screen", "B"),
                  slot("never", "confirm", "W")]
        old_row = {"id": "old", "outcome": "U", "reason": "missing_block_signature", "verified": False, "receipt_sha256": "1"}
        waiting = lambda key: {"id": key, "outcome": "U", "reason": "not_started", "verified": False}
        new = {"id": "new", "outcome": "U", "reason": "attempt_without_final_receipt", "verified": False}
        old = {"original_games": [old_row, waiting("new"), waiting("pending")]}
        remainder = {"attempted": ["old"], "remaining": ["new", "pending"]}
        rows = {"old": old_row, "new": new, "pending": waiting("pending")}
        games, groups, counts = finish.account_games([], formal, rows, old, remainder, {"new"}, set())
        self.assertEqual(counts["attempted_with_probe"], 2)
        self.assertEqual(counts["completed_receipts_with_probe"], 1)
        self.assertEqual(counts["unverified_reasons"], {"missing_block_signature": 1, "attempt_without_final_receipt": 1,
                                                      "not_started": 2})
        self.assertEqual(groups["fresh_confirmation"]["by_color"]["W"]["U"], 1)
        self.assertEqual(games[0], old_row)
        with self.assertRaisesRegex(ValueError, "original attempt"):
            finish.account_games([], formal, {**rows, "old": new}, old, remainder, {"new"}, set())

    def test_fallback_uses_a_genuine_failed_service(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            account = {"invocation": "abc", "boot_id": "boot", "service": {"Result": "timeout", "ExecMainStatus": "15"}}
            stop = finish.stop_receipt(run, "freeze", account)
            self.assertEqual(stop["reason"], "interrupted_service_timeout")
            self.assertFalse((run / "production-stop.json").exists())
            with self.assertRaisesRegex(ValueError, "successful continuation"):
                finish.stop_receipt(run, "freeze", {**account, "service": {"Result": "success", "ExecMainStatus": "0"}})


if __name__ == "__main__":
    unittest.main()
