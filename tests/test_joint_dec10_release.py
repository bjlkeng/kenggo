import csv
from contextlib import ExitStack
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from joint_continuation import finish, publication, resumed_evidence, resumed_finish, resumed_publication, resumed_runtime, runtime
from joint_continuation.run import confirmation_cost
from kyu_cross_rank_runtime import fingerprint, read
from kyu_joint_statistics import analyze, select_method
from test_joint_continuation_finish import sample, write
from test_review_kyu_joint import PageParser


def replace(path, data):
    path.unlink()
    return write(path, data)


def study(root, stack, *, interrupted=False, no_budget=False):
    parent, run, pin, account, old, formal, rows = sample(root)
    previous = root / "stopped"
    previous.mkdir()
    frozen = read(parent / "freeze.json")
    original = read(run / "remainder.json")
    original_summary = parent / "publication/summary-v1.json"
    screen = [s for s in formal if s["stage"] == "screen"]
    unsigned = next(k for k in original["attempted"] if rows[k]["reason"] == "missing_block_signature")
    other = next(s["id"] for s in screen if s["method"] == "legacy" and s["id"] in original["attempted"])
    prior = [unsigned, other]
    prior_inv = "3" * 32
    for key in prior:
        directory = previous / "games" / key
        directory.parent.mkdir(exist_ok=True)
        (parent / "games" / key).rename(directory)
    (previous / "games" / other / "receipt.json").unlink()
    rows[other] = {"id": other, "outcome": "U", "reason": "attempt_without_final_receipt", "verified": False,
                   "placement_ok": None, "worker_wall_s": None}
    for i, row in enumerate(old["original_games"]):
        if row["id"] in prior:
            old["original_games"][i] = {"id": row["id"], "outcome": "U", "reason": "not_started", "verified": False}
    old_pin = replace(original_summary, old)
    rem_pin = replace(run / "remainder.json", {**original, "schema": "kyu_joint_resume_v1",
                     "original_attempted": [k for k in original["attempted"] if k not in prior],
                     "previous_attempted": prior, "previous_invocation": prior_inv,
                     "parent_invocation": old["production_stop"]["invocation"]})
    stop_pin = write(previous / resumed_runtime.PREVIOUS_STOP, {"reason": "Owner requested a stop"})
    prior_account = {"invocation": prior_inv, "cpu_ns": 2_000_000_000, "gpu_reserved_seconds": 1.,
                     "continuation_source": {"commit": "7" * 40}}
    prior_path = f"accounting/service-{prior_inv}.json"
    prior_pin = write(previous / prior_path, prior_account)
    old_costs = read(run / "costs.json")
    failed = old_costs["failed_startup"]
    (run / failed["path"]).rename(previous / failed["path"])
    old_costs.update(production={"path": prior_path, "sha256": prior_pin,
                                 **{k: prior_account[k] for k in ("invocation", "cpu_ns", "gpu_reserved_seconds")}},
                     cpu_seconds=13., gpu_reserved_seconds=6.25)
    old_cost_pin = write(previous / resumed_runtime.PREVIOUS_COSTS, old_costs)
    window_pin = write(run / "window.json", {"start_utc": "2026-12-10T21:37:00Z", "game_cutoff_utc": "2026-12-12T15:37:00Z",
                                             "end_utc": "2026-12-12T21:37:00Z"})
    pins = {"window_sha256": window_pin, "previous_stop_sha256": stop_pin, "previous_costs_sha256": old_cost_pin}
    account.update(window_sha256=window_pin, remainder_sha256=rem_pin, previous_costs_sha256=old_cost_pin,
                   previous_account_sha256=prior_pin, previous_source=prior_account["continuation_source"],
                   resumed_source=account["continuation_source"])
    account_path = run / "accounting" / ("service-" + account["invocation"] + ".json")
    request = run / "launch-request.json"
    (run / "launch-request-v2.json").rename(request)
    origin = read(run / "origin.json")
    origin["utc"] = "2026-12-12T15:33:30+00:00" if not no_budget else "2026-12-12T15:35:30+00:00"
    replace(run / "origin.json", origin)
    screen_rows = {s["id"]: rows[s["id"]] for s in screen}
    selection = select_method(screen, screen_rows, frozen["protocol"]["candidate_order"])
    lock = {**read(run / "selection.json"), **selection, **pins, "remainder_sha256": rem_pin, "parent_summary_sha256": old_pin}
    lock_pin = replace(run / "selection.json", lock)
    gate = read(parent / "cost-checkpoint.json")
    budget = {**read(run / "confirmation-budget.json"), **confirmation_cost(frozen["protocol"], screen, screen_rows, gate, lock,
                                                                            39. if no_budget else 159.),
              "utc": "2026-12-12T15:36:21+00:00" if no_budget else "2026-12-12T15:34:21+00:00",
              **pins, "selection_sha256": lock_pin}
    replace(run / "confirmation-budget.json", budget)
    if interrupted or no_budget:
        (run / "schedules/03-confirm.json").unlink()
        shutil.rmtree(run / "blocks/0002")
        for s in formal:
            if s["stage"] == "confirm":
                shutil.rmtree(run / "games" / s["id"])
                del rows[s["id"]]
        formal = screen
    if interrupted:
        for name in ("selection.json", "confirmation-budget.json", "production-stop.json"):
            (run / name).unlink()
        shutil.rmtree(run / "blocks/0001")
        shutil.rmtree(run / "games" / original["remaining"][0])
        del rows[original["remaining"][0]]
        account["service"].update(Result="timeout", ExecMainStatus="15")
    elif no_budget:
        replace(run / "production-stop.json", {**read(run / "production-stop.json"), "reason": "no_confirmation_budget",
                                               "block": 1, "new_signed": 1, "new_verified": 1})
    prod_pin = replace(account_path, account)
    costs = read(run / "costs.json")
    costs.update(schema="kyu_joint_resumed_costs_v1", window_sha256=window_pin,
                 previous={"path": resumed_runtime.PREVIOUS_COSTS, "sha256": old_cost_pin, "cpu_seconds": 13., "gpu_reserved_seconds": 6.25},
                 window_cpu_seconds=123., window_gpu_reserved_seconds=50., cpu_seconds=136., gpu_reserved_seconds=56.25)
    del costs["failed_startup"]
    costs["production"]["sha256"] = prod_pin
    replace(run / "costs.json", costs)
    for module, key, value in [
            (finish, "PARENT_SUMMARY", old_pin), (finish, "PARENT_SETTLEMENT", old["production_stop"]["accounting"]["sha256"]),
            (finish, "PARENT_GATE", fingerprint(parent / "cost-checkpoint.json")),
            (resumed_runtime, "PREVIOUS_COSTS_PIN", old_cost_pin), (resumed_runtime, "PREVIOUS_ACCOUNT_PIN", prior_pin),
            (resumed_runtime, "PREVIOUS_STOP_PIN", stop_pin), (runtime, "FAILED_ACCOUNT", failed["path"]),
            (runtime, "FAILED_ACCOUNT_PIN", failed["sha256"])]:
        stack.enter_context(patch.object(module, key, value))
    stack.enter_context(patch.object(resumed_runtime, "settled_receipt", return_value=account))
    stack.enter_context(patch.object(resumed_finish, "analyze", side_effect=lambda *a, **kw: analyze(*a, repeats=32, **kw)))
    replay = stack.enter_context(patch.object(resumed_evidence, "continued_rows", return_value=(formal, rows)))
    return parent, previous, run, pin, replay, account["invocation"]


class December10ReleaseTests(unittest.TestCase):
    def test_publisher_cli_uses_its_own_review_module(self):
        script = Path(resumed_publication.__file__).resolve()
        with TemporaryDirectory() as tmp:
            stale = Path(tmp) / "review_kyu_joint.py"
            stale.write_text("raise RuntimeError('loaded the frozen game checkout review helper')\n")
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(filter(None, (tmp, env.get("PYTHONPATH"))))
            command = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp, env=env,
                                     capture_output=True, text=True, timeout=30)
        self.assertEqual(command.returncode, 0, command.stderr)
        self.assertIn("--costs", command.stdout)

    def test_three_sources_one_denominator_and_v3_publication(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            parent, previous, run, pin, replay, inv = study(Path(tmp), stack)
            summary_path, out = run / "summary-v3.json", run / "review-v3"
            summary = resumed_finish.summarize(parent, previous, run, summary_path, pin)
            replay.assert_called_once_with(parent, previous, run, pin, replay=True, settled_invocation=inv)
            groups = summary["continuation"]["groups"]
            self.assertEqual(groups["previous_screen_attempts"]["unresolved_reasons"],
                             {"missing_block_signature": 1, "attempt_without_final_receipt": 1})
            self.assertEqual(groups["remaining_screen"]["slots"], 1)
            self.assertEqual(groups["fresh_confirmation"]["slots"], 276)
            self.assertEqual(summary["confirmation_budget"]["screen_elapsed_s"], 110.)
            report = Path(tmp) / "results.md"
            files = resumed_publication.publish(parent, previous, run, summary_path, out, pin, run / "costs.json", report)
            for name, ref in files["files"].items():
                self.assertEqual(fingerprint(out / name), ref["sha256"])
            page = PageParser()
            page.feed((out / "review-v3.html").read_text())
            self.assertTrue(all((out / link).is_file() for link in page.links))
            self.assertEqual(page.learning["runs"][0]["training"]["policy"]["points"][0]["nll"], 2.5)
            self.assertEqual(page.learning["runs"][-1]["training"], {})
            self.assertIn("Fresh confirmation at the strongest settings", report.read_text())
            self.assertIn("1k vs 2k", report.read_text())
            for when in ("2026-12-10T21:37:00Z", "2026-12-12T15:37:00Z", "2026-12-12T21:37:00Z"):
                self.assertIn(when, report.read_text())
            with (out / "games-v3.csv").open() as stream:
                games = list(csv.DictReader(stream))
            self.assertEqual(len(games), len({r["id"] for r in games}))
            self.assertEqual(len(games), summary["verification"]["admitted_with_probe"])
            self.assertEqual(sum(s["source"] == "previous" for s in games), 2)
            self.assertEqual(sum(s["source"] == "resumed" for s in games), 277)
            self.assertTrue(all((out / r["game_directory"]).is_dir() for r in games))
            with (out / "comparisons-v3.csv").open() as stream:
                self.assertEqual(sum(bool(r["simultaneous_upper"]) for r in csv.DictReader(stream)), 6)
            path = run / "costs.json"
            costs = read(path)
            replace(path, {**costs, "cpu_seconds": costs["cpu_seconds"] + costs["original"]["cpu_seconds"]})
            with self.assertRaisesRegex(ValueError, "three generations"):
                resumed_publication.publish(parent, previous, run, summary_path, run / "invalid", pin, path)

    def test_interrupted_or_zero_budget_keep_full_screen_and_report_its_high_ranks(self):
        for no_budget in (False, True):
            with self.subTest(budget=no_budget), TemporaryDirectory() as tmp, ExitStack() as stack:
                parent, previous, run, pin, _, _ = study(Path(tmp), stack, interrupted=not no_budget, no_budget=no_budget)
                summary_path, out = run / "summary-v3.json", run / "review-v3"
                result = resumed_finish.summarize(parent, previous, run, summary_path, pin)
                self.assertEqual(result["analysis"]["confirmation"]["verdict"], "not_scheduled")
                self.assertEqual(result["continuation"]["groups"]["fresh_confirmation"]["slots"], 0)
                self.assertEqual(result["continuation"]["groups"]["remaining_screen"]["attempted"], int(no_budget))
                if no_budget:
                    self.assertEqual(result["confirmation_budget"]["pairs"], 0)
                    self.assertIsNotNone(result["screen_lock"]["selected"])
                else:
                    self.assertEqual(result["analysis"]["selection"]["reason"], "screen_not_locked")
                    self.assertIsNone(result["analysis"]["selection"]["selected"])
                resumed_publication.publish(parent, previous, run, summary_path, out, pin, run / "costs.json")
                report = (out / "report-v3.md").read_text()
                self.assertIn("Screening at the strongest settings", report)
                self.assertIn("1k vs 2k", report)
                self.assertIn("Fresh confirmation admitted zero games", report)
                with (out / "games-v3.csv").open() as stream:
                    games = list(csv.DictReader(stream))
                self.assertEqual(sum(r["source"] == "unattempted" for r in games), int(not no_budget))
                self.assertTrue(all(r["outcome"] == "U" and not r["game_directory"] for r in games if r["source"] == "unattempted"))

    def test_selection_and_confirm_budget_require_the_registered_window(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            parent, previous, run, pin, _, _ = study(Path(tmp), stack)
            path = run / "confirmation-budget.json"
            replace(path, {**read(path), "window_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "Decision falls outside"):
                resumed_finish.summarize(parent, previous, run, run / "invalid.json", pin)


if __name__ == "__main__":
    unittest.main()
