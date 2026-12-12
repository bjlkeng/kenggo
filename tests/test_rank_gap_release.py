"""Exercise the archive collector through independent local replay with an offline transport."""

from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import importlib.util
import io
import json
from pathlib import Path
import sys
import time
import tempfile
import unittest
from unittest.mock import patch

from kenggo import cached_coverage_audit as cached, expansion_source, rank_discovery
from test_cached_coverage_audit import row, sgf_bytes
from test_expansion_source import Clock, html_page, zip_bytes


def tool(name):
    path = Path(__file__).resolve().parents[1] / "tools" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class RankGapReleaseTests(unittest.TestCase):
    def test_end_to_end_limit_stops_running_and_expired_offline_stages(self):
        collector = tool("collect_rank_gaps")
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            now = datetime.now(timezone.utc)
            for operation, remaining in (("analyze-pilot", 0.12), ("verify-pilot", -1), ("publish", -1)):
                path = run / (operation + "-config.json")
                deadline = now + timedelta(seconds=remaining)
                cached.save_json(path, {"overall_deadline_utc": deadline.isoformat()})
                cached.save_json(run / collector.PAGE_PLAN, {"config": cached.ref(path)}, replace=True)
                with self.assertRaisesRegex(SystemExit, "end-to-end deadline"):
                    with collector.overall_window(run, operation):
                        if remaining < 0:
                            self.fail("An expired stage was allowed to start")
                        time.sleep(1)
                        self.fail("A running stage exceeded the deadline")
                record = collector.load(run / (operation + "-incomplete.json"))
                self.assertEqual((record["stage"], record["deadline_utc"]), (operation, deadline.isoformat()))

    def test_fulfilled_pilot_closes_collection(self):
        collector = tool("collect_rank_gaps")
        config = collector.load(collector.CONFIG)
        cells = {pair: {"accepted": n} for pair, n in config["targets"].items()}
        summary = {"by_pair": cells, "gate": True, "gate_discovered_by_color": {"B": 3, "W": 2}}
        self.assertFalse(collector.expansion_needed(summary, config["targets"]))
        cells["8k-8k"]["accepted"] -= 1
        self.assertTrue(collector.expansion_needed(summary, config["targets"]))

    def test_source_freeze_result_binding_and_independent_replay(self):
        collector = tool("collect_rank_gaps")
        with patch.dict(sys.modules, {"collect_rank_gaps":collector}):
            verifier = tool("verify_rank_gap_collection")
            publisher = tool("report_rank_gap_collection")
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp)
            old = run / "prior.json"
            cached.save_json(old, {"rows":[]})
            history = run / "history.json"
            cached.save_json(history, {
                "groups":{}, "split":{"train_before":"2025-09-01","confirmation_from":"2025-11-01",
                                     "validation_groups":[],"test_groups":[]},
                "blocked_ids":[], "blocked_sgfs":[], "blocked_sequences":[], "cached_bundles":{}})
            config = collector.load(collector.CONFIG)
            config.update(monthly_archives=[cached.ref(old)],
                          source_deadline_utc=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat(),
                          overall_deadline_utc=(datetime.now(timezone.utc)+timedelta(hours=2)).isoformat())
            cached.save_json(run / "config.json",config)
            query = rank_discovery._query("alice",1,"train")
            plan = run / collector.PAGE_PLAN
            cached.save_json(plan,{"pages":{"pilot":[query]}, "history":cached.ref(history),
                                   "config":cached.ref(run / "config.json")})
            cached.save_json(run / "launch-health.json",{"plan":cached.ref(plan)})
            item = row()
            item.update(black="Alice [6k]",white="Bob [7k]",page_key=query["key"])
            with patch("test_expansion_source.sgf_bytes", return_value=sgf_bytes(item, replace={"AP": "CGoban:3"})):
                payloads = {query["url"]:html_page(item), item["bundle_url"]:zip_bytes([item])}
            clock = Clock()
            real_client = expansion_source.Client

            def offline(directory,limits,deadline):
                client = real_client(directory, limits, deadline,
                                     transport=lambda url, *args: (200,{},payloads[url]), **clock.kwargs())
                client.authenticate = lambda credentials, first: client.get(first["url"],limits.html_bytes)
                return client

            with patch.object(expansion_source,"Client",offline), redirect_stdout(io.StringIO()):
                collector.collect(run,"pilot",None)
                collector.analyze(run,"pilot")
                verified = verifier.verify(run,"pilot")
            frozen = json.loads((run/"pilot/candidate-freeze.json").read_bytes())["games"]
            self.assertNotIn("result", frozen[0])
            self.assertEqual(verified["accepted_sgfs_replayed"],1)
            self.assertEqual(verified["pilot_gate_colors"],{"B":1})
            self.assertEqual(verified["pages_parsed"],1)
            cached.save_json(run / "pilot-verification.json", verified)
            cached.save_json(run / "pilot-service.json", {"cpu_usage_nanoseconds":1_375_000_000})
            (run / "checks").mkdir()
            (run / "checks/replay-time.txt").write_text("Command exited with non-zero status 1\nreplay elapsed=8.0 user=4.2 system=0.1\n")
            with patch.multiple(publisher, REPORT=run/"report.md", REVIEW=run/"review.html", MANIFEST=run/"manifest.json"):
                result = publisher.publish(run)
            self.assertEqual(result["resources"]["http_requests"], 2)
            self.assertEqual(result["resources"]["measured_auxiliary_cpu_seconds"], 4.3)
            self.assertFalse(result["resources"]["timed_operations"]["replay-time.txt"]["success"])
            self.assertEqual(result["by_pair"]["6k-7k"]["accepted"], 1)
            self.assertIn("1 with 6k Black and 0 with 6k White", (run/"report.md").read_text())
            with self.assertRaisesRegex(ValueError,"did not qualify"):
                collector.prior_evidence(run,"expansion")
            (run/"pilot/bound-rows.json").write_text("[]")
            with self.assertRaisesRegex(ValueError,"changed"):
                verifier.verify(run,"pilot")
