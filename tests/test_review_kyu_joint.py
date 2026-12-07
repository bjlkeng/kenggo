import csv
from hashlib import sha256
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kenggo import learning_review
from kyu_joint_statistics import RANKS, analyze
from review_kyu_joint import completed_screen, publish, reference
from test_kyu_joint_statistics import panel


def write(path, data):
    path.write_text(json.dumps(data))
    return reference(path)


def fixture(root, *, null=False):
    checkpoint = "4"*64
    learning = learning_review.build({"bundle_id": "trained", "training": {"policy": {"completed_updates": 10,
        "final_checkpoint": {"sha256": checkpoint}, "update_metrics": [{"next_step": 10, "policy_loss": 2.5}]}},
        "evaluations": {}})
    source = root/"sealed"
    source.mkdir()
    old_page = source/"review-v1.html"
    old_page.write_text(learning_review.insert("<main></main>", learning))
    old_summary = write(source/"summary-v1.json", {"history": {"confirmed_games": 101, "screen_games": 307,
        "supported": 0, "review": reference(old_page)}})
    old = write(source/"release.json", {"publication": [reference(old_page), old_summary],
        "panel_totals": {"rank_only": {"N": 222}, "rank_and_search": {"N": 100}},
        "primary_decisions": {"supported_step": [], "supported_reversal": []}})
    contenders = ["gentle", "greedy"]
    recipes = {m: {r: [["raw", 1000]] for r in RANKS} for m in ("raw", "legacy", *contenders)}
    run = root/"run"
    run.mkdir()
    ref = write(run/"freeze.json", {"old_results": old, "checkpoint": {"sha256": checkpoint},
        "source": {"commit": "f"*40}, "protocol": {"candidate_order": contenders, "seed_domain": "study-test"},
        "recipes": recipes, "search_budgets": {"raw": None}})
    screen, r = panel("screen", contenders, 4)
    if null:
        r = {s["id"]: r[s["id"]] for s in screen if s["method"] in ("raw", "legacy")}
    confirm, h = panel("confirm", [] if null else ["gentle"], 8)
    key = next(s["id"] for s in confirm if s["method"] == "raw" and s["edge"] == "12k" and s["stronger_color"] == "W")
    del h[key]
    count = len(screen) + len(confirm)
    analysis = analyze(screen+confirm, {**r, **h}, contenders, repeats=128, selected=None if null else "gentle")
    summary = {"schema": "kyu_joint_summary_v1", "freeze_sha256": ref["sha256"], "analysis": analysis,
        "verification": {"admitted_with_probe": count+8, "attempted_with_probe": len(r)+len(h)+8,
                         "completed_receipts_with_probe": len(r)+len(h)+8, "verified_with_probe": len(r)+len(h)+8,
                         "unverified_reasons": {}, "verification_errors": []}}
    summary_path = run/"summary-v1.json"
    write(summary_path, summary)
    costs = {"schema": "kyu_joint_costs_v1", "freeze_sha256": ref["sha256"], "as_of_utc": "2026-12-07T08:10:00Z",
             "cpu_seconds": 3600, "gpu_reserved_seconds": 1800,
             "elapsed_since_allowance_start_seconds": 7200, "scope": "Synthetic fixture scope."}
    write(run/"resources.json", costs)
    return run, summary_path, ref["sha256"], old_page


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows = []
        self.links = []
        self.scripts = []
        self.learning = None
        self.in_learning = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "tr" and "data-stage" in a:
            self.rows.append(a)
        if tag == "a" and "href" in a:
            self.links.append(a["href"])
        if tag == "script":
            self.scripts.append(a.get("src"))
            self.in_learning = a.get("id") == "learning-data"

    def handle_data(self, text):
        if self.in_learning:
            self.learning = json.loads(text)

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_learning = False


class JointPublicationTests(unittest.TestCase):
    def test_saved_cells_paired_changes_loss_curves_hashes_and_report_links(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run, summary, pin, prior = fixture(root)
            original = reference(prior)
            out, report = run/"publication", root/"short-report-v1.md"
            manifest = publish(run, summary, out, pin, report_path=report)
            self.assertEqual(original, reference(prior))
            for name, ref in manifest["files"].items():
                self.assertEqual(ref["sha256"], sha256((out/name).read_bytes()).hexdigest())
            self.assertEqual(manifest["costs"]["sha256"], reference(run/"resources.json")["sha256"])
            page = PageParser()
            body = (out/"review-v1.html").read_text()
            page.feed(body)
            self.assertEqual(len(page.rows), (4+3)*23)
            self.assertEqual(set(page.scripts), {None})
            self.assertTrue(all((out/link).is_file() for link in page.links))
            self.assertEqual([r["current"] for r in page.learning["runs"]], [False, True])
            self.assertEqual(page.learning["runs"][-1]["training"], {})
            self.assertEqual(page.learning["runs"][0]["training"]["policy"]["points"][0]["nll"], 2.5)
            self.assertIn("Synthetic fixture scope.", body)
            self.assertIn("0.500 GPU reservation-hours", body)
            with (out/"cells-v1.csv").open() as stream:
                cells = list(csv.DictReader(stream))
            raw = next(r for r in cells if (r["stage"],r["method"],r["edge"]) == ("confirm","raw","12k"))
            self.assertEqual((raw["N"],raw["W"],raw["L"],raw["U"],raw["W_U"],raw["verified"]), ("16","8","7","1","1","15"))
            self.assertEqual(json.loads(raw["unresolved_reasons"]), {"missing_receipt": 1})
            self.assertFalse(any(r["method"] == "greedy" and r["stage"] == "confirm" for r in cells))
            with (out/"comparisons-v1.csv").open() as stream:
                contrasts = list(csv.DictReader(stream))
            self.assertEqual(sum(r["simultaneous_upper"] != "" for r in contrasts), 6)
            self.assertEqual(len(contrasts), 9)
            self.assertIn("(run/publication/review-v1.html)", report.read_text())
            self.assertIn("Fresh confirmation calibration losses", (out/"chart-v1.html").read_text())
            with self.assertRaisesRegex(ValueError, "new output"):
                publish(run, summary, out, pin)

    def test_interrupted_comparison_uses_only_consecutive_fully_signed_openings(self):
        contenders = ["gentle", "greedy"]
        slots, rows = panel("screen", contenders, 4)
        starts = sorted({s["opening"] for s in slots})
        signed = set(rows)
        signed.remove(next(s["id"] for s in slots if s["opening"] == starts[2]))
        bad = next(s["id"] for s in slots if s["opening"] == starts[0])
        rows[bad] = {"verified": False, "outcome": "U", "reason": "failed pass audit"}
        group = completed_screen(slots, rows, signed, contenders, 64)
        self.assertEqual(group["openings"], starts[:2])
        self.assertEqual(group["stage"]["pairs_per_cell"], 2)
        self.assertEqual(sum(c["counts"]["U"] for c in group["stage"]["cells"]), 1)
        self.assertEqual(sum(c["counts"]["N"] for c in group["stage"]["cells"]), 2 * 4 * 46)
        self.assertIsNone(completed_screen(slots, rows, set(), contenders, 64))

    def test_control_only_and_reject_wrong_or_corrupt_inputs(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run, summary, pin, prior = fixture(root, null=True)
            data = json.loads(summary.read_text())
            out = run/"published"
            with self.assertRaises(ValueError):
                publish(run, summary, out, "0"*64)
            self.assertFalse(out.exists())
            costs = json.loads((run/"resources.json").read_text())
            wrong_costs = root/"wrong.json"
            write(wrong_costs, {**costs, "freeze_sha256":"0"*64})
            with self.assertRaisesRegex(ValueError, "another freeze"):
                publish(run, summary, out, pin, costs_path=wrong_costs)
            self.assertFalse(out.exists())
            publish(run, summary, out, pin)
            body = (out/"review-v1.html").read_text()
            self.assertIn("Every challenger missed a screening quality requirement", body)
            with (out/"comparisons-v1.csv").open() as stream:
                self.assertTrue(all(row["method"] == "legacy" for row in csv.DictReader(stream)))
            data["analysis"]["stages"]["confirm"]["cells"].pop()
            write(summary, data)
            with self.assertRaisesRegex(ValueError, "Missing or additional"):
                publish(run, summary, run/"bad", pin)
            self.assertFalse((run/"bad").exists())

    @unittest.skipUnless(os.getenv("KENGGO_CHROMIUM") or shutil.which("chromium"), "Chromium executable unavailable")
    def test_offline_browser_selects_scheduled_comparisons_and_draws_losses(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            run, summary, pin, _ = fixture(root)
            output = run/"publication"
            publish(run, summary, output, pin)
            page = (output/"review-v1.html").read_text()
            browser_code = """
<script>
let verdict='failed';
try {
  function change(id,v){const n=document.getElementById('joint-'+id);n.value=v;n.dispatchEvent(new Event('change'));}
  function count(){return document.querySelectorAll('#joint-cells tbody tr:not([hidden])').length;}
  const chart=document.querySelectorAll('.loss-chart tbody tr');
  if(count()!==69||chart.length!==3||document.querySelectorAll('.track i').length!==9)throw Error('initial');
  change('panel','self');change('method','gentle');
  if(count()!==11)throw Error('fresh candidate');
  change('stage','screen');change('method','greedy');change('panel','sl');
  if(count()!==12)throw Error('screen candidate');
  change('stage','confirm');
  if(count()!==36||document.getElementById('joint-method').value!=='')throw Error('unscheduled');
  if(!document.querySelector('#learning-review')||!document.querySelector('#lr-run'))throw Error('learning');
  verdict='passed';
} catch(e) { verdict += String(e); }
const stamp=document.createElement('output');stamp.id='joint-browser-test';stamp.textContent=verdict;document.body.append(stamp);
</script>"""
            fixture_page = root/"browser-fixture.html"
            fixture_page.write_text(page.replace("</body>", browser_code+"</body>"))
            binary = os.getenv("KENGGO_CHROMIUM") or shutil.which("chromium")
            proc = subprocess.run([binary, "--headless", "--disable-gpu", "--disable-background-networking", "--disable-extensions",
                "--no-sandbox", "--disable-sync", "--disable-component-update", "--no-first-run",
                "--user-data-dir="+str(root/"chromium-profile"), "--dump-dom", fixture_page.as_uri()],
                capture_output=True, timeout=25, check=True)
            self.assertIn(b'<output id="joint-browser-test">passed</output>', proc.stdout)


if __name__ == "__main__":
    unittest.main()
