"""Check distribution contents, third-party credits and the pinned search recipes."""

from base64 import b64decode
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import csv
import json
import subprocess

from web.bundle import DIST, OUTPUT
from web.notices import NOTICES, REVIEWED, WEB, check_dependencies


class BundleTest(TestCase):
    def test_standalone_copy_has_no_external_assets_and_matches_installed_version(self):
        html = (OUTPUT / "KengGo.html").read_bytes()
        self.assertTrue((OUTPUT / "index.html").read_bytes() == html)
        self.assertIn(sha256(html).hexdigest(), (OUTPUT / "sw.js").read_text())
        self.assertNotIn(b"/assets/", html)
        self.assertNotIn(b"/api/", html)
        self.assertNotIn(b"<script src=", html)
        self.assertNotIn(b'<link rel="stylesheet"', html)
        embedded = html.split(b'id="assets">', 1)[1].split(b"</script>", 1)[0]
        assets = json.loads(embedded)
        self.assertEqual(assets["licenses"], NOTICES.read_text())
        self.assertEqual(assets["licenses"], (OUTPUT / "licenses.txt").read_text())
        for key in ("policy", "lead", "features"):
            digest = assets[key]["sha256"]
            data = b64decode(assets[key]["data"], validate=True)
            name = "features.wasm" if key == "features" else digest + ".bin"
            self.assertEqual(sha256(data).hexdigest(), digest)
            self.assertTrue(data == (DIST / name).read_bytes())

    def test_changes_to_reviewed_packages_or_licenses_stop_installation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in REVIEWED:
                (root / name).parent.mkdir(exist_ok=True)
                (root / name).write_bytes((WEB / name).read_bytes())
            check_dependencies(root)
            for name in REVIEWED:
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "Review third-party terms"):
                    (root / name).write_text("{}")
                    check_dependencies(root)
                (root / name).write_bytes((WEB / name).read_bytes())

    def test_play_notices_cover_weights_worker_and_native_code(self):
        text = NOTICES.read_text()
        lead = json.loads((DIST / "lead.json").read_text())
        license_text = Path("web/licenses/katago-network.txt").read_text()
        self.assertEqual(lead["license"], license_text)
        self.assertIn(license_text.strip(), text)
        for credit in (lead["model"], "Aaron D. Gifford", "Niels Lohmann", "Evan Nemerson",
                       "Copyright (c) 2009 Florian Loitsch",
                       "Copyright (c) 2008-2009 Bjoern Hoehrmann <bjoern@hoehrmann.de>",
                       "David Bau", "Copyright (C) 2010 by Johannes Baagøe", "@tensorflow/tfjs-core",
                       "@tensorflow/tfjs-backend-webgl", "Apache License", "Lucide Icons", "Jake Archibald",
                       "Emscripten 4.0.23", "Copyright 2018 The Emscripten Authors", "LLVM Exceptions",
                       "Rich Felker", "musl", "compiler-rt", "Sun Microsystems, Inc.",
                       "David Schultz <das@FreeBSD.ORG>", "2018, Arm Limited"):
            with self.subTest(credit=credit):
                self.assertIn(credit, text)
        self.assertNotIn("SIL OPEN FONT LICENSE", text)

    def test_default_matches_the_recommended_step_settings_at_every_level(self):
        program = """
          import {defaultStyle, recipe} from './web/src/game.ts'
          const ranks = Array.from({length: 12}, (_, i) => (i + 1) + 'k')
          console.log(JSON.stringify(Object.fromEntries(ranks.map(rank => [rank, recipe(defaultStyle, rank)]))))
        """
        profiles = json.loads(subprocess.check_output(["node", "--input-type=module", "-e", program]))
        with Path("reports/e4_step_tune_recipes_v1.csv").open() as source:
            for row in csv.DictReader(source):
                weights = dict(json.loads(row["recommended_recipe_per_1000"]))
                self.assertEqual(profiles.pop(row["rank"]),
                                 [weights.get(k, 0) for k in ("raw", "greedy", "direct5", "direct8")])
        self.assertFalse(profiles)

    def test_saved_wide_games_match_the_owner_selected_proposal(self):
        profiles = json.loads(Path("web/src/wide.json").read_text())
        self.assertEqual(set(profiles), {f"{k}k" for k in range(1, 13)})
        with Path("reports/e4_wide_search_recipes_v1.csv").open() as source:
            for row in csv.DictReader(source):
                weights = dict(json.loads(row["locked_recipe_per_1000"]))
                self.assertEqual(profiles.pop(row["rank"]),
                                 [weights.get(k, 0) for k in ("raw", "greedy", "direct5", "direct8")])
        self.assertFalse(profiles)

    def test_search_recipes_match_retained_e4_settings(self):
        recipes = json.loads(Path("web/src/recipes.json").read_text())
        with Path("reports/e4_fine_search_recipes_v1.csv").open() as source:
            for row in csv.DictReader(source):
                weights = dict(json.loads(row["recommended_recipe_per_1000"]))
                self.assertEqual(recipes.pop(row["rank"]),
                                 [weights.get(k, 0) for k in ("raw", "greedy", "direct5", "direct8")])
        self.assertEqual(recipes, dict(top=[0, 1000, 0, 0], soft=[400, 600, 0, 0],
                                       five=[0, 500, 500, 0], eight=[0, 150, 0, 850]))
