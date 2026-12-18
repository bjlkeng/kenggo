from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import csv
import json

from fastapi.testclient import TestClient

from kenggo.go import PASS
from kenggo.match_sgf import replay_match_sgf
from web import notices
from web.notices import REVIEWED, WEB, check_dependencies
from web.service import LEAD, POLICY, app

BASE = dict(version="scratch-93756-v1", rank="6k", style="soft", human="B",
            seed=123, moves=[], resigned=False)


class PlayTest(TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def open(self, **changes):
        response = self.client.post("/api/open", json=BASE | changes)
        self.assertEqual(response.status_code, 200)
        return response.json()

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
        text = self.client.get("/licenses.txt").text
        license_text = Path("web/licenses/katago-network.txt").read_text()
        self.assertEqual(self.client.get("/lead.json").json()["license"], license_text)
        self.assertIn(license_text.strip(), text)
        for credit in (LEAD["model"], "Aaron D. Gifford", "Niels Lohmann", "Evan Nemerson",
                       "Copyright (c) 2009 Florian Loitsch",
                       "Copyright (c) 2008-2009 Bjoern Hoehrmann <bjoern@hoehrmann.de>",
                       "David Bau", "Copyright (C) 2010 by Johannes Baagøe", "@tensorflow/tfjs-core",
                       "@tensorflow/tfjs-backend-webgl", "Apache License", "Lucide Icons", "Jake Archibald"):
            with self.subTest(credit=credit):
                self.assertIn(credit, text)
        self.assertNotIn("SIL OPEN FONT LICENSE", text)

    def test_service_notices_cover_bundled_code(self):
        with TemporaryDirectory() as tmp, patch.object(notices, "NOTICES", Path(tmp) / "notices.txt"):
            notices.service_notices()
            text = notices.NOTICES.read_text()
            for credit in ("icu_normalizer-1.5.0", "Copyright © 2020-2024 Unicode, Inc.",
                           "lru-0.18.5", "Copyright (c) 2016 Jerome Froelich", "PyO3 Project",
                           "Gregory P. Ward", "Django Software Foundation", "Copyright © 1991-2026 Unicode, Inc."):
                self.assertIn(credit, text)
            with patch.dict(notices.REVIEWED_NATIVE, clear=True), self.assertRaisesRegex(
                ValueError, "Review native"
            ):
                notices.service_notices()

    def test_input_and_illegal_replay(self):
        for change in (dict(rank="1d"), dict(style="unknown"), dict(version="old"),
                       dict(moves=[False]), dict(moves=[362]), dict(moves=[0] * 802)):
            self.assertEqual(self.client.post("/api/open", json=BASE | change).status_code, 422)
        for change in (dict(moves=[PASS, PASS, 0]), dict(moves=[1, 1]), dict(human="W", resigned=True)):
            self.assertEqual(self.client.post("/api/open", json=BASE | change).status_code, 409)
        state = self.open(moves=[1, 0, 19], rank="1k")
        self.assertEqual(state["frame"]["captures"], {"B": 1, "W": 0})
        self.assertEqual(state["previous"][2]["board"][0], "W")
        self.assertEqual(state["frame"]["board"][0], ".")
        data = state["input"]
        self.assertFalse(data["legal"][0])  # Suicide after the capture.
        self.assertTrue(data["legal"][PASS])
        self.assertEqual(data["rank"], 15)
        self.assertEqual(data["colors"], [0] * 13 + [-1, 1, -1])
        self.assertEqual(data["valid"], [1] * 9 + [0] * 7)

    def test_one_turn_wins_race_and_bad_requests_cannot_advance(self):
        turn = dict(session=self.open()["session"], ply=0, color="B", action=180)

        def post(**changes):
            return self.client.post("/api/move", json=turn | changes)

        self.assertEqual(post(color="W").status_code, 409)
        self.assertEqual(post(session="expired").status_code, 410)
        with ThreadPoolExecutor(2) as pool:
            self.assertEqual(sorted(pool.map(lambda _: post().status_code, range(2))), [200, 409])
        self.assertEqual(post(ply=1, color="W").status_code, 409)
        self.assertEqual(post(ply=1, color="W", action="resign").status_code, 409)
        response = post(ply=1, color="W", action=PASS).json()
        self.assertEqual(response["ply"], 2)
        self.assertEqual(response["frame"]["turn"], "B")
        end = post(ply=2, action=PASS).json()
        self.assertEqual(end["status"], "unresolved")
        self.assertIsNone(end["outcome"]["winner"])
        self.assertNotIn("input", end)
        self.assertEqual(post(ply=3, color="W", action=0).status_code, 409)

    def test_sgf_restores_settings_prisoners_and_endings(self):
        for moves, resign, status in (([1, 0, 19, PASS], True, "resolved"),
                                      ([1, 0, 19, PASS, PASS], False, "unresolved")):
            record = dict(BASE, moves=moves, resigned=resign)
            response = self.client.post("/api/sgf", json=record)
            self.assertEqual(response.status_code, 200)
            metadata = dict(version=BASE["version"], rank="6k", style="soft", human="B", seed=123,
                            checkpoint=POLICY["checkpoint"], weights=POLICY["sha256"],
                            normalizer=POLICY["normalizerHash"], backend="webgl2", search=False)
            game = replay_match_sgf(response.content, expected_metadata=metadata)
            self.assertEqual(game.status, status)
            self.assertEqual([m.action for m in game.moves], moves)
            self.assertEqual(game.position.captured_white, 1)
            self.assertEqual(game.outcome.winner, "W" if resign else None)
            self.assertEqual(b"RE[W+R]" in response.content, resign)

    def test_search_recipes_match_retained_e4_settings(self):
        recipes = json.loads(Path("web/src/recipes.json").read_text())
        with Path("reports/e4_fine_search_recipes_v1.csv").open() as source:
            for row in csv.DictReader(source):
                weights = dict(json.loads(row["recommended_recipe_per_1000"]))
                self.assertEqual(recipes.pop(row["rank"]),
                                 [weights.get(k, 0) for k in ("raw", "greedy", "direct5", "direct8")])
        self.assertEqual(recipes, dict(top=[0, 1000, 0, 0], soft=[400, 600, 0, 0],
                                       five=[0, 500, 500, 0], eight=[0, 150, 0, 850]))

    def test_search_is_bounded_read_only_and_keeps_the_prepass_position(self):
        root = self.open(style="five", moves=[1, 0, 19, PASS], human="W")
        request = dict(session=root["session"], ply=4, color="B")

        def search(actions, **changes):
            return self.client.post("/api/search", json=dict(request, actions=actions) | changes)

        for actions in ([], list(range(9)), [False], [-1], [362]):
            self.assertEqual(search(actions).status_code, 422)
        for actions in ([60, 60], [1], [PASS, 19]):
            self.assertEqual(search(actions).status_code, 409)
        self.assertEqual(search([60], color="W").status_code, 409)
        self.assertEqual(search([60], session="expired").status_code, 410)
        after, before = search([60, PASS]).json()
        self.assertEqual(search([PASS, 60]).json(), [before, after])
        self.assertEqual((after["turn"], before["turn"]), ("W", "B"))
        self.assertIn(22 * 60 + 2, after["ones"])
        self.assertIn(22 * 19 + 1, before["ones"])
        self.assertEqual(before["globals"][:2], [1, 0])
        self.assertEqual(after["globals"][:2], [0, 1])
        move = self.client.post("/api/move", json=dict(request, action=60)).json()
        self.assertEqual(move["ply"], 5)
        self.assertEqual(move["frame"]["captures"], {"B": 1, "W": 0})
        self.assertEqual(search([72]).status_code, 409)

    def test_search_uses_certified_score_after_a_second_pass(self):
        black = [i for i in range(181) if i not in (0, 2, 4)]
        white = [i for i in range(360, 180, -1) if i not in (360, 358)]
        moves = [a for pair in zip(black, white, strict=True) for a in pair] + [PASS]
        root = self.open(style="eight", moves=moves)
        request = dict(session=root["session"], ply=len(moves), color="W")
        scores = self.client.post("/api/search", json=dict(request, actions=[PASS, 358])).json()
        self.assertEqual(scores[0], {"whiteLead": 5.5})
        self.assertEqual(scores[1]["turn"], "B")
        end = self.client.post("/api/move", json=dict(request, action=PASS)).json()
        self.assertEqual(end["outcome"]["white_minus_black_halfpoints"], 11)

    def test_search_sgf_identifies_the_selected_policy_and_lead_model(self):
        for style, rank in (("search", "6k"), ("search", "12k"), ("five", "12k"), ("eight", "1k")):
            record = dict(BASE, style=style, rank=rank, moves=[60, 300])
            data = self.client.post("/api/sgf", json=record).content
            metadata = dict(version=BASE["version"], rank=rank, style=style, human="B", seed=123,
                            checkpoint=POLICY["checkpoint"], weights=POLICY["sha256"],
                            normalizer=POLICY["normalizerHash"], backend="webgl2",
                            search=(style, rank) != ("search", "12k"), recipe="e4-scratch-light-v1",
                            lead_model=LEAD["model"], lead_weights=LEAD["sha256"])
            game = replay_match_sgf(data, expected_metadata=metadata)
            self.assertEqual([m.action for m in game.moves], record["moves"])

    def test_no_exposed_source_or_checkpoint(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        for url in ("/web/service.py", "/state.pt", "/api/openapi.json", "/runs/", "/kenggo-features"):
            self.assertEqual(self.client.get(url).status_code, 404)
