from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase

from fastapi.testclient import TestClient

from kenggo.go import PASS
from kenggo.match_sgf import replay_match_sgf
from web.service import POLICY, app

BASE = dict(version="scratch-93756-v1", rank="6k", style="soft", human="B",
            seed=123, moves=[], resigned=False)


class PlayTest(TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def open(self, **changes):
        response = self.client.post("/api/open", json=BASE | changes)
        self.assertEqual(response.status_code, 200)
        return response.json()

    def test_input_and_illegal_replay(self):
        for change in (dict(rank="1d"), dict(style="search"), dict(version="old"),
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

    def test_no_exposed_source_or_checkpoint(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        for url in ("/web/service.py", "/state.pt", "/api/openapi.json", "/runs/"):
            self.assertEqual(self.client.get(url).status_code, 404)
