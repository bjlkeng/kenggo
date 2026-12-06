from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kyu_cross_rank_statistics import analyze, bootstrap_seed, decision, intervals, join_results
import review_cross_rank_selfplay as publication


def fixtures(raw, search):
    games = []
    for panel, outcomes in (("rank_only", raw), ("rank_and_search", search)):
        for opening, pair in enumerate(outcomes, 1):
            for color, result in zip(("B", "W"), pair, strict=True):
                other = "B" if color == "W" else "W"
                games.append({"id": f"{panel}-{opening}-{color}", "panel": panel, "edge": "12k-11k",
                              "kind": "adjacent", "weaker": "12k", "stronger": "11k", "opening": opening,
                              "cohort": str(opening % 2), "opening_sha256": str(opening), "opening_actions": [opening],
                              "stronger_color": color, "ranks": {color: "11k", other: "12k"},
                              "arms": {color: "raw" if panel == "rank_only" else "wider",
                                       other: "raw" if panel == "rank_only" else "greedy"},
                              "seeds": {color: opening, other: 100+opening}, "outcome": result,
                              "reason": "uncertain" if result == "U" else "score", "verified": True, "sgf": None})
    return games


class CrossRankStatisticsTests(unittest.TestCase):
    def test_profile_guidance_requires_both_wide_comparisons_or_a_paired_decline(self):
        def cell(panel, edge, kind, interval):
            weaker, stronger = edge.split("-")
            return {"panel": panel, "edge": edge, "kind": kind, "weaker": weaker, "stronger": stronger,
                    "score_bounds": [sum(interval)/2]*2, "pointwise": {"interval": interval}}

        first = cell("rank_only", "12k-9k", "wider", [.6, .8])
        second = cell("rank_only", "9k-6k", "wider", [.5, .7])
        selected = cell("rank_and_search", "6k-5k", "adjacent", [.1, .3])
        contrast = {"edge": "6k-5k", "pointwise": {"interval": [-.4, 0]}}
        data = {"cells": [first, second, selected], "contrasts": [contrast]}
        self.assertEqual(list(publication.profile_guidance(data)), [])
        second["pointwise"]["interval"][0] = .51
        contrast["pointwise"]["interval"][1] = -.01
        preset, search = publication.profile_guidance(data)
        self.assertIn("try raw 12k, 9k and 6k", preset)
        self.assertIn("5k vs 6k", search)
        selected["pointwise"]["interval"][1] = .5
        self.assertEqual(list(publication.profile_guidance(data)), [preset])

    def test_draws_missing_and_colors_stay_in_all_scheduled_counts(self):
        raw = [("W", "D"), ("L", "U"), ("W", "U"), ("W", "D")]
        games = fixtures(raw, raw[:2])
        games[3]["verified"] = False
        answer = analyze(games, repeats=200)
        cell, search = answer["cells"]
        self.assertEqual(cell["counts"], {"N": 8, "W": 3, "L": 1, "D": 2, "U": 2, "verified": 7})
        self.assertEqual(cell["score_bounds"], [.5, .75])
        self.assertEqual(cell["by_color"]["W"], {"N": 4, "W": 0, "L": 0, "D": 2, "U": 2, "verified": 3})
        self.assertEqual(cell["unresolved_reasons"], {"uncertain": 2})
        self.assertEqual(cell["verdict"], "insufficient_evidence")
        self.assertEqual(cell["exclusions"], ["incomplete_verified_coverage", "over_10_percent_unresolved"])
        self.assertEqual(search["stronger_rule"], "wider")
        self.assertIsNone(search["adjusted"])
        self.assertEqual(answer["contrasts"][0]["score_bounds"], [-.25, .25])
        self.assertFalse(answer["whole_ladder_supported"])

    def test_match_pairs_use_only_shared_openings_and_the_same_bootstrap_draw(self):
        shared = [("W", "W"), ("L", "L"), ("D", "L"), ("L", "W")] * 4
        games = fixtures(shared + [("W", "W")] * 16, shared)
        answer = analyze(games, repeats=500)
        contrast = answer["contrasts"][0]
        self.assertEqual(contrast["pairs"], 16)
        self.assertEqual(contrast["by_panel"]["rank_only"]["N"], 32)
        self.assertEqual(contrast["score_bounds"], [0., 0.])
        self.assertEqual(contrast["pointwise"]["endpoint_methods"], ["hoeffding", "hoeffding"])
        self.assertGreater(contrast["pointwise"]["interval"][1], 0)
        self.assertNotEqual(answer["cells"][0]["score_bounds"], answer["cells"][1]["score_bounds"])
        wrong = deepcopy(games)
        wrong[-1]["seeds"]["B"] += 1
        with self.assertRaisesRegex(ValueError, "identical openings"):
            analyze(wrong, repeats=100)

    def test_stratified_constant_endpoint_gets_bounded_mean_interval(self):
        groups = {"population": [[1.,1.]]*32, "validation": [[0.,0.]]*32}
        result = intervals(groups, 1, 600, adjusted=True)
        np.testing.assert_allclose(result["score_bounds"], [.5,.5])
        self.assertEqual(result["pointwise"]["endpoint_methods"], ["hoeffding"]*2)
        radius = np.sqrt(np.log(2/.05)/(2*64))
        np.testing.assert_allclose(result["pointwise"]["interval"], [.5-radius,.5+radius])
        self.assertLess(result["adjusted"]["interval"][0], result["pointwise"]["interval"][0])

    def test_fixed_marginal_seed_and_strata_match_direct_pair_resampling(self):
        groups={"a": np.array([[0,.5],[0,0],[1,1]]), "b": np.array([[.5,1],[1,1]])}
        seed=bootstrap_seed(2026120608, "12k-11k", "shared")
        self.assertNotEqual(seed,bootstrap_seed(2026120608,"12k-11k","rank_only"))
        result=intervals(groups, seed, 4000)
        rng=np.random.default_rng(seed)
        dist=sum(values[rng.integers(len(values),size=(4000,len(values)))].sum(axis=1)/5 for values in groups.values())
        self.assertEqual(result["pointwise"]["endpoint_methods"], ["paired_block_bootstrap"]*2)
        low, high = np.quantile(dist, [.025,.975], axis=0)
        np.testing.assert_allclose(result["pointwise"]["interval"], [low[0], high[1]])
        np.testing.assert_allclose(result["pointwise"]["if_all_U_worst"], [low[0], high[0]])
        np.testing.assert_allclose(result["pointwise"]["if_all_U_best"], [low[1], high[1]])
        self.assertEqual(intervals(groups,seed,4000), result)

    def test_decisions_require_strict_adjusted_bound_and_complete_coverage(self):
        eligible={"N":20,"U":2,"verified":20}
        self.assertEqual(decision([.51,.8],eligible)[0],"supported_step")
        self.assertEqual(decision([.1,.49],eligible)[0],"supported_reversal")
        self.assertEqual(decision([.5,.7],eligible)[0],"insufficient_evidence")
        self.assertEqual(decision([.7,1],dict(eligible, U=3))[0],"insufficient_evidence")
        self.assertEqual(decision([.7,1],dict(eligible, verified=19))[0],"insufficient_evidence")

    def test_missing_unverified_and_damaged_evidence_are_unresolved(self):
        slots = [{"id": str(i)} for i in range(6)]
        with TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"ok.sgf").write_bytes(b"(;FF[4])")
            pin=sha256((root/"ok.sgf").read_bytes()).hexdigest()
            records=[{"id":str(i),"outcome":"W","reason":"score","verified":True,"sgf":"ok.sgf","sgf_sha256":pin,"plies":8}
                     for i in range(5)]
            records[1]["verified"]=False
            records[2]["fault"]="timeout"
            records[3]["sgf"]="missing.sgf"
            records[4]["sgf_sha256"]="0"*64
            out=join_results(slots,records,root)
            self.assertEqual([item["outcome"] for item in out],["W"]+["U"]*5)
            self.assertEqual([item["reason"] for item in out[-3:]],["missing_sgf","sgf_hash_mismatch","missing_record"])
            self.assertEqual([item["verified"] for item in out],[True]+[False]*5)
            with self.assertRaisesRegex(ValueError,"unscheduled"):
                join_results([],records,root)
            with self.assertRaisesRegex(ValueError,"one valid record"):
                join_results(slots,records+records,root)
            records[0]["sgf"]="../outside.sgf"
            with self.assertRaisesRegex(ValueError,"relative SGF"):
                join_results(slots,records,root)

    def test_full_review_preserves_search_budgets_and_escapes_saved_reasons(self):
        games = fixtures([("W", "U"), ("L", "W")], [("W", "D"), ("L", "W")])
        games[1]["reason"] = "fixture </script><b>"
        data = analyze(games, repeats=200)
        data.update(games=games, costs={"scope": "Fixture.", "gpu_reserved_seconds": 5, "cpu_seconds": 3, "elapsed_seconds": 8},
                    history={"rows": [], "screen_games": 0, "confirmed_games": 0, "supported": 0,
                             "review": {"path": "prior.html"}, "previous_forecast_hours": {"shorter": 1, "central": 2, "longer": 3}},
                    selected_rules={"11k": "wider", "12k": "greedy"}, move_budgets={
                        "greedy": {"simulations": 0, "width": 3, "depth": 3, "margin_points": 0},
                        "wider": {"simulations": 6, "width": 5, "depth": 3, "margin_points": 0}})
        learning = {"schema": "learning_review_v1", "runs": []}
        with TemporaryDirectory() as temp:
            run = Path(temp)
            text = publication.review(data, learning, run/"publication", run)
            self.assertNotIn("fixture </script><b>", text)
            embedded = json.loads(re.search(r'<script type="application/json" id="xr-data">(.*?)</script>', text)[1])
            self.assertEqual(embedded["games"][1]["reason"], games[1]["reason"])
            self.assertEqual(text.count('class="xr-chart-group"'), 6)
            self.assertIn('id="learning-review"', text)
            settings = list(publication.budget_rows(data))
            self.assertEqual(settings[1], ("Top move", "12k", 0, "—", 0, "—"))
            self.assertEqual(settings[2], ("5 candidates", "11k", 6, 5, 3, 0))
            self.assertIn("../freeze.json", publication.markdown(data, run/"publication", run/"publication", run))


if __name__ == "__main__":
    unittest.main()
