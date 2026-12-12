from copy import deepcopy
import unittest

from kenggo.canonical_data import digest
from kenggo.rank_gap_training_data import training_membership


class SupplementalMembershipTest(unittest.TestCase):
    def setUp(self):
        self.split = {"train_before": "2025-09-01", "validation_groups": ["held"], "test_groups": ["sealed"]}
        record = {"metadata": {"DT": "2025-08-31", "KM": 6.5, "RU": "Japanese"},
                  "source": {"source_url": "game", "sgf_sha256": "original"},
                  "eligibility": {"black_group": "a", "white_group": "b", "black_identity_valid": False,
                                  "white_identity_valid": True},
                  "actions": [{"color": "B"}, {"color": "W"}], "trajectory_sha256": "moves",
                  "recorded_value_supported": False, "replay_validated": True, "structural_exclusions": [],
                  "sealed_final": False}
        self.row = {"record": record, "canonical_sha256": digest(record), "source_url": "game",
                    "role": "train", "eligible_colors": ["B", "W"]}
        self.decision = {"eligible_moves": 2, "sgf_sha256": "original", "trajectory_sha256": "moves",
                         "groups": ["a", "b"]}

    def test_both_moves_keep_identity_and_value_masks(self):
        m = training_membership(self.row, self.decision, self.split)
        self.assertEqual((m["policy_actions"], m["value_actions"]), (2, 0))
        self.assertEqual(m["known_persona_colors"], ["W"])
        self.assertEqual(m["identity_valid"], [False, True])

    def test_new_dates_groups_and_eligible_sides_must_still_be_training_only(self):
        for date, black, role, sides in [
                ("2025-09-01", "a", "train", ["B", "W"]),
                ("2025-08-31", "held", "train", ["B", "W"]),
                ("2025-08-31", "sealed", "train", ["B", "W"]),
                ("2025-08-31", "a", "validation_development", ["B", "W"]),
                ("2025-08-31", "a", "train", ["W"])]:
            with self.subTest(date=date, black=black, role=role, sides=sides):
                row = deepcopy(self.row)
                row["role"], row["eligible_colors"] = role, sides
                row["record"]["metadata"]["DT"] = date
                row["record"]["eligibility"]["black_group"] = black
                row["canonical_sha256"] = digest(row["record"])
                with self.assertRaises(ValueError):
                    training_membership(row, {**self.decision, "groups": [black, "b"]}, self.split)

    def test_changed_source_digest_cannot_enter_training(self):
        with self.assertRaises(ValueError):
            training_membership(self.row, {**self.decision, "sgf_sha256": "changed"}, self.split)
