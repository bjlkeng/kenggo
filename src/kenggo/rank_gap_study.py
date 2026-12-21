"""Identify the expanded-data studies and their separate production services."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class RankGapStudy:
    name: str
    base: str
    plan: str
    prefix: str
    date: str

    def unit(self, phase):
        return f"kenggo-{self.prefix}-{phase}-{self.date}.service"


WARM = RankGapStudy("e2-rank-gap-retrain-2026-12-12", "d6d4a550c45dc9ecf09b99267c5eaa4e943293bf",
                    "plan/e2_rank_gap_retrain_v1.md", "gap-retrain", "20261212")
SCRATCH = RankGapStudy("e2-rank-gap-scratch-2026-12-13", "c9916bdbb3d1004698d97128452d64104380f33b",
                       "plan/e2_rank_gap_scratch_v1.md", "gap-scratch", "20261213")
LIGHT = RankGapStudy("e4-scratch-light-calibration-2026-12-13", "d3836d417a08a98a0abf05dd0462afd991c5513a",
                     "plan/e4_scratch_light_calibration_v1.md", "scratch-light", "20261213")


FINE = RankGapStudy("e4-fine-search-2026-12-15", "4eac673b400f1a1b08fb1111d7ee5fc2509acaab",
                    "plan/e4_fine_search_v1.md", "fine-search", "20261215")

CONFIRM = RankGapStudy("e4-12k-confirmation-2026-12-17", "ee93df2c6796f4508ca0669809a030ca758d308a",
                       "plan/e4_12k_confirmation_v1.md", "confirm-12k", "20261217")

WIDE = RankGapStudy("e4-wide-search-2026-12-18", "e74856a0ed5c9dfdcc182fcce8cb77abb775e4f6",
                    "plan/e4_wide_search_v1.md", "wide-search", "20261218")

STEP = RankGapStudy("e4-step-tune-2026-12-21", "12c10a83964418f53fa0376ca863258d1f7b1bed",
                    "plan/e4_step_tune_v1.md", "step-tune", "20261221")


@dataclass(frozen=True)
class Placement:
    cpus: tuple[int, ...]
    mask: str
    workers: int

    def matches(self, unit):
        return unit.get("CPUAffinity") == self.mask and unit.get("CPUQuotaPerSecUSec") == f"{self.workers}s"


ORIGINAL = Placement((0, 1, 2, 3, 6, 7, 8, 9), "0-3 6-9", 4)
SIX = Placement(tuple(range(6)), "0-5", 6)
TEN = Placement(tuple(range(10)), "0-9", 10)
PLACEMENTS = {FINE.name: SIX, CONFIRM.name: SIX, WIDE.name: TEN, STEP.name: TEN}
# Spawned engines and offline replay children must validate the same placement as their controller.
ACTIVE = PLACEMENTS.get(os.environ.get("KENGGO_MATCH_STUDY"), ORIGINAL)


def placement_for(run):
    return PLACEMENTS.get(run.name, ORIGINAL)


def study_for(run):
    if run.name == STEP.name:
        return STEP
    if run.name == WIDE.name:
        return WIDE
    if run.name == CONFIRM.name:
        return CONFIRM
    if run.name == FINE.name:
        return FINE
    if run.name == LIGHT.name:
        return LIGHT
    return SCRATCH if run.name == SCRATCH.name else WARM
