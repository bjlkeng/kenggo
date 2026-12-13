"""Identify the expanded-data studies and their separate production services."""
from dataclasses import dataclass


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


def study_for(run):
    if run.name == LIGHT.name:
        return LIGHT
    return SCRATCH if run.name == SCRATCH.name else WARM
