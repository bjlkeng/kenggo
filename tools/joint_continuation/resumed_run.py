"""Run the untouched joint-calibration slots under the December 10 allowance."""

import argparse
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from joint_continuation.run import Continuation, GpuMonitor, execute_study
from kyu_cross_rank_runtime import fingerprint


class ResumedContinuation(Continuation):
    def __init__(self, parent, previous, run, pin, origin, monitor):
        self.additional_runs = (previous,)
        super().__init__(parent, run, pin, origin, monitor)

    def evidence_module(self):
        from joint_continuation import resumed_evidence
        return resumed_evidence

    def game_deadline(self):
        from joint_continuation.resumed_runtime import GAME_END
        return GAME_END

    def selection_inputs(self):
        previous, = self.additional_runs
        return {"window_sha256": fingerprint(self.run / "window.json"),
                "previous_costs_sha256": fingerprint(previous / "owner-stop-costs-v1.json"),
                "previous_stop_sha256": fingerprint(previous / "owner-stop-before-20261207T183652564059Z.json")}


def main():
    from joint_continuation.resumed_runtime import production_locks, service_origin

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "previous", "run"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--freeze-sha256", required=True)
    args = parser.parse_args()
    parent, previous, run = (p.resolve() for p in (args.parent, args.previous, args.run))
    with production_locks(parent):
        origin = service_origin(parent, previous, run, args.freeze_sha256)
        with GpuMonitor(run, origin["process"]["cgroup"]) as monitor:
            study = ResumedContinuation(parent, previous, run, args.freeze_sha256, origin, monitor)
            execute_study(study)


if __name__ == "__main__":
    main()
