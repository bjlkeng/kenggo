"""Publish the two paired comparisons of the single from-scratch playing arm."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kenggo.rank_gap_study import SCRATCH
from export_rank_gap_scores import export
import report_rank_gap_retrain as report


INPUTS = {"path": "manifests/e2_rank_gap_scratch_inputs_v1.json",
          "sha256": "c23ebc45d5971af028b1fba42870859c717fc6e15f91e7c7be249fdb0e8f5511"}
LABELS = {"warm": "December 12 warm-start fit on the expanded data",
          "original": "December 11 checkpoint trained before the KGS additions"}
LIMIT = ("This study uses one training seed and previously examined openings. The scratch model received "
         "93,756 lifetime updates. Both earlier checkpoints received 250,008. The comparisons measure these "
         "models on the engine schedule. They do not establish a human playing rank or isolate starting "
         "weights from lifetime training.")


def warm_control(design, inputs, new, selected):
    release = report.pinned(design["warm_release"])
    warm = report.pinned(design["warm_verified"])
    warm_selected = report.pinned(release["selected"])
    if (release["bead"] != "kenggo-ydo.24"
            or not report.same_ref(design["warm_verified"], release["native_verified_games"])
            or not report.same_ref(warm["selected"], release["selected"])
            or not report.same_ref(warm["checkpoint"], warm_selected["checkpoint"])
            or not report.same_ref(warm["checkpoint"], release["checkpoint"])
            or warm["freeze_sha256"] != release["official_game_freeze"]["sha256"]
            or any(not report.same_ref(warm[k], inputs[k]) for k in ("old_summary", "old_schedule", "old_freeze"))
            or warm["slots_sha256"] != new["slots_sha256"] or warm["slots_sha256"] != design["full_slots_sha256"]
            or warm["method"] != new["method"] or warm["scheduled"] != 2300 or warm["attempted"] != 2300
            or warm["weights_sha256"] == new["weights_sha256"]
            or warm_selected["additions"]["sha256"] != selected["additions"]["sha256"]
            or selected["additions"]["sha256"] != design["expanded_data"]["sha256"]
            or not report.same_ref(warm_selected["normalizer"], selected["normalizer"])
            or not report.same_ref(design["original_games"], inputs["old_summary"])
            or not report.same_ref(design["shared_schedule"], inputs["old_schedule"])
            or not report.same_ref(design["original_game_release"], inputs["old_release"])):
        raise ValueError("The warm-start control must be the released checkpoint on the same expanded pool and slots")
    return release, warm


def verify_warm_cells(cells, previous):
    for current, saved in zip(cells, previous["cells"], strict=True):
        if ((current["panel"], current["edge"], current["target"]) != (saved["panel"], saved["edge"], saved["target"])
                or current["old"] != saved["new"]):
            raise ValueError("Reconstructed warm results differ from the sealed December 12 matchup")


def publish(run, output=None):
    run = Path(run).resolve()
    output = (output or run / "publication/review-v1").resolve()
    if output.exists():
        raise FileExistsError(output)
    design = report.pinned(INPUTS)
    original_summary, slots, original, new, selected, inputs = report.load_study(run)
    if (run.name != SCRATCH.name or selected.get("initialization") != "seeded_random"
            or selected["lifetime_updates"] != 93756 or selected["updates"] != 93756):
        raise ValueError("Only the fixed, fully trained scratch checkpoint belongs in this comparison")
    release, warm = warm_control(design, inputs, new, selected)
    warm_summary = report.compare(slots, warm, new)
    previous_summary = report.artifact(release["publications"], "summary.json")
    verify_warm_cells(warm_summary["cells"], report.pinned(previous_summary))
    if any(a["new"] != b["new"] for a, b in zip(warm_summary["cells"], original_summary["cells"], strict=True)):
        raise ValueError("Both comparisons must reuse the identical scratch games and bootstrap draws")
    warm_summary.update(attempted=new["attempted"], stop_reason=new["stop_reason"])
    if original_summary["verdict"] == "partial":
        warm_summary["verdict"] = "partial"
    history = report.artifact(release["publications"], "review.html")
    inputs.update(scratch_design=INPUTS, warm_release=design["warm_release"], previous_review=history)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".scratch-export-") as temp:
        stage = Path(temp) / "review"
        stage.mkdir()
        exports = {}
        for key, summary, control, checkpoint, verified in (
                ("warm", warm_summary, warm, release["checkpoint"], design["warm_verified"]),
                ("original", original_summary, original, inputs["old_checkpoint"], inputs["old_summary"])):
            summary["arm_description"] = f"Old is the {LABELS[key]}. New is the from-scratch fit. "
            summary["limitations"] = LIMIT
            source = dict(inputs, control=key, control_verified=verified, old_checkpoint=checkpoint,
                          scored_control_label=LABELS[key])
            folder = stage / key
            report.publish_comparison(run, folder, (summary, slots, control, new, selected, source))
            compact = export(folder)
            exports[key] = [{"path": str(p.relative_to(stage)), "sha256": report.fingerprint(p)}
                            for p in (folder / "manifest.json", compact)]
        manifest = {"schema": "rank_gap_scratch_comparisons_v1", "bead": "kenggo-ydo.25",
                    "primary": "warm", "controls": LABELS, "scratch_slots_shared_between_comparisons": len(slots),
                    "inputs": INPUTS, "selected": inputs["selected"], "scratch_verified": inputs["new_verified"],
                    "prior_warm_summary": previous_summary, "compact_chart_source": report.ref(Path(__file__).with_name(
                        "export_rank_gap_scores.py")), "exports": exports}
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        stage.rename(output)
    return report.ref(output / "manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, help="An unused publication directory")
    print(json.dumps(publish(**vars(parser.parse_args())), indent=2))
