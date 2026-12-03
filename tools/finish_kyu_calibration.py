"""Publish reproducible inputs, analyzed results, tracking and costs for the kyu sweep."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess

from kenggo.calibration_analysis import final_summary
from kenggo.checkpoints import file_hash, read_json, save_json
from kenggo.continuation_data import read


REPO = Path(__file__).resolve().parents[1]
BASE = "41df13515b33eb2f7991b6afd21672c1707e875f"


def pin(path):
    path = Path(path).resolve()
    try:
        name = str(path.relative_to(REPO))
    except ValueError:
        name = str(path)
    return {"path": name, "sha256": file_hash(path)}


def summary_inputs(run, freeze_pin):
    frozen = read_json(run / "freeze.json", freeze_pin)
    cfg = read(frozen["config"])
    sample = read(frozen["sample"])
    base = read(cfg["base_request"])
    return {"schema": "kyu_calibration_inputs_v1", "bead": "kenggo-0nb.5", "review_base": BASE,
            "source": frozen["source"], "freeze": pin(run/"freeze.json"), "configuration": frozen["config"],
            "previous_study": cfg["historical_pilot"], "development_inputs": cfg["development"],
            "base_request_ref": cfg["base_request"], "base_request": base, "checkpoint": sample["checkpoint"],
            "seeds": pin(run/"seeds.json"), "sample": pin(run/"sample.json"), "preflight": pin(run/"preflight.json"),
            "profile_signatures": read(frozen["profiles"]), "coverage": {
                rank: {"positions": len(v["positions"]), "cohorts": v["cohorts"]} for rank,v in sample["ranks"].items()},
            "limits": {k: cfg[k] for k in ("start_utc", "wall_hours", "screen_hours", "match_hours",
                                           "concurrency", "preflight_cpus", "output_guard_bytes")},
            "deadline_utc": frozen["deadline_utc"]}


def tracking(run, summary, summary_pin, directory, costs_path, costs_pin):
    import wandb
    from kenggo.tracking import WandbSink

    resources = read_json(costs_path, costs_pin)
    if (resources["schema"] != "kyu_calibration_resources_v1"
            or resources["freeze"]["sha256"] != summary["freeze"]["sha256"]):
        raise ValueError("Tracking requires a pinned resource snapshot from this calibration")
    costs_ref = {"path": pin(costs_path)["path"], "sha256": costs_pin}
    directory.mkdir(parents=True, exist_ok=False)
    for key in ("WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_CONFIG_DIR"):
        os.environ[key] = str(directory / key.lower())
    cfg = read(summary["config"])
    base = read(cfg["base_request"])["learned_artifacts"]
    train = read_json(base["config_path"], base["config_sha256"])
    settings = {k: train[k] for k in ("entity", "project", "base_url")}
    settings.update(comparison="twelve-kyu-calibration", purpose="engine-calibration", arm="rank-grid",
                    seed=cfg["seed"], parameters=cfg["arms"], inputs={"freeze": summary["freeze"]})
    sink = WandbSink(directory, settings, {"source": summary["source"], "summary_sha256": summary_pin,
                                         "resource_snapshot": costs_ref},
                     "kyu-grid-"+summary_pin[:12], mode="offline", resume=False)
    step = 0
    for phase in ("screen", "confirmation"):
        for rank in cfg["ranks"]:
            for arm, cell in summary[phase][rank].items():
                measures = {"stage": phase, "rank": rank, "arm": arm, **cell["counts"],
                            "verified": cell["coverage"]["verified"], "pairs": cell["pairs"]}
                if cell["score_bounds"] is not None:
                    measures.update(score_low=cell["score_bounds"][0], score_high=cell["score_bounds"][1],
                                    interval_low=cell["interval"][0], interval_high=cell["interval"][1])
                agreement = summary["human"][rank]["overall"].get(arm, {}).get("agreement", {}).get("estimate")
                if agreement is not None:
                    measures["human_agreement"] = agreement
                sink.log(step, measures, 0)
                step += 1
    sink.finish("completed", {
        "training_updates": 0,
        "screen_games": len(summary["games"]["screen"]),
        "confirmation_games": len(summary["games"]["confirmation"]),
        "cpu_seconds": resources["cpu_seconds"],
        "gpu_seconds": resources["gpu_seconds"],
        "elapsed_seconds": resources["elapsed_seconds"],
        "production_cpu_seconds": resources["production_cpu_nsec"] / 1e9,
        "auxiliary_cpu_seconds": resources["auxiliary_cpu_usec"] / 1e6,
        "resource_snapshot_sha256": costs_pin,
        "resource_snapshot_utc": resources["as_of_utc"],
        "resource_scope": resources["scope"],
    })
    # The offline writer can still flush its last records after Run.finish() returns.
    wandb.teardown()
    files = sorted(directory.rglob(f"run-{sink.reference['id']}.wandb"))
    if len(files) != 1:
        raise ValueError("Expected one finished offline W&B run file")
    return save_json(directory / "reference.json", {**sink.reference, "offline_file": pin(files[0]),
                                                    "cost_snapshot": costs_ref})


def costs(run, frozen, operations):
    ids = {p.stem for p in (run/"invocations").glob("*.json")}
    services = {}
    cpu_ns = 0
    for path in sorted((run/"accounting").glob("service-*.json")):
        receipt = json.loads(path.read_text())
        invocation = receipt["system"]["InvocationID"]
        if invocation in services or receipt["system"]["MainPID"] != "0" or receipt["freeze_sha256"] != file_hash(run/"freeze.json"):
            raise ValueError("Production accounting duplicated or names another service")
        services[invocation] = pin(path)
        cpu_ns += receipt["cpu_usage_nsec"]
    if not ids or services.keys() != ids:
        raise ValueError("Capture the final systemd CPU counter of every production invocation")
    aux = []
    aux_us = 0
    for path in sorted(operations.glob("*/receipt.json")):
        record = json.loads(path.read_text())
        if (record["affinity"] != [0, 1, 2, 6, 7, 8] or record["gpu_seconds"] != 0
                or record["cpu_usage_usec"] < 0 or not record["unit"].startswith("kenggo-kyu-aux-")):
            raise ValueError("Auxiliary receipt differs from the approved hardware")
        aux_us += record["cpu_usage_usec"]
        aux.append({"receipt": pin(path), "status": record["returncode"], "cpu_usage_usec": record["cpu_usage_usec"]})
    pending = [p.parent.name for p in operations.glob("*/stdout.log") if not (p.parent/"receipt.json").is_file()]
    if pending:
        raise ValueError(f"Auxiliary measurements still outstanding: {pending}")
    timestamp = datetime.now(timezone.utc)
    elapsed = (timestamp - datetime.fromisoformat(frozen["start_utc"])).total_seconds()
    cfg = read(frozen["config"])
    return {"schema": "kyu_calibration_resources_v1", "freeze": pin(run / "freeze.json"),
            "cpu_seconds": (cpu_ns + 1000*aux_us)/1e9,
            "cpu_nsec_total": cpu_ns + 1000*aux_us, "production_cpu_nsec": cpu_ns, "auxiliary_cpu_usec": aux_us,
            "gpu_seconds": 0, "elapsed_seconds": elapsed, "as_of_utc": timestamp.isoformat(),
            "allowed_cpus": cfg["preflight_cpus"], "output_limit_bytes": cfg["output_guard_bytes"],
            "run_file_bytes_at_snapshot": sum(p.stat().st_size for p in run.rglob("*") if p.is_file()),
            "within_wall_window_at_snapshot": timestamp <= datetime.fromisoformat(frozen["deadline_utc"]),
            "start_utc": frozen["start_utc"], "deadline_utc": frozen["deadline_utc"], "services": services,
            "auxiliary": aux, "scope": "Linux cgroup CPU for production and the listed measured auxiliary jobs. "
                    "Routine editing, remote model review and unmetered inspection are outside the CPU total."}


def delivery_manifest(run, frozen, summary_file, summary_pin, costs_file, costs_pin, publication, tracking_ref, checks, output):
    summary = read_json(summary_file, summary_pin)
    resources = read_json(costs_file, costs_pin)
    if summary["freeze"]["sha256"] != file_hash(run/"freeze.json"):
        raise ValueError("Summary refers to another run")
    index_path, = [path for path in publication if path.name.endswith(".manifest.json")]
    index = json.loads(index_path.read_text())
    if Path(index["intended_release_manifest"]).resolve() != output or index["summary"]["sha256"] != summary_pin:
        raise ValueError("The published pages must link to this release and use this summary")
    source_paths = subprocess.check_output(["git","diff","--name-only",BASE,"--","src","tools","plan","configs","tests"],
                                           cwd=REPO, text=True).splitlines()
    if not source_paths:
        raise ValueError("The complete implementation must be visible for review")
    def cell_values(cell):
        return {k: cell[k] for k in ("pairs","counts","score_bounds","interval","coverage","eligible","worst_distance")}
    return {"schema": "e4_kyu_calibration_results_v1", "bead": "kenggo-0nb.5", "review_base": BASE,
            "production_source": frozen["source"], "inputs": pin(REPO/"manifests/e4_kyu_calibration_inputs_v1.json"),
            "files": [pin(REPO/p) for p in source_paths], "summary": pin(summary_file), "selection": pin(run/"selection.json"),
            "stages": [pin(run/f"{phase}-closed.json") for phase in ("screen","confirmation")],
            "stop": pin(run/"production-stop.json"), "results": {
                    phase: {r:{a:cell_values(c) for a,c in arms.items()} for r,arms in summary[phase].items()}
                    for phase in ("screen","confirmation")},
            "human_evidence": {r: s["result"] for r,s in summary["human"].items()},
            "verdicts": summary["verdicts"], "selected": summary["selection"]["selected"],
            "resources": {**resources,"file":pin(costs_file)}, "publication": {p.name:pin(p) for p in publication},
            "tracking": {**json.loads(tracking_ref.read_text()), "file":pin(tracking_ref)},
            "checks": [pin(p) for p in checks]}


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("mode", choices=("inputs","analyze","tracking","costs","manifest"))
    cmd.add_argument("run", type=Path)
    cmd.add_argument("output", type=Path)
    cmd.add_argument("--freeze-sha256", required=True)
    cmd.add_argument("--summary", type=Path)
    cmd.add_argument("--summary-sha256")
    cmd.add_argument("--operations", type=Path)
    cmd.add_argument("--costs", type=Path)
    cmd.add_argument("--costs-sha256")
    cmd.add_argument("--tracking", type=Path)
    cmd.add_argument("--publication", nargs="+", type=Path)
    cmd.add_argument("--checks", nargs="+", type=Path)
    a = cmd.parse_args()
    run, target = a.run.resolve(), a.output.resolve()
    frozen = read_json(run/"freeze.json", a.freeze_sha256)
    if a.mode=="inputs":
        result=summary_inputs(run,a.freeze_sha256)
    elif a.mode=="analyze":
        result=final_summary(run,a.freeze_sha256)
    elif a.mode=="tracking":
        if not a.costs or not a.costs_sha256:
            cmd.error("Tracking requires --costs and --costs-sha256")
        print(tracking(run, read_json(a.summary, a.summary_sha256), a.summary_sha256, target, a.costs, a.costs_sha256))
        return
    elif a.mode=="costs":
        result=costs(run,frozen,a.operations)
    else:
        result = delivery_manifest(run, frozen, a.summary, a.summary_sha256, a.costs, a.costs_sha256,
                                   a.publication, a.tracking, a.checks, target)
    target.parent.mkdir(parents=True,exist_ok=True)
    print(save_json(target,result))


if __name__=="__main__":
    main()
