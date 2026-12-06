"""Independently reconcile the original self-play games and publish their resource receipts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from multiprocessing.util import Finalize
from pathlib import Path

from kyu_cross_rank_runtime import CPUS, create, fingerprint, now, read, remaining, unit_fields


def ref(path, root):
    path = path.resolve()
    return {"path":str(path.relative_to(root)), "sha256":fingerprint(path),"bytes":path.stat().st_size}


def index_blocks(run, slots, freeze_pin):
    allowed = {s["id"] for s in slots}
    proposed, signed = {}, {}
    for plan_path in sorted((run/"blocks").glob("*/plan.json")):
        plan = read(plan_path)
        ids = plan["slots"]
        if (plan["freeze_sha256"]!=freeze_pin or len(set(ids))!=len(ids) or not set(ids)<=allowed or
                read(run/"invocations"/(plan["invocation"]+".json"))["freeze_sha256"]!=freeze_pin):
            raise ValueError(f"Unexpected block plan at {plan_path}")
        for key in ids:
            proposed.setdefault(key,set()).add(plan["invocation"])
        done = plan_path.with_name("done.json")
        if done.exists():
            result = read(done)
            if any(result[k]!=v for k,v in plan.items()):
                raise ValueError("Saved block differs from the original plan")
            rows = result["execution"]["rows"]
            if [r["id"] for r in rows]!=ids:
                raise ValueError("Saved block changed the dispatched slot order")
            for r in rows:
                if r["id"] in signed:
                    raise ValueError("A scheduled game has more than one completed block receipt")
                signed[r["id"]] = r["receipt_sha256"]
    return proposed,signed


def init_replay():
    global checker
    from kyu_gpu_engine import gpu_referee
    checker = gpu_referee()
    Finalize(None,checker.close,exitpriority=10)


def reconcile(item):
    from kyu_cross_rank_game import verify_game
    run, freeze_pin, slot, invocations, signed = item
    key = slot["id"]
    folder = run/"games"/key
    result = {"id":key,"outcome":"U","verified":False,"reason":"not_started","plies":None,"sgf":None}
    if not folder.exists():
        return result
    if not invocations:
        raise ValueError("A game directory has no frozen block admission")
    receipt = folder/"receipt.json"
    if not receipt.is_file():
        result["reason"] = "attempted_without_final_receipt"
        return result
    try:
        actual = fingerprint(receipt)
        if signed and signed!=actual:
            raise ValueError("Original game receipt differs from the completed block hash")
        result["receipt_sha256"] = actual
        row = verify_game(run,slot,freeze_pin,actual,referee=checker)
        if row["invocation_id"] not in invocations:
            raise ValueError("Game invocation differs from its admitting block")
        result.update(outcome=row["result"] if row["verified"] else "U",verified=row["verified"],
                      reason=row["reason"],plies=row["plies"],pass_count=row["pass_count"],
                      worker_cpu_s=row["cpu_s"],worker_wall_s=row["wall_s"],invocation=row["invocation_id"])
        if row["verified"]:
            result.update(sgf=str((folder/"match.sgf").relative_to(run)),sgf_sha256=row["artifacts"]["match.sgf"])
    except (ValueError,KeyError,TypeError,OSError,RuntimeError) as e:
        result.update(reason="original_evidence_verification_failed",error=f"{type(e).__name__}: {e}")
    if checker.analysis is not None:
        raise RuntimeError("The offline verifier started a neural engine")
    return result


def verify(run, freeze_pin, output, sample):
    from kyu_cross_rank_schedule import load_schedule
    _, slots = load_schedule(run,freeze_pin)
    proposed,signed = index_blocks(run,slots,freeze_pin)
    if sample:
        selected = []
        for p in ("rank_only","rank_and_search"):
            available = [s for s in slots if s["panel"]==p and (run/"games"/s["id"]/"receipt.json").is_file()]
            selected.extend(available[:sample])
        if len(selected)!=2*sample:
            raise ValueError("Await the required first saved games from both panels")
    else:
        if unit_fields().get("MainPID")!="0" or not (run/"production-stop.json").is_file():
            raise RuntimeError("The final reconciliation requires stopped production")
        selected = slots
        unknown = {f.name for f in (run/"games").glob("*")}-set(proposed)
        if unknown:
            raise ValueError(f"Unscheduled game directories: {sorted(unknown)[:4]}")
    items = [(run,freeze_pin,s,proposed.get(s["id"],set()),signed.get(s["id"])) for s in selected]
    with ProcessPoolExecutor(max_workers=min(4,len(items)),mp_context=get_context("spawn"),initializer=init_replay) as pool:
        rows = list(pool.map(reconcile,items,chunksize=2))
    errors = [r["id"] for r in rows if "error" in r]
    create(output, {"schema":"kyu_cross_rank_verified_v1","freeze_sha256":freeze_pin,"utc":now().isoformat(),
                    "scope":"First saved slots per panel" if sample else "All frozen slots",
                    "verified":sum(r["verified"] for r in rows), "reconciliation_errors":errors,"slots":rows})
    print(f"{len(rows)} slots checked, {sum(r['verified'] for r in rows)} verified, {len(errors)} evidence errors, SHA256 {fingerprint(output)}")
    return int(bool(errors))


def resources(run, freeze_pin, output):
    frozen = read(run/"freeze.json",freeze_pin)
    if unit_fields().get("MainPID")!="0" or not (run/"production-stop.json").is_file():
        raise RuntimeError("Final accounting requires stopped production")
    services,aux = [],[]
    for inv in sorted((run/"invocations").glob("*.json")):
        path = run/"accounting"/("service-"+inv.name)
        row = read(path)
        if row["freeze_sha256"]!=freeze_pin or row["service"]["InvocationID"]!=inv.stem:
            raise ValueError("Cannot reconcile the production invocation")
        services.append({**ref(path,run),"cpu_ns":row["cpu_ns"],"gpu_reserved_seconds":row["gpu_reserved_seconds"]})
    if not services:
        raise ValueError("No production service was accounted")
    for operation in sorted((run/"operations").iterdir()):
        path = operation/"receipt.json"
        row = read(path)
        if (row["affinity"] != CPUS or row["unit"]!="kenggo-xrank-aux-"+operation.name+".service"
                or row["device"] not in ("cpu","gpu") or row["cpu_us"]<0):
            raise ValueError("Unexpected measured operation")
        aux.append({**ref(path,run),"name":operation.name,"cpu_us":row["cpu_us"],
                    "gpu_reserved_seconds":row["gpu_reserved_seconds"],"exit":row["exit"]})
    prod_cpu = sum(s["cpu_ns"] for s in services)/1e9
    aux_cpu = sum(s["cpu_us"] for s in aux)/1e6
    stamp = now()
    start = datetime.fromisoformat(frozen["start_utc"].replace("Z","+00:00"))
    create(output, {"schema":"kyu_cross_rank_costs_v1","freeze_sha256":freeze_pin,"as_of_utc":stamp.isoformat(),
                    "elapsed_seconds":(stamp-start).total_seconds(),"deadline_utc":frozen["deadline_utc"],
                    "within_window":remaining(frozen["deadline_utc"])>=0,"production_cpu_seconds":prod_cpu,
                    "auxiliary_cpu_seconds":aux_cpu,"cpu_seconds":prod_cpu+aux_cpu,"services":services,
                    "gpu_reserved_seconds":sum(s["gpu_reserved_seconds"] for s in services+aux),"auxiliary":aux,
                    "scope":"Systemd cgroup CPU for all production invocations and listed measured auxiliary operations. "
                            "GPU allocation is wall time of an invocation reserving the RTX 3090. Elapsed time starts "
                            "at the original allowance boundary. Routine host inspection, editing and remote review "
                            "are outside the local CPU counters. Receipts include failed operations."})
    print(fingerprint(output))


def publish_inputs(run,pin,output):
    from kyu_cross_rank_schedule import load_schedule
    frozen,slots = load_schedule(run,pin)
    create(output,{"schema":"kyu_cross_rank_input_release_v1","freeze":frozen,"freeze_sha256":pin,
                   "schedule":ref(run/"schedule.json",run),"scheduled_slots":len(slots),
                   "run_directory":run.name,"bead":"kenggo-0nb.8"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action",required=True)
    for name in ("verify","costs","inputs"):
        sub = subs.add_parser(name)
        sub.add_argument("run",type=Path)
        sub.add_argument("output",type=Path)
        sub.add_argument("--freeze-sha256",required=True)
        if name=="verify":
            sub.add_argument("--first-per-panel",type=int,default=0)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if a.action=="verify":
        if a.first_per_panel<0:
            p.error("First-per-panel must be nonnegative")
        return verify(a.run.resolve(),a.freeze_sha256,a.output,a.first_per_panel)
    (resources if a.action=="costs" else publish_inputs)(a.run.resolve(),a.freeze_sha256,a.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
