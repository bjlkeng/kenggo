"""Build the offline comparison from fixed checkpoints and game scores."""

import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from kenggo.learning_review import insert
from tools import persona_individual as prior
from tools import persona_full as full
from tools import persona_full_eval as scoring
from tools.persona_full_data import sha, ROOT, CACHE
from tools import persona_scratch as trial
from tools import persona_scratch_eval as compare
from tools.persona_policy import file_hash
from tools.persona_review import PRIOR, PRIOR_HASH
from tools.persona_scratch import OUT, load

TEMPLATE = Path(__file__).with_suffix(".html")


def verify():
    prior.verify()
    fit, adapted = load("fit.json"), load("adapt.json")
    if trial.pins() != fit["inputs"] or adapted["fit"] != file_hash(OUT / "fit.json"):
        raise ValueError("Changed training evidence")
    if file_hash(compare.__file__) != adapted["program"]:
        raise ValueError("Changed comparison")
    for name, curve in fit["curves"].items():
        for row in curve:
            path = OUT / f"{name}-{row['epoch']}.pt"
            if file_hash(path) != row["sha256"]:
                raise ValueError("Changed checkpoint")
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["metrics"] != {k: v for k, v in row.items() if k != "sha256"}:
                raise ValueError("Changed checkpoint measurements")
    for name, spec in adapted["records"].items():
        if file_hash(OUT / (name + "-vectors.pt")) != spec["sha256"]:
            raise ValueError("Changed profiles")
    results = load("results.json")
    for cohort in ("new", "known"):
        if results[cohort] != compare.summarize(load(cohort + ".json")):
            raise ValueError("Changed results")
    if file_hash(PRIOR) != PRIOR_HASH:
        raise ValueError("Changed model history")
    return fit, adapted, results


def evidence():
    fit, adapted, results = verify()
    ledger = [json.loads(line) for line in (OUT / "ledger.jsonl").read_text().splitlines()]
    costs = {}
    for path in sorted(OUT.glob("*.time")):
        fields = dict(t.split("=") for t in path.read_text().split() if "=" in t)
        costs[path.stem] = {k: float(fields[k]) for k in ("elapsed", "user", "system", "exit")}
    seconds = sum(c["elapsed"] for c in costs.values())
    if seconds > 600 or not {"fit", "adapt", "evaluate"}.issubset(costs):
        raise ValueError("Check the measured reservations")
    for row in load("refit/curves.json")["epochs"]:
        state = torch.load(OUT / "refit" / f"epoch-{row['epoch']}.pt", map_location="cpu", weights_only=True)
        if state["metrics"] != row:
            raise ValueError("Changed adapter checkpoint")
    for cohort, group in results.items():
        raw = load(cohort + ".json")
        counts = np.array([r["moves"] for r in raw]).reshape(60, 10)
        keep = counts >= 20
        group["short"] = {}
        for kind in compare.METHODS:
            diffs = np.array([r["scores"][kind + "_default"][0] -
                              r["scores"][kind + "_correct40"][0] for r in raw]).reshape(60, 10)
            group["short"][kind] = dict(removed=int((~keep).sum()),
                  filtered=float(((diffs*keep).sum(1)/keep.sum(1)).mean()),
                  median=float(np.median(diffs.mean(1))))
    return dict(results=results, curves=fit["curves"], adaptation=adapted["records"],
                shared=trial.source.load("curves.json"), earlier_steps=prior.load("adaptation.json"),
                refit=load("refit/curves.json"), prior=prior.load("curves.json"),
                example=load("example.json"), openings=load("openings.json"),
                original=prior.load("openings.json"), history=prior.load("results.json"),
                ledger=ledger, costs=costs, seconds=seconds)


def over_seeds(values):
    a = np.asarray(values, dtype=np.float64)
    if a.shape != (3, 12, 5, 10) or not np.isfinite(a).all():
        raise ValueError("Expected three complete paired sets")
    means = a.mean((1, 2, 3))
    radius = 4.30265272975 * means.std(ddof=1) / np.sqrt(3)
    common = trial.paired(a.mean((0, 3)))
    return dict(**common, seeds=means.tolist(), seed_ci=[means.mean()-radius, means.mean()+radius])


def aggregate(games, metrics):
    counts = np.array([r["moves"] for r in games[0]]).reshape(12, 5, 10)
    keep = counts >= 20
    if not keep.any(2).all():
        raise ValueError("Empty short-game sensitivity sample")
    for sample in games[1:]:
        if [[r[key] for key in ("rank", "player", "game", "moves")] for r in sample] != [
                [r[key] for key in ("rank", "player", "game", "moves")] for r in games[0]]:
            raise ValueError("Later games differ by seed")
    values, means, phases = {}, {}, {}
    for key in metrics[0]["metrics"]:
        raw = np.array([[r["scores"][key] for r in sample] for sample in games])
        loss = values[key] = raw[..., 0].reshape(3, 12, 5, 10)
        if not np.allclose([m["metrics"][key]["nll"] for m in metrics], loss.mean((1, 2, 3)), atol=1e-10):
            raise ValueError("Loss by seed changed")
        means[key] = dict(nll=loss.mean(), top1=raw[..., 1].mean(),
                          pooled=np.average(loss.mean(0), weights=counts),
                          ranks=loss.mean((0, 2, 3)).tolist())
        if key in metrics[0]["phases"]:
            phases[key] = np.mean([[p["nll"] for p in m["phases"][key]] for m in metrics], 0).tolist()
    pairs, sensitivity = {}, {}
    for kind in compare.METHODS:
        correct = values[kind + "_correct40"]
        controls = list(metrics[0]["pairs"][kind])
        for other in compare.METHODS:
            name = other + "_correct40"
            if other != kind and name not in controls:
                controls.append(name)
        pairs[kind] = {k: over_seeds(values[k] - correct) for k in controls}
        diffs = (values[kind + "_default"] - correct).mean(0)
        sensitivity[kind] = dict(removed=int((~keep).sum()), filtered=((diffs*keep).sum(2)/keep.sum(2)).mean(),
                                 median=float(np.median(diffs.mean(2))))
    return dict(metrics=means, pairs=pairs, phases=phases, short=sensitivity, moves=int(counts.sum()))


def training(seed, kind):
    folder = ROOT / str(seed) / kind
    series = []
    for n in range(full.ROUNDS+1):
        record = scoring.load(folder / f"round-{n:02}.json")
        path = folder / f"round-{n:02}.pt"
        if sha(path) != record["sha256"] or record["sources"] != full.sources():
            raise ValueError("Mismatched model, source or dataset")
        item = torch.load(path, map_location="cpu", weights_only=True)
        info = item["info"]
        if (any(record[k] != v for k, v in info.items()) or (info["seed"], info["kind"], info["round"])
                != (seed, kind, n) or any("value" in k for k in item["model"])):
            raise ValueError("Checkpoint does not match the saved learning measurements")
        series.append(info)
    if [sum(r["online"][j]["positions"] for r in series[1:]) for j in (0, 1)] != [12000768, 658500]:
        raise ValueError("Inconsistent training amounts")
    return series


def check_starts(seed):
    left = {}
    for kind in full.KINDS:
        path = ROOT / str(seed) / kind / "round-00.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["optimizer"]["state"] or any(not torch.equal(v, state["model"][k]) for k, v in left.items()):
            raise ValueError("Initial weights or optimizer states differ across arms")
        left.update(state["model"])


def full_results():
    runs = []
    per_game = {"new": [], "known": []}
    for seed in full.SEEDS:
        scoring.check_complete(seed)
        check_starts(seed)
        directory = ROOT / str(seed) / "later"
        trained = {k: training(seed, k) for k in full.KINDS}
        for n in range(1, full.ROUNDS + 1):
            for source in range(2):
                stats = [trained[k][n]["online"][source] for k in full.KINDS]
                if (len({(r["positions"], r["hidden_clocks"]) for r in stats}) != 1 or
                        stats[1]["visible_codes"] != stats[2]["visible_codes"]):
                    raise ValueError("Training masks or batch counts changed between arms")
        reports = scoring.load(directory / "results.json")
        for group in per_game:
            rows = scoring.load(directory / (group + ".json"))
            if compare.summarize(rows) != reports[group]:
                raise ValueError("Changed scores")
            per_game[group].append(rows)
        history = {k: scoring.load(directory / (k + ".json"))["curves"] for k in compare.METHODS}
        runs.append(dict(seed=seed, curves=trained, scores=reports, adaptation=history,
                         opens=scoring.load(directory / "openings.json"), example=scoring.load(directory / "example.json"),
                         refit=scoring.load(directory / "refit/curves.json")))
    results = {g: aggregate(rows, [r["scores"][g] for r in runs]) for g, rows in per_game.items()}
    return dict(runs=runs, results=results)


def costs():
    def records(name):
        return [json.loads(line) for line in (ROOT / name).read_text().splitlines()]
    training, evaluation = records("training-costs.jsonl"), records("scoring-total.jsonl")
    timings = records("evaluation-costs.jsonl")
    for seed in full.SEEDS:
        for stage in ("input new 40", "output new 40"):
            if sum(row["seed"] == seed and row["phase"] == stage and row["completed"] for row in timings) != 1:
                raise ValueError("Missing or repeated measurement of profile fitting")
    if (not training[-1]["completed"] or training[-1]["probe"] or not evaluation[-1]["completed"]
            or any(row["at"] > full.DEADLINE or not set(row["affinity"]) <= set(range(10))
                   for row in training + evaluation)):
        raise ValueError("Check completion, CPU affinity and wall budget")
    return dict(training=training, evaluation=evaluation, timings=timings,
                checks={p.stem: p.read_text().strip().splitlines()[-1] for p in ROOT.glob("*.time") if p.stat().st_size})


def build(output=ROOT / "review.html"):
    manifest = output.with_suffix(".manifest.json")
    if output.exists() or manifest.exists():
        raise FileExistsError("Use a new destination for a new report")
    data = dict(short=evidence(), full=full_results(), costs=costs())
    html = TEMPLATE.read_text()
    raw = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    earlier = json.loads(re.search(r'id="learning-data" type="application/json">(.*?)</script>',
                                   PRIOR.read_text(), re.S)[1])
    if html.count("__EXPERIMENT_DATA__") != 1:
        raise ValueError("Missing experiment data marker")
    page = insert(html.replace("__EXPERIMENT_DATA__", raw), earlier)
    files = [Path(__file__), TEMPLATE, Path(compare.__file__), PRIOR, Path("tools/learning_review.html"),
             Path("src/kenggo/learning_review.py"), Path("tests/test_persona_scratch.py"),
             trial.source.OUT / "curves.json", prior.OUT / "adaptation.json",
             *[prior.OUT / n for n in ("curves.json", "openings.json", "results.json", "profiles.json",
                                      "embeddings.pt")],
             *[OUT / n for n in ("fit.json", "adapt.json", "results.json", "known.json", "new.json",
                                 "example.json", "openings.json", "ledger.jsonl", "refit/curves.json")],
             *OUT.glob("*.time"), *OUT.rglob("*.pt"), Path("tests/test_persona_full.py"),
             Path("plan/e3_persona_input_v1.md"), CACHE / "manifest.json",
             *ROOT.glob("*.jsonl"), *ROOT.glob("*.time"), *ROOT.glob("*.service"), *ROOT.glob("*.receipt"),
             *ROOT.glob("score_after_training*.py"),
             *ROOT.glob("*/*/round-*.json"), *ROOT.glob("*/later/complete.json")]
    hashes = {str(p.resolve().relative_to(Path.cwd())): file_hash(p) for p in files}
    with output.open("x") as f:
        f.write(page)
    with manifest.open("x") as f:
        json.dump(dict(sha256=file_hash(output), base=trial.BASE, inputs=hashes,
                       training=load("fit.json")["inputs"], full=scoring.sources(), costs=data["costs"]), f, indent=2)
    print(output, file_hash(output))


if __name__ == "__main__":
    os.umask(0o077)
    build()
