"""Full-batch embedding adaptation and matched historical scoring on frozen policies."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from kenggo.continuation_data import read
from tools import persona_full as fit
from tools import persona_scratch as data
from tools import persona_scratch_eval as study
from tools import persona_individual as prior
from tools.persona_full_data import ROOT, sha, save
from tools.persona_scratch import DEVICE, take

BATCH = 256


def load(path):
    return json.loads(path.read_text())


def final_policy(seed, kind):
    path = ROOT / str(seed) / kind / f"round-{fit.ROUNDS:02}.pt"
    receipt = load(path.with_suffix(".json"))
    if (receipt["sources"] != fit.sources() or sha(path) != receipt["sha256"]
            or (receipt["kind"], receipt["seed"], receipt["round"]) != (kind, seed, fit.ROUNDS)):
        raise ValueError("Changed final network or inputs")
    model = fit.make_model(kind, seed)
    state = torch.load(path, weights_only=True, map_location=DEVICE)
    model.load_state_dict(state["model"])
    return model.eval().requires_grad_(False)


@contextmanager
def charge(seed, phase):
    fit.bounds()
    torch.cuda.synchronize()
    start, cpu = time.monotonic(), time.process_time()
    ok = False
    try:
        yield
        torch.cuda.synchronize()
        ok = True
    finally:
        fit.log("evaluation-costs.jsonl", dict(seed=seed, phase=phase, completed=ok,
            seconds=time.monotonic()-start, cpu=time.process_time()-cpu, at=time.time(),
            device=torch.cuda.get_device_name(), peak=torch.cuda.max_memory_allocated()))


def profile_set(x, new, limit):
    idx = torch.where(((x["player"] % 10 >= 5) == new) & (x["game"] < limit))[0]
    profile = x["local"][idx]
    sizes = torch.bincount(profile, minlength=60)
    if len(sizes) != 60 or not (sizes > 0).all():
        raise ValueError("Missing a history")
    return idx, sizes


@torch.no_grad()
def output_map(model, x, indices):
    """Cache the linear contribution of each code coordinate after the frozen trunk."""
    if model.kind != "output":
        raise ValueError("Only the point readout is linear in the embedding")
    maps, base = [], []
    for idx in indices.split(BATCH):
        batch = take(x, idx)
        logits, features = model(batch, return_map=True)
        point = features.flatten(2).transpose(1, 2) @ model.inject.weight
        plane = F.pad(point, (0, 0, 0, 1))
        if not maps:
            fixed = torch.linspace(-.2, .2, 8, device=DEVICE).expand(len(idx), 8)
            calculated = logits + (plane * fixed.unsqueeze(1)).sum(2)
            torch.testing.assert_close(calculated, model(batch, fixed), atol=5e-5, rtol=1e-5)
        maps.append(plane)
        base.append(logits)
    return torch.cat(maps), torch.cat(base)


def fit_embedding(model, x, new, limit):
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError("Freeze the policy before fitting profiles")
    indices, sizes = profile_set(x, new, limit)
    ids = x["local"][indices]
    y = x["target"][indices]
    weights = 1 / (60 * sizes[ids].float())
    z = torch.zeros(60, 8, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.Adam([z], lr=.06)
    history = []
    if model.kind == "output":
        plane, base = output_map(model, x, indices)
    for step in range(study.STEPS+1):
        fit.bounds()
        optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(step < study.STEPS):
            if model.kind == "output":
                logits = base + (plane * z[ids, None, :]).sum(2)
                loss = (F.cross_entropy(logits, y, reduction="none") * weights).sum()
                if step < study.STEPS:
                    loss.backward()
                measured = loss.detach()
            else:
                measured = torch.zeros((), device=DEVICE)
                for start in range(0, len(indices), BATCH):
                    sl = slice(start, start+BATCH)
                    logits = model(take(x, indices[sl]), z[ids[sl]])
                    loss = (F.cross_entropy(logits, y[sl], reduction="none") * weights[sl]).sum()
                    if step < study.STEPS:
                        loss.backward()
                    measured += loss.detach()
            history.append(float(measured))
            if step < study.STEPS:
                (.025 * z.square().mean()).backward()
                optimizer.step()
        if not np.isfinite(history[-1]):
            raise RuntimeError("Invalid history loss")
    return z.detach(), dict(moves=len(indices), loss=history)


def frozen(seed, directory, model, x):
    # The sealed readout trainer writes under prior.OUT. Only use a new, private folder.
    folder = directory / "refit"
    folder.mkdir()
    known = study.cache_features(model, x, False)
    previous = prior.OUT
    try:
        prior.OUT = folder
        torch.manual_seed(seed)
        readout, control = prior.train(known)
    finally:
        prior.OUT = previous
    left, a = prior.adapt(known, readout, (40,))
    del known
    right, b = prior.adapt(study.cache_features(model, x, True), readout, study.LIMITS)
    return dict(population=control.detach(), default=readout.default.detach(),
                projection=readout.projection.detach()), left, right, dict(known=a, new=b)


def adapt(seed, directory, kind, model, x):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    if kind == "refit":
        params, left, right, diagnostics = frozen(seed, directory, model, x)
    else:
        params, left, right = {}, {}, {}
        diagnostics = {"known": {}, "new": {}}
        for new, choices in ((False, left), (True, right)):
            for n in study.LIMITS if new else (40,):
                with charge(seed, f"{kind} {'new' if new else 'known'} {n}"):
                    choices[n], diag = fit_embedding(model, x, new, n)
                    diagnostics["new" if new else "known"][n] = diag
    if any(not torch.equal(before[k], v) for k, v in model.state_dict().items()):
        raise RuntimeError("Adaptation modified the backbone")
    params["codes"] = {}
    known = torch.arange(120, device=DEVICE) % 10 < 5
    for limit in study.LIMITS:
        z = torch.zeros(120, 8, device=DEVICE)
        if limit == 40:
            z[known] = left[40]
        z[~known] = right[limit]
        params["codes"][limit] = z
    path = directory / (kind + ".pt")
    with path.open("xb") as f:
        torch.save(params, f)
    save(path.with_suffix(".json"), dict(sha256=sha(path), curves=diagnostics))
    return params


@torch.no_grad()
def later(seed, directory, models, codes, norm):
    rows = data.read("evaluation")
    x = data.prepare(rows, norm)
    earlier = prior.load("games.json")
    results = {}
    for cohort in ("known", "new"):
        with charge(seed, "later " + cohort):
            select = np.flatnonzero((rows["player"] % 10 >= 5) == (cohort == "new"))
            scores = {}
            for idx in torch.as_tensor(select, device=DEVICE).split(BATCH):
                batch = take(x, idx)
                for key, logits in study.policies(models, codes, batch, cohort == "new"):
                    scores.setdefault(key, []).append(data.score(logits, batch))
            arrays = {k: torch.cat(v).double().cpu().numpy() for k, v in scores.items()}
            games = study.game_scores(rows, arrays, select, earlier[cohort])
            results[cohort] = study.summarize(games)
            save(directory / (cohort + ".json"), games)
    with charge(seed, "examples"):
        save(directory / "openings.json", study.openings(models, codes, norm))
        save(directory / "example.json", study.example(models, codes, norm))
    return results


def sources():
    files = [Path(__file__), Path(study.__file__), prior.OUT / "games.json", prior.OUT / "openings.json",
             prior.OUT / "embeddings.pt", prior.OUT / "profiles.json"]
    return {**fit.sources(), **{str(p.resolve().relative_to(Path.cwd())): sha(p) for p in files}}


def run_seed(seed, norm):
    root = ROOT / str(seed)
    directory = root / "later"
    if (directory / "complete.json").exists():
        check_complete(seed)
        return
    directory.mkdir()
    pins = sources()
    save(directory / "protocol.json", dict(seed=seed, inputs=pins))
    models = {k: final_policy(seed, k) for k in fit.KINDS}
    x = data.prepare(data.read("history"), norm)
    codes = {}
    for kind in study.METHODS:
        model = models["population" if kind == "refit" else kind]
        if kind == "refit":
            with charge(seed, "frozen readout and adaptation"):
                codes[kind] = adapt(seed, directory, kind, model, x)
        else:
            codes[kind] = adapt(seed, directory, kind, model, x)
    del x
    results = later(seed, directory, models, codes, norm)
    if sources() != pins:
        raise ValueError("Changed scoring inputs")
    save(directory / "results.json", results)
    files = {str(p.relative_to(directory)): sha(p) for p in directory.rglob("*") if p.is_file()}
    save(directory / "complete.json", dict(files=files, inputs=pins, seed=seed, at=time.time()))


def check_complete(seed):
    directory = ROOT / str(seed) / "later"
    record = load(directory / "complete.json")
    if (record["seed"] != seed or record["inputs"] != sources()
            or any(sha(directory / key) != value for key, value in record["files"].items())):
        raise ValueError("Changed full-study records")


def run():
    began, cpu = time.monotonic(), time.process_time()
    fit.setup()
    ok = False
    try:
        if data.file_hash(prior.OUT / "games.json") != data.RECORD:
            raise ValueError("Changed prior scores")
        norm = read(fit.read_cache()["normalizer"])
        for seed in fit.SEEDS:
            run_seed(seed, norm)
        ok = True
    finally:
        fit.log("scoring-total.jsonl", dict(completed=ok, elapsed=time.monotonic()-began,
            cpu=time.process_time()-cpu, device=torch.cuda.get_device_name(),
            affinity=sorted(os.sched_getaffinity(0)), at=time.time()))


if __name__ == "__main__":
    os.umask(0o077)
    run()
