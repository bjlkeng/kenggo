"""Authorized anonymous KGS pilot. Production identity flags and the earlier run stay read-only."""

from collections import defaultdict
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools import persona_data as source
from tools.persona_policy import (BATCH, CHECKPOINT, DEVICE, EPOCHS, WIDTH, Readout, backbone,
                                  blocks, file_hash, monitor, player_id, policy, read_player, shifted)
from tools.persona_score import summarize, verify as verify_source

OUT = Path("runs/e3-anonymous-pilot-2026-12-23")
COUNTS = (5, 10, 20, 40)
PINS = {
    "freeze.json": "5eb00948917cf5d57b6e1064552e7b8ea9a2f911529a1682ead68df6c0113ffa",
    "evaluation.json": "c6037bb536a03db07d15731c1b0a391e79934c419d5588c10a8f17204fc8da19",
    "signal.json": "a2a9f3bdb4726219f4c6bba1e2589a6050366ae7e092e9680b531d4911bd2edd",
    "games.json": "c5cd3060323a41214265d01350c465f7c5dac938eb2b666f7988a3dfe2334661",
    "results.json": "37ef40df392081f4b1f0ff0fc25b505890dc554ae11d387038e138563b506e11",
}


def save(name, value):
    with (OUT / name).open("x") as file:
        json.dump(value, file, indent=2, allow_nan=False)


def load(name):
    return json.loads((OUT / name).read_text())


def check_inputs():
    for name, expected in PINS.items():
        if file_hash(source.OUT / name) != expected:
            raise ValueError(f"Changed predecessor {name}")
    verify_source()
    history = source.load("history.json")
    evaluation = source.load("evaluation.json")
    for i, games in source.roster():
        for spec, part in ((history, games[:40]), (evaluation, games[40:])):
            expected = [(g["sgf_sha256"], g["color"], g["date"]) for g in part]
            if [(g["hash"], g["color"], g["date"]) for g in spec["games"][i]] != expected:
                raise ValueError("Observation order differs from the pinned archive")


@contextmanager
def timed(stage):
    torch.cuda.synchronize()
    start = time.monotonic()
    complete = False
    try:
        yield
        complete = True
    finally:
        torch.cuda.synchronize()
        record = dict(stage=stage, seconds=time.monotonic()-start, completed=complete,
                      gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                      peak_bytes=torch.cuda.max_memory_allocated())
        with (OUT / "costs.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        print(record, flush=True)


def bank(model, normalizer, adapted):
    pins = source.load("history.json")["pins"]
    size = 60 * 40 * 32
    x = torch.empty((size, 362, WIDTH), dtype=torch.float16, device=DEVICE)
    base = torch.empty((size, 362), device=DEVICE)
    who, game, target = torch.empty((3, size), device=DEVICE, dtype=torch.long)
    offset = 0
    for i in range(60):
        data = read_player("history", player_id(i, adapted), pins)
        counts = np.bincount(data["game"])
        if counts.shape != (40,) or not (counts > 0).all() or counts.max() > 32:
            raise ValueError("Incomplete profile")
        for points, logits, labels, part in blocks(model, normalizer, data):
            sl = slice(offset, offset + len(labels))
            x[sl] = points
            base[sl] = logits
            target[sl] = labels
            game[sl] = torch.from_numpy(data["game"][part]).to(DEVICE)
            who[sl] = i
            offset += len(labels)
    return tuple(t[:offset] for t in (x, base, who, game, target))


def train(rows):
    x, base, who, game, target = rows
    readout = Readout()
    extra = .15 * torch.randn(50, 8, device=DEVICE)
    readout.codes = nn.Parameter(torch.cat((readout.codes.detach(), extra)))
    control = nn.Parameter(torch.zeros(WIDTH, device=DEVICE))
    optimizer = torch.optim.AdamW([
        dict(params=[readout.default, control], lr=.00055),
        dict(params=[readout.projection], lr=.00045),
        dict(params=[readout.codes], lr=.025),
    ], weight_decay=.1)
    fit = torch.where(game < 35)[0]
    dev = torch.where(game >= 35)[0]
    views = x, base, target, torch.arange(len(game), device=DEVICE), who, game < 35
    curves = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            for idx in fit[torch.randperm(len(fit), device=DEVICE)].split(BATCH):
                optimizer.zero_grad(set_to_none=True)
                features = x[idx].float()
                y = target[idx]
                player = policy(features, base[idx], readout(who[idx], drop=True))
                pop = policy(features, base[idx], control.expand(len(idx), -1))
                loss = (F.cross_entropy(player, y) + F.cross_entropy(pop, y)
                        + .005 * readout.codes.square().mean() + .5 * readout.projection.square().mean())
                loss.backward()
                optimizer.step()
        result = dict(epoch=epoch, train=monitor(views, fit, readout, control),
                      validation=monitor(views, dev, readout, control))
        curves.append(result)
        print(epoch, result["validation"], flush=True)
        torch.save(dict(adapter=readout.state_dict(), control=control.detach(), metrics=result),
                   OUT / f"epoch-{epoch}.pt")
    save("curves.json", dict(fit=len(fit), dev=len(dev), epochs=curves))
    return readout.requires_grad_(False), control.detach()


def adapt(rows, readout, counts):
    x, base, who, game, target = rows
    if any(p.requires_grad for p in readout.parameters()):
        raise ValueError("Freeze all shared weights before adaptation")
    with torch.no_grad():
        weights = torch.cat([readout.default[None], readout.projection])
        values = torch.cat([points.float() @ weights.T for points in x.split(BATCH)])
        values[:, :, 0] += base
    profiles, diagnostics = {}, {}
    for limit in counts:
        take = game < limit
        a = values[take]
        user, y = who[take], target[take]
        sizes = torch.bincount(user, minlength=60)
        if not (sizes > 0).all():
            raise ValueError("Missing adaptation history")
        z = nn.Parameter(torch.zeros(60, 8, device=DEVICE))
        optimizer = torch.optim.Adam([z], lr=.06)
        trace = []
        for step in range(51):
            logits = a[:, :, 0] + (a[:, :, 1:] * z[user, None, :]).sum(-1)
            ce = F.cross_entropy(logits, y, reduction="none")
            average = (torch.zeros(60, device=DEVICE).scatter_add_(0, user, ce) / sizes).mean()
            trace.append(average.detach())
            if step < 50:
                optimizer.zero_grad(set_to_none=True)
                loss = average + .025 * z.square().mean()
                loss.backward()
                optimizer.step()
        diagnostics[limit] = dict(moves=len(user), loss=torch.stack(trace).tolist())
        profiles[limit] = z.detach()
    return profiles, diagnostics


def pins():
    return dict(source=PINS, seed=source.SEED, checkpoint=CHECKPOINT, archive=source.PIN,
                program=file_hash(__file__), final=file_hash(OUT / f"epoch-{EPOCHS}.pt"),
                curves=file_hash(OUT / "curves.json"))


def fit(model, normalizer):
    with timed("known features"):
        rows = bank(model, normalizer, False)
    with timed("joint fit and population control"):
        readout, control = train(rows)
    save("shared.json", pins())
    with timed("known refinement"):
        known, known_diag = adapt(rows, readout, (40,))
    del rows
    with timed("new features"):
        rows = bank(model, normalizer, True)
    with timed("new adaptation"):
        new, new_diag = adapt(rows, readout, COUNTS)
    if pins() != load("shared.json"):
        raise ValueError("Changed shared fit")
    save("adaptation.json", dict(known=known_diag, new=new_diag))
    torch.save(dict(known=known, new=new), OUT / "embeddings.pt")
    profiles = {}
    for adapted, choices in [(False, known), (True, new)]:
        for count, matrix in choices.items():
            weights = readout.default + matrix @ readout.projection
            for i, vector in enumerate(weights.tolist()):
                profiles.setdefault(str(player_id(i, adapted)), {})[str(count)] = vector
    save("profiles.json", dict(default=readout.default.tolist(), population=control.tolist(), players=profiles))
    save("freeze.json", {k: file_hash(OUT / k) for k in
                         ("shared.json", "embeddings.pt", "profiles.json", "adaptation.json")})


def verify():
    check_inputs()
    frozen = load("freeze.json")
    if pins() != load("shared.json") or any(frozen[k] != file_hash(OUT / k) for k in
            ("shared.json", "embeddings.pt", "profiles.json", "adaptation.json")):
        raise ValueError("Changed fit or vectors")


def weights(profiles, index):
    players = profiles["players"]
    result = {"population": profiles["population"], "default": profiles["default"]}
    for count in (("40",) if index % 10 < 5 else ("40", "5", "10", "20")):
        suffix = "" if count == "40" else count
        result["shuffled" + suffix] = players[str(shifted(index))][count]
        result["correct" + suffix] = players[str(index)][count]
    return result

@torch.no_grad()
def evaluate(model, normalizer):
    verify()
    spec = source.load("evaluation.json")
    previous = source.load("games.json")
    profiles = load("profiles.json")
    cohorts = {"known": [], "new": []}
    cells = defaultdict(list)
    for i in range(120):
        cohort = "known" if i % 10 < 5 else "new"
        prior = previous["reference" if cohort == "known" else "heldout"]
        rank = f"{12-i//10}k"
        data = read_player("evaluation", i, spec["pins"])
        mapping = weights(profiles, i)
        names = ["base", *mapping]
        vectors = torch.tensor(list(mapping.values()), device=DEVICE)
        scores = []
        for x, base, y, _ in blocks(model, normalizer, data):
            variants = [base] + [policy(x, base, w.expand(len(y), -1)) for w in vectors]
            if any(not torch.equal(torch.isfinite(v), torch.isfinite(base)) for v in variants):
                raise ValueError("Nonfinite legal policy")
            scores.append(torch.stack([torch.stack((F.cross_entropy(v, y, reduction="none"),
                                                    (v.argmax(1) == y).float()), 1) for v in variants], 1))
        scores = torch.cat(scores).double().cpu().numpy()
        phase = np.digitize(data["scalars"][:, 5], [60, 180])
        for j, meta in enumerate(spec["games"][i]):
            take = data["game"] == j
            if int(take.sum()) != meta["moves"] or not take.any():
                raise ValueError("Incomplete game")
            metrics = dict(zip(names, scores[take].mean(0).tolist()))
            match = dict(player=i, game=j, rank=rank, moves=int(take.sum()))
            old = prior[len(cohorts[cohort])]
            if any(old[k] != v for k, v in match.items()) or not np.allclose(
                    metrics["base"], old["metrics"]["base"], atol=1e-6, rtol=0):
                raise ValueError("Mismatched earlier comparison")
            metrics["shared_style"] = old["metrics"]["correct"]
            cohorts[cohort].append(dict(**match, metrics=metrics))
            for k in range(3):
                subset = take & (phase == k)
                if subset.any():
                    key = (cohort, rank, meta["opponent_rank"], meta["main"], meta["overtime"], k)
                    cells[key].append((i, int(subset.sum()), scores[subset, :5].mean(0)))
        if i % 10 == 9:
            print(rank, "complete", flush=True)
    save("cells.json", [dict(key=k, sides=len(v), players=len({row[0] for row in v}),
                             moves=sum(row[1] for row in v), insufficient=True,
                             metrics=dict(zip(names[:5], np.mean([row[2] for row in v], axis=0).tolist())))
                        for k, v in cells.items()])
    save("games.json", cohorts)
    summary = {cohort: summarize(rows) for cohort, rows in cohorts.items()}
    save("results.json", summary)
    for cohort, row in summary.items():
        print(cohort, row["moves"], row["gains"])


if __name__ == "__main__":
    os.umask(0o077)
    stage = sys.argv[1]
    if stage == "fit":
        check_inputs()
        OUT.mkdir()
        with timed(stage):
            fit(*backbone())
    elif stage == "evaluate" and not (OUT / "results.json").exists():
        with timed(stage):
            evaluate(*backbone())
    else:
        raise ValueError("Expected fit or first evaluation")
