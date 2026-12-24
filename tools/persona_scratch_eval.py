"""Adapt only eight numbers per history and compare policies on the same later moves."""

import os
import sys

import numpy as np
import torch
from torch.nn import functional as F

from kenggo.encoding import Context, encode as encode_game
from kenggo.go import Game
from tools import persona_individual as prior
from tools.persona_policy import DEVICE, file_hash, geometry, policy
from tools import persona_scratch as trial
from tools.persona_scratch import BATCH, OUT, SEED, checkpoint, load, restore, save, score, take, timed

METHODS = ("input", "output", "refit")
LIMITS = (5, 10, 20, 40)
STEPS = 50


def adapt_codes(net, x, rows):
    if any(p.requires_grad for p in net.parameters()):
        raise ValueError("Freeze shared layers first")
    before = {k: v.clone() for k, v in net.state_dict().items()}
    codes, diagnostics = {}, {}
    for limit in LIMITS:
        samples = 2 * limit // 5
        ids = trial.sample_history(rows["player"], rows["game"], limit, STEPS * samples)
        if limit < 40:
            ids = ids[:, np.arange(120) % 10 >= 5]
        if (rows["game"][ids] >= limit).any():
            raise ValueError("Later move in embedding fit")
        draws = torch.as_tensor(ids.reshape(STEPS, -1), device=DEVICE)
        z = torch.zeros(120, 8, device=DEVICE, requires_grad=True)
        optimizer = torch.optim.Adam([z], lr=.06)
        trace = []
        for batch_ids in draws:
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for idx in batch_ids.split(BATCH):
                batch = take(x, idx)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = net(batch, z[batch["player"]])
                    loss = F.cross_entropy(logits, batch["target"], reduction="sum") / len(batch_ids)
                loss.backward()
                losses.append(loss.detach())
            trace.append(sum(losses))
            (.025 * z.square().sum() / (8 * ids.shape[1])).backward()
            optimizer.step()
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite embedding")
        codes[limit] = z.detach()
        diagnostics[limit] = dict(draws=int(ids.size), unique=int(np.unique(ids).size),
                                  online=torch.stack(trace).tolist())
    if any(not torch.equal(before[k], v) for k, v in net.state_dict().items()):
        raise ValueError("Shared weights changed during adaptation")
    return codes, diagnostics


def readout_features(net, batch):
    base, trunk = net(batch, return_map=True)
    history = dict(board=batch["board"], legal=batch["legal"], ply=batch["ply"],
                   history_actions=batch["previous"])
    features = F.pad(trunk.flatten(2).transpose(1, 2), (0, 0, 0, 1))
    return torch.cat((features, geometry(history, base)), dim=2), base


@torch.no_grad()
def cache_features(net, x, new):
    idx = torch.where((x["player"] % 10 >= 5) == new)[0]
    points = torch.empty(len(idx), 362, 144, dtype=torch.float16, device=DEVICE)
    base = torch.empty(len(idx), 362, device=DEVICE)
    for start in range(0, len(idx), BATCH):
        part = slice(start, start+BATCH)
        batch = take(x, idx[part])
        features, logits = readout_features(net, batch)
        points[part] = features
        base[part] = logits
    return points, base, x["local"][idx], x["game"][idx], x["target"][idx]


def frozen_refit(net, x):
    # Reuse the sealed procedure in this single-process run. Its writer takes a module path.
    path = OUT / "refit"
    path.mkdir()
    old = prior.OUT
    try:
        prior.OUT = path
        known = cache_features(net, x, False)
        torch.manual_seed(SEED)
        readout, control = prior.train(known)
    finally:
        prior.OUT = old
    known_codes, a = prior.adapt(known, readout, (40,))
    del known
    new_codes, b = prior.adapt(cache_features(net, x, True), readout, LIMITS)
    profiles = {}
    mask = torch.arange(120, device=DEVICE) % 10 < 5
    for limit in LIMITS:
        combined = torch.zeros((120, 8), device=DEVICE)
        if limit == 40:
            combined[mask] = known_codes[40]
        combined[~mask] = new_codes[limit]
        profiles[limit] = combined
    state = dict(codes=profiles, population=control.detach(), default=readout.default.detach(),
                 projection=readout.projection.detach())
    return state, dict(known=a, new=b)


def adapt():
    with timed("prepare adaptation"):
        rows = trial.read("history")
        x = trial.prepare(rows, load("fit.json")["normalizer"])
    records = {}
    for kind in METHODS:
        with timed("adapt " + kind):
            if kind == "refit":
                state, diag = frozen_refit(restore("population"), x)
            else:
                codes, diag = adapt_codes(restore(kind), x, rows)
                state = dict(codes=codes)
            name = f"{kind}-vectors.pt"
            records[kind] = dict(sha256=checkpoint(name, state), diagnostics=diag)
    save("adapt.json", dict(fit=file_hash(OUT / "fit.json"), program=file_hash(__file__), records=records))


def restore_all():
    spec = load("adapt.json")
    if spec["fit"] != file_hash(OUT / "fit.json") or spec["program"] != file_hash(__file__):
        raise ValueError("Changed comparison")
    models = {kind: restore(kind) for kind in trial.KINDS}
    vectors = {}
    for kind in METHODS:
        path = OUT / f"{kind}-vectors.pt"
        if spec["records"][kind]["sha256"] != file_hash(path):
            raise ValueError("Changed embeddings")
        vectors[kind] = torch.load(path, weights_only=True, map_location=DEVICE)
    return models, vectors


def policies(models, vectors, batch, short):
    i = batch["player"]
    j = trial.shifted(i)
    feat, base = readout_features(models["population"], batch)
    yield "population", base
    frozen = vectors["refit"]
    yield "extra", policy(feat, base, frozen["population"].expand(len(i), -1))
    for kind in METHODS:
        if kind == "refit":
            yield kind + "_default", policy(feat, base, frozen["default"].expand(len(i), -1))
        else:
            yield kind + "_default", models[kind](batch)
        for n in LIMITS if short else (40,):
            codes = vectors[kind]["codes"][n]
            for name, idx in (("correct", i), ("rotated", j)):
                if n != 40 and name == "rotated":
                    continue
                key = f"{kind}_{name}{n}"
                if kind == "refit":
                    w = frozen["default"] + codes[idx] @ frozen["projection"]
                    yield key, policy(feat, base, w)
                else:
                    yield key, models[kind](batch, codes[idx])


@torch.no_grad()
def openings(models, vectors, norm):
    rows = [encode_game(Game.new(), Context(black_rank=f"{12-i//10}k"), history=64) for i in range(120)]
    raw = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    raw.update(player=np.arange(120), target=np.full(120, 361), game=np.zeros(120, dtype=int))
    batch = trial.prepare(raw, norm)
    result = {}
    for key, logits in policies(models, vectors, batch, False):
        prob = logits.softmax(1)
        result[key] = dict(star=prob[:, [60, 72, 288, 300]].sum(1).tolist(),
                           komoku=prob[:, [41, 53, 59, 73, 287, 301, 307, 319]].sum(1).tolist())
    return result


def summarize(games):
    counts = np.array([r["moves"] for r in games])
    if len(games) != 600 or (counts == 0).any():
        raise ValueError("Every later game must contribute")
    metrics, profiles, phases = {}, {}, {}
    for key in games[0]["scores"]:
        scores = np.array([g["scores"][key] for g in games])
        if scores.shape != (600, 2) or not np.isfinite(scores).all():
            raise ValueError("Invalid game scores")
        rank = scores.reshape(12, 5, 10, 2).mean((1, 2))
        profiles[key] = scores[:, 0].reshape(12, 5, 10).mean(2)
        metrics[key] = dict(nll=float(rank[:, 0].mean()), top1=float(rank[:, 1].mean()),
                            pooled=float(np.average(scores[:, 0], weights=counts)), ranks=rank.tolist())
        if key in ("previous", "previous_default"):
            continue
        phases[key] = []
        for phase in range(3):
            group = [g["phases"][phase] for g in games]
            active = [s for s in group if s["moves"]]
            cells = [[s["scores"][key] for s in group[j:j+50] if s["moves"]] for j in range(0, 600, 50)]
            if any(not cell for cell in cells):
                raise ValueError("Missing rank in a phase")
            phases[key].append(dict(moves=sum(s["moves"] for s in active), games=len(active),
                                    nll=float(np.mean([np.mean(cell) for cell in cells]))))
    pairs = {}
    for kind in METHODS:
        matching = profiles[kind + "_correct40"]
        controls = ["population", kind + "_default", kind + "_rotated40", "previous"]
        if kind == "input":
            controls += ["output_correct40", "refit_correct40"]
        if kind == "refit":
            controls += ["extra"]
        pairs[kind] = {k: trial.paired(profiles[k] - matching) for k in controls}
    return dict(moves=int(counts.sum()), games=len(games), metrics=metrics, pairs=pairs, phases=phases)


def game_scores(rows, scores, indices, old):
    groups = rows["player"][indices] * 10 + rows["game"][indices]
    phases = np.digitize(rows["scalars"][indices, 5], [60, 180])
    output = []
    if not np.array_equal(groups, np.sort(groups)):
        raise ValueError("Scrambled evaluation observations")
    for p, (game_id, start, size) in enumerate(zip(*np.unique(groups, return_index=True, return_counts=True))):
        player, game = divmod(int(game_id), 10)
        match = dict(player=player, game=game, rank=f"{12-player//10}k", moves=int(size))
        if any(old[p][k] != v for k, v in match.items()):
            raise ValueError("Changed positions or order vs earlier pilot")
        take = slice(start, start + size)
        metrics = {k: v[take].mean(0).tolist() for k, v in scores.items()}
        metrics["previous"] = old[p]["metrics"]["correct"]
        metrics["previous_default"] = old[p]["metrics"]["default"]
        subgroups = []
        for phase in range(3):
            valid = phases[take] == phase
            per_phase = {k: float(v[take][valid, 0].mean()) for k, v in scores.items()} if valid.any() else {}
            subgroups.append(dict(moves=int(valid.sum()), scores=per_phase))
        output.append(dict(**match, scores=metrics, phases=subgroups))
    return output



@torch.no_grad()
def example(models, vectors, norm):
    """Follow 6k H and J, the pair illustrated in the earlier report, on a common board."""
    observation = encode_game(Game.new(), Context(black_rank="6k"), history=64)
    raw = {k: v[None] for k, v in observation.items()}
    raw["target"] = np.array([361])
    old_model, old_norm = prior.backbone()
    features, base, _, _ = next(prior.blocks(old_model, old_norm, raw))
    params = prior.load("profiles.json")
    offset = torch.tensor(params["default"], device=DEVICE)
    old_z = torch.load(prior.OUT / "embeddings.pt", map_location=DEVICE, weights_only=True)["new"][40]
    earlier = prior.load("openings.json")["6k"]
    raw.update(game=np.array([0]), player=np.array([67]))
    x = trial.prepare(raw, norm)
    net = models["input"]
    hidden = net.metadata[0](torch.cat((x["context"], net.rank_embedding(x["rank"]),
                                       torch.ones((1, 1), device=DEVICE)), 1))
    ref, plain = net(x, return_map=True)
    examples = {}
    for i, code in [(67, "H"), (69, "J")]:
        weights = torch.tensor(params["players"][str(i)]["40"], device=DEVICE)
        old = policy(features, base, weights[None])
        if abs(old.softmax(1)[0, [60, 72, 288, 300]].sum().item()-earlier[code]["star"]) > 1e-5:
            raise ValueError("Earlier opening changed")
        z = vectors["input"]["codes"][40][i:i+1]
        addition = net.inject(z)
        now, trunk = net(x, z, return_map=True)
        positions = {}
        for coord, action in (("D16", 60), ("D17", 41)):
            f = features[0, action]
            contribution = f * (weights - offset)
            positions[coord] = dict(base=float(base[0, action]), common=float(f @ offset),
                channels=float(contribution[:128].sum()), spatial=float(contribution[128:142].sum()),
                scale=float(contribution[142]), logit=float(old[0, action]), prob=float(old.softmax(1)[0, action]),
                new_default=float(ref[0, action]), new_logit=float(now[0, action]),
                new_prob=float(now.softmax(1)[0, action]))
        examples[code] = dict(old=old_z[i//10*5+i%5].tolist(), new=z[0].tolist(), positions=positions,
                             switches=int(((hidden > 0) != (hidden + addition > 0)).sum()),
                             rms=float((trunk-plain).square().mean().sqrt()))
    return examples


@torch.no_grad()
def evaluate():
    with timed("prepare evaluation"):
        models, vectors = restore_all()
        norm = load("fit.json")["normalizer"]
        rows = trial.read("evaluation")
        x = trial.prepare(rows, norm)
        old = prior.load("games.json")
    results = {}
    for cohort in ("known", "new"):
        with timed("evaluate " + cohort):
            indices = np.flatnonzero((rows["player"] % 10 >= 5) == (cohort == "new"))
            scores = {}
            for idx in torch.as_tensor(indices, device=DEVICE).split(BATCH):
                batch = take(x, idx)
                for name, logits in policies(models, vectors, batch, cohort == "new"):
                    scores.setdefault(name, []).append(score(logits, batch))
            values = {k: torch.cat(v).double().cpu().numpy() for k, v in scores.items()}
            games = game_scores(rows, values, indices, old[cohort])
            results[cohort] = summarize(games)
            print(cohort, results[cohort]["pairs"], flush=True)
            save(cohort + ".json", games)
    with timed("opening example"):
        save("openings.json", openings(models, vectors, norm))
    save("results.json", results)
    with timed("layer example"):
        save("example.json", example(models, vectors, norm))


if __name__ == "__main__":
    os.umask(0o077)
    trial.start()
    {"adapt": adapt, "evaluate": evaluate}[sys.argv[1]]()
