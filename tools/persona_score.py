"""One paired raw-policy evaluation. Average moves within games, then games and ranks."""

from collections import defaultdict
import os

import numpy as np
import torch
from torch.nn import functional as F

from tools.persona_data import OUT, PIN, SEED, load, save
from tools.persona_policy import (CHECKPOINT, DEVICE, backbone, blocks, file_hash, policy, read_player,
                            shifted, timed)


def verify():
    freeze = load("freeze.json")
    if freeze["archive"] != PIN or freeze["checkpoint"] != CHECKPOINT or freeze["seed"] != SEED:
        raise ValueError("Changed study")
    for key, path in (("profiles", OUT / "profiles.json"), ("history", OUT / "history.json"),
                      ("groups", OUT / "groups.json"), ("selection", "tools/persona_groups.py"),
                      ("policy", "tools/persona_policy.py"), ("preparation", "tools/persona_data.py"),
                      ("evaluation", __file__)):
        if freeze[key] != file_hash(path):
            raise ValueError("Changed frozen input " + key)


def weights(profiles, tags, index):
    styles = profiles["styles"]
    result = {"population": profiles["population"], "default": profiles["default"]}
    for count in ("40", "5", "10", "20"):
        suffix = "" if count == "40" else count
        result["shuffled" + suffix] = styles[tags[count][shifted(index)]]
        result["correct" + suffix] = styles[tags[count][index]]
    return result


def summarize(per_game):
    arms = list(per_game[0]["metrics"])
    count = np.array([r["moves"] for r in per_game])
    if len(count) != 600 or count.min() <= 0:
        raise ValueError("Each cohort requires 60 players and ten later games each")
    values = np.array([[r["metrics"][key] for key in arms] for r in per_game])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite evaluation")
    scores = values.reshape(12, 5, 10, len(arms), 2).mean(2)
    metrics = {}
    for i, key in enumerate(arms):
        metrics[key] = dict(nll=float(scores[..., i, 0].mean()), top1=float(scores[..., i, 1].mean()),
                            pooled=float(np.average(values[:, i, 0], weights=count)),
                            ranks=scores[:, :, i, :].mean(1).tolist())
    boot = np.random.default_rng(SEED).integers(0, 5, size=(10000, 12, 5))
    gains = {}
    for key in ("base", "population", "default", "shuffled"):
        delta = scores[..., arms.index(key), 0] - scores[..., arms.index("correct"), 0]
        samples = delta[np.arange(12)[None, :, None], boot].mean((1, 2))
        gains[key] = dict(mean=float(delta.mean()), better=int((delta > 0).sum()),
                          ci=np.quantile(samples, [.025, .975]).tolist())
    return dict(metrics=metrics, gains=gains, moves=int(count.sum()), sides=len(count))


@torch.no_grad()
def evaluate():
    verify()
    spec = load("evaluation.json")
    profiles = load("profiles.json")
    tags = load("groups.json")["tags"]
    model, normalizer = backbone()
    cohorts = {"reference": [], "heldout": []}
    cells = defaultdict(list)
    for i in range(120):
        cohort = "reference" if i % 10 < 5 else "heldout"
        rank = f"{12-i//10}k"
        data = read_player("evaluation", i, spec["pins"])
        mapping = weights(profiles, tags, i)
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
        if not np.isfinite(scores).all():
            raise ValueError("Nonfinite move metrics")
        for j, meta in enumerate(spec["games"][i]):
            take = data["game"] == j
            if int(take.sum()) != meta["moves"] or not take.any():
                raise ValueError("Incomplete game")
            metrics = dict(zip(names, scores[take].mean(0).tolist()))
            cohorts[cohort].append(dict(player=i, game=j, rank=rank, moves=int(take.sum()), metrics=metrics))
            phase = np.digitize(data["scalars"][:, 5], [60, 180])
            main = meta["main"]
            time_bin = "unknown" if main is None else ("short" if main < 1200 else "long")
            for k in range(3):
                subset = take & (phase == k)
                if not subset.any():
                    continue
                key = (cohort, rank, meta["opponent_rank"], time_bin, main, meta["overtime"], k)
                cells[key].append((i, int(subset.sum()), scores[subset, :5].mean(0)))
        if i % 10 == 9:
            print(rank, "complete", flush=True)
    save("cells.json", [dict(key=k, sides=len(v), players=len({row[0] for row in v}),
                             moves=sum(row[1] for row in v), insufficient=True,
                             metrics=dict(zip(names[:5], np.mean([row[2] for row in v], axis=0).tolist())))
                        for k, v in cells.items()])
    save("games.json", cohorts)
    result = {cohort: summarize(rows) for cohort, rows in cohorts.items()}
    save("results.json", result)
    for cohort, row in result.items():
        print(cohort, row["moves"], row["gains"])


if __name__ == "__main__":
    os.umask(0o077)
    with timed("evaluation"):
        evaluate()
