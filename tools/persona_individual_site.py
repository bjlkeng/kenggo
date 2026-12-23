"""Package only folded weights, anonymous letters and broad descriptions for local play."""

from hashlib import sha256
import json
import os
import sys

import numpy as np
import torch

from kenggo.encoding import Context, encode
from kenggo.go import Game, PASS
from tools import persona_data as source
from tools.persona_individual import OUT, load, timed, verify
from tools.persona_oracle import openings, reference
from tools.persona_policy import DEVICE, backbone, blocks, policy
from tools.persona_site import build

DESCRIPTIONS = {
    0: ("More corner openings", "Fewer corner openings"),
    1: ("More 4-4 openings", "Fewer 4-4 openings"),
    2: ("More 3-4 openings", "Fewer 3-4 openings"),
    3: ("More 3-3 openings", "Fewer 3-3 openings"),
    4: ("More low moves", "Fewer low moves"),
    5: ("More high moves", "Fewer high moves"),
    6: ("More contact", "Less contact"),
    8: ("More tenuki", "Less tenuki"),
}


def package(params, rates):
    ranks = {}
    for i, group in enumerate(np.asarray(rates).reshape(12, 10, -1)):
        rank = f"{12-i}k"
        entries = {"default": dict(label="Default · No personal vector", weights=params["default"],
                                   detail="The shared policy adjustment only. Unrated.")}
        differences = (group - group.mean(0)) / np.maximum(.01, group.std(0))
        for j, letter in enumerate("ABCDEFGHIJ"):
            feature = max(DESCRIPTIONS, key=lambda k: abs(differences[j, k]))
            description = DESCRIPTIONS[feature][int(differences[j, feature] < 0)]
            kind = "Known" if j < 5 else "Newly adapted"
            entries[letter] = dict(
                label=f"{letter} · {description}",
                detail=f"{kind} profile from 40 games at {rank}. The label describes the history. Unrated.",
                weights=params["players"][str(10*i+j)]["40"])
        ranks[rank] = entries
    digest = sha256(json.dumps(ranks, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(id=digest, anonymous=True, ranks=ranks)


def demonstration(pack):
    """Look for a reproducible difference on artificial first moves after the study."""
    rank = "6k"
    model, normalizer = backbone()
    moves = [186, 180, 60, 72, 288, 300, *range(361)]
    moves = list(dict.fromkeys(moves))
    rows = [encode(Game.new().play("B", p), Context(white_rank=rank), history=64) for p in moves]
    data = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    data["target"] = np.full(len(rows), PASS)
    labels = "ABCDEFGHIJ"
    vectors = torch.tensor([pack["ranks"][rank][k]["weights"] for k in labels], device=DEVICE)
    variants = []
    for x, base, _, _ in blocks(model, normalizer, data):
        variants.append(torch.stack([policy(x, base, w.expand(len(base), -1)) for w in vectors], 1))
    logits = torch.cat(variants)
    best, runner_up = logits.topk(2, dim=-1).values.unbind(-1)
    margin = (best - runner_up).tolist()
    top = logits.argmax(-1).tolist()

    def point(p):
        return "ABCDEFGHJKLMNOPQRST"[p % 19] + str(19 - p // 19)

    for n, move in enumerate(moves):
        for a in range(5):
            for b in range(5, 10):
                pair = [top[n][a], top[n][b]]
                if (pair[0] != pair[1] and PASS not in pair and
                        min(margin[n][a], margin[n][b]) > .002):
                    return dict(rank=rank, move=move, opening=point(move), codes=[labels[a], labels[b]],
                                replies=list(map(point, pair)), distinct=sum(
                                    row[a] != row[b] for row in top), tested=len(moves))
    raise ValueError("No distinct top reply in these fixtures")


if __name__ == "__main__":
    os.umask(0o077)
    verify()
    pack = package(load("profiles.json"), source.load("signal.json")["rates"])
    if sys.argv[1] == "build":
        build(pack, OUT)
    elif sys.argv[1] == "oracle":
        with timed("browser reference and example"):
            reference(pack, OUT / "oracle.json")
            for name, data in (("openings", openings(pack)), ("example", demonstration(pack))):
                (OUT / f"{name}.json").write_text(json.dumps(data, allow_nan=False, indent=2))
    else:
        raise ValueError("Expected build or oracle")
