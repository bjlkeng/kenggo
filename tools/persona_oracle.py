"""Compare CUDA with the private browser policy on existing game fixtures."""

import json
import os
from pathlib import Path

import numpy as np
import torch

from kenggo.encoding import Context, encode
from kenggo.go import Game, PASS
from tools.persona_data import OUT
from tools.persona_policy import DEVICE, backbone, blocks, policy, timed
from tools.persona_site import profiles


def reference(pack, path):
    oracle = json.loads(Path(".cache/play/oracle.json").read_text())
    model, normalizer = backbone()
    rows = []
    for ref in oracle["references"]:
        rank = ref["rank"]
        moves = ref["moves"]
        game = Game.new(candidate_color="B" if len(moves) % 2 else "W")
        for action in moves:
            game = game.play(game.position.to_play, action)
        context = Context(black_rank=rank) if game.position.to_play == "B" else Context(white_rank=rank)
        row = encode(game, context, history=64)
        data = {k: v[None] for k, v in row.items()}
        data["target"] = np.array([PASS])
        x, base, _, _ = next(blocks(model, normalizer, data))
        for code in ("default", "A", "J"):
            w = torch.tensor([pack["ranks"][rank][code]["weights"]], device=DEVICE)
            logits = policy(x, base, w)[0].tolist()
            rows.append(dict(rank=rank, moves=moves, persona=f"{pack['id']}/{rank}/{code}",
                             logits=[s if legal else None for s, legal in zip(logits, row["legal"])],
                             actions=ref["actions"], leads=ref["leads"]))
    path.write_text(json.dumps(rows, allow_nan=False))


def openings(pack):
    model, normalizer = backbone()
    result = {}
    for rank, entries in pack["ranks"].items():
        game = Game.new()
        row = encode(game, Context(black_rank=rank), history=64)
        data = {k: v[None] for k, v in row.items()}
        data["target"] = np.array([PASS])
        x, base, _, _ = next(blocks(model, normalizer, data))
        weights = torch.tensor([v["weights"] for v in entries.values()], device=DEVICE)
        logits = policy(x.expand(len(weights), -1, -1), base, weights)
        probability = logits.softmax(1)
        result[rank] = {k: dict(top=int(p.argmax()), star=float(p[[60, 72, 288, 300]].sum()),
                                komoku=float(p[[41, 53, 59, 73, 287, 301, 307, 319]].sum()))
                        for k, p in zip(entries, probability)}
    return result


if __name__ == "__main__":
    os.umask(0o077)
    with timed("browser references"):
        pack = profiles()
        reference(pack, OUT / "oracle.json")
        (OUT / "openings.json").write_text(json.dumps(openings(pack), allow_nan=False))
