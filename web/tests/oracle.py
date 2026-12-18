"""Produce CUDA reference policy logits and White leads for browser tests."""

import json
import time
import torch

from kenggo.encoding import Context, apply_normalizer, encode
from kenggo.go import Game, PASS
from kenggo.learned_agent import _normalizer
from kenggo.rollout_search import OneVisitScorer
from kyu_gpu_engine import gpu_referee
from kyu_gpu_move_probe import GpuPolicy
from web.export import artifacts

start = time.monotonic()
bundle = artifacts()
policy = GpuPolicy(bundle)
normalizer, _, _ = _normalizer(bundle)
references = []
games = []
late = [a for i in range(152) if i not in (40, 52) for a in (i, 360 - i)]
for rank, moves in [
    ("12k", []), ("6k", [180]), ("1k", [1, 0, 19, PASS]),
    ("10k", [60, 300, 72, 288, 79, 269, 90, 283, 58, 286, 41, 307, 59, 268, 177, 302, PASS]),
    ("3k", [41, 60, 79, 42, 59, 80, 300, 62, 61]), ("7k", late),
]:
    game = Game.new(candidate_color="B" if len(moves) % 2 else "W")
    for action in moves:
        game = game.play(game.position.to_play, action)
    context = Context(black_rank=rank) if game.position.to_play == "B" else Context(white_rank=rank)
    row = encode(game, context, history=64)
    logits, _ = policy.predict_raw_batch({key: torch.from_numpy(x[None]) for key, x in row.items()})
    scores = [x if legal else None for x, legal in zip(logits[0].tolist(), row["legal"])]
    top = sorted((i for i, x in enumerate(scores) if x is not None), key=lambda i: -scores[i])
    games.append(game)
    normalized = apply_normalizer(row, normalizer)
    inputs = dict(rank=int(row["ranks"][0]), ko=game.position.ko, legal=row["legal"].tolist(),
                  scalars=normalized["scalars"].tolist(), valid=normalized["scalar_valid"].astype(int).tolist(),
                  actions=row["history_actions"][-16:].tolist(), colors=row["history_colors"][-16:].tolist())
    references.append(dict(moves=moves, rank=rank, logits=scores, actions=top[:8], inputs=inputs))

with gpu_referee() as referee:
    lead = OneVisitScorer(referee)
    for game, row in zip(games, references, strict=True):
        def score(action):
            leaf = game.play(game.position.to_play, action)
            return lead(game if leaf.status == "pending_adjudication" else leaf)

        row["leads"] = [score(action) for action in row["actions"]]
        row["passLead"] = score(PASS)

print(json.dumps({"device": torch.cuda.get_device_name(0), "seconds": time.monotonic() - start,
                  "references": references}, allow_nan=False))
