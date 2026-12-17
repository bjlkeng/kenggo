"""Produce short-lived CUDA reference logits for browser integration tests."""

import json
import time
import torch

from kenggo.encoding import Context, encode
from kenggo.go import Game, PASS
from kyu_gpu_move_probe import GpuPolicy
from web.export import artifacts

start = time.monotonic()
policy = GpuPolicy(artifacts())
references = []
for rank, moves in [
    ("12k", []), ("6k", [180]), ("1k", [1, 0, 19, PASS]),
    ("10k", [60, 300, 72, 288, 79, 269, 90, 283, 58, 286, 41, 307, 59, 268, 177, 302, PASS]),
]:
    game = Game.new(candidate_color="B")
    for action in moves:
        game = game.play(game.position.to_play, action)
    context = Context(black_rank=rank) if game.position.to_play == "B" else Context(white_rank=rank)
    row = encode(game, context, history=64)
    logits, _ = policy.predict_raw_batch({key: torch.from_numpy(x[None]) for key, x in row.items()})
    references.append(dict(moves=moves, rank=rank,
                           logits=[x if legal else None for x, legal in zip(logits[0].tolist(), row["legal"])]))

print(json.dumps({"device": torch.cuda.get_device_name(0), "seconds": time.monotonic() - start,
                  "references": references}, allow_nan=False))
