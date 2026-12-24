"""Build a private playable copy of the first full joint output run."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from kenggo.continuation_data import read
from kenggo.encoding import Context, encode
from kenggo.go import Game, PASS
from tools import persona_full as fit
from tools import persona_full_eval as scoring
from tools import persona_individual as earlier
from tools.persona_full_data import ROOT, save, sha
from tools.persona_individual_site import package
from tools.persona_scratch import DEVICE, prepare
from tools.persona_site import build
from web.export import encode_weights

OUT = Path("runs/e3-joint-demo-2026-12-24")
SEED = 20261129
SOURCE = ROOT / str(SEED)
CHECKPOINT = "15feae97d0822d1e4f3b7b5f2ab2e8e16b8dd7a47c10d63a2bd03264cea4117e"
COMPLETE = "100b42183f478ec60d68da43bb0ac4e937fdb4e1fe0d9db4e8bb6b5020d5c3e3"


def profiles(folded, rates):
    if folded.shape != (120, 128) or not np.isfinite(folded).all():
        raise ValueError("Expected 120 finite output adjustments")
    params = dict(default=[0.] * 128, players={str(i): {"40": row.tolist()} for i, row in enumerate(folded)})
    ranks = package(params, rates)["ranks"]
    for entries in ranks.values():
        entries["default"].update(label="Default · No player", detail="The joint model with no player adjustment. Unrated.")
    data = dict(joint=True, anonymous=True, ranks=ranks)
    key = json.dumps([CHECKPOINT, data], sort_keys=True, allow_nan=False).encode()
    return dict(data, id=sha256(key).hexdigest())


def export_policy(model, normalizer, normalizer_hash):
    if model.kind != "output":
        raise ValueError("Expected the jointly trained output model")
    state = {k: v.cpu() for k, v in model.state_dict().items() if k not in ("profiles.weight", "inject.weight")}
    data, shapes = encode_weights(state)
    return dict(data=b64encode(data).decode(), sha256=sha256(data).hexdigest(), shapes=shapes,
                checkpoint=CHECKPOINT, normalizer=normalizer, normalizerHash=normalizer_hash)


def inputs(moves, rank):
    game = Game.new(candidate_color="B" if len(moves) % 2 else "W")
    for move in moves:
        game = game.play(game.position.to_play, move)
    context = Context(black_rank=rank) if game.position.to_play == "B" else Context(white_rank=rank)
    return encode(game, context, history=64)


def batch(rows, norm):
    data = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    data.update(target=np.full(len(rows), PASS), game=np.zeros(len(rows), int), player=np.zeros(len(rows), int))
    return prepare(data, norm)


def references(model, z, norm, pack):
    fixtures = scoring.load(Path(".cache/play/oracle.json"))["references"]
    tests = [(ref, code) for ref in fixtures for code in ("default", "A", "J")]
    for rank, entries in pack["ranks"].items():
        tests.extend((dict(fixtures[0], rank=rank), code) for code in entries)
    rows, codes = [], []
    for ref, letter in tests:
        rank = ref["rank"]
        rows.append(inputs(ref["moves"], rank))
        base = 10 * (12 - int(rank[:-1]))
        codes.append(z[base + ord(letter) - ord("A")] if letter != "default" else torch.zeros_like(z[0]))
    x = batch(rows, norm)
    logits = model(x, torch.stack(codes))
    if not torch.equal(logits.isfinite(), x["legal"]):
        raise ValueError("Invalid legal scores")
    results = []
    for (ref, code), scores, row in zip(tests, logits.tolist(), rows, strict=True):
        rank = ref["rank"]
        results.append(dict(version="joint-output-v1", rank=rank, moves=ref["moves"],
                            persona=f"{pack['id']}/{rank}/{code}", actions=ref["actions"], leads=ref["leads"],
                            logits=[s if legal else None for s, legal in zip(scores, row["legal"], strict=True)]))
    return results


def example(model, z, norm):
    moves = [186, 180, 60, 72, 288, 300]
    x = batch([inputs([p], "6k") for p in moves], norm)
    for a, b in [(67, 69), (60, 69), (60, 67)]:
        choices = [model(x, z[i].expand(len(moves), -1)).topk(2) for i in (a, b)]
        for n, move in enumerate(moves):
            replies = [int(indices[n, 0]) for _, indices in choices]
            if (replies[0] != replies[1] and PASS not in replies and
                    all(float(scores[n, 0] - scores[n, 1]) > .002 for scores, _ in choices)):
                def point(p):
                    return "ABCDEFGHJKLMNOPQRST"[p % 19] + str(19 - p // 19)

                return dict(rank="6k", codes=["ABCDEFGHIJ"[i % 10] for i in (a, b)], move=move,
                            opening=point(move), replies=list(map(point, replies)))
    raise ValueError("No distinct opening example")


@torch.no_grad()
def main(directory):
    os.umask(0o077)
    directory.mkdir(parents=True, exist_ok=True)
    if any((directory / name).exists() for name in ("site", "frontend", "build.json", "oracle.json", "example.json")):
        raise FileExistsError("Choose an unused build directory")
    torch.set_num_threads(1)
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    earlier.check_inputs()
    if sha(SOURCE / "output/round-12.pt") != CHECKPOINT or sha(SOURCE / "later/complete.json") != COMPLETE:
        raise ValueError("Unexpected joint output source")
    scoring.check_complete(SEED)
    normalizer = fit.read_cache()["normalizer"]
    norm = read(normalizer)
    start = time.monotonic()
    model = scoring.final_policy(SEED, "output")
    z = torch.load(SOURCE / "later/output.pt", map_location=DEVICE, weights_only=True)["codes"][40]
    pack = profiles(model.inject(z).cpu().numpy(), earlier.source.load("signal.json")["rates"])
    policy = export_policy(model, norm, normalizer["sha256"])
    rows = references(model, z, norm, pack)
    demo = example(model, z, norm)
    torch.cuda.synchronize()
    evidence = dict(seconds=time.monotonic()-start, gpu=torch.cuda.get_device_name(), seed=SEED,
                    checkpoint=CHECKPOINT, profiles=pack["id"], digest=policy["sha256"], n=len(rows))
    build(pack, directory, joint_policy=policy)
    save(directory / "oracle.json", rows)
    save(directory / "example.json", demo)
    save(directory / "build.json", dict(evidence, files={p.name: sha(p) for p in (directory / "site").iterdir()}))
    print(evidence, demo)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, default=OUT)
    main(parser.parse_args().directory)
