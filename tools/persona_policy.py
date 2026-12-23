"""GPU-only retrospective policy readout on the frozen KengGo scratch trunk."""

from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kenggo.encoding import INPUT_KEYS, apply_normalizer
from kenggo.learned_agent import _normalizer, _weights
from kenggo.learner import PopulationModel, model_inputs
from tools.persona_data import OUT, PIN, SEED, load, save
from web.export import artifacts

DEVICE = torch.device("cuda:0")
WIDTH = 144
BATCH = 512
EPOCHS = 10
CHECKPOINT = "73c56a9961bae458423646cef66e55ead8c804d8861956ebece16ffe4173fb95"


def player_id(index, adapted):
    return 10 * (index // 5) + 5 * int(adapted) + index % 5


def shifted(player):
    return player // 5 * 5 + (player + 1) % 5


def file_hash(path):
    return sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def timed(stage):
    torch.cuda.synchronize()
    start = time.monotonic()
    ok = False
    try:
        yield
        ok = True
    finally:
        torch.cuda.synchronize()
        row = dict(stage=stage, seconds=time.monotonic() - start, completed=ok,
                   device=torch.cuda.get_device_name(), torch=torch.__version__,
                   peak_bytes=torch.cuda.max_memory_allocated(), backend="cuda")
        with (OUT / "costs.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        print(row, flush=True)


def backbone():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    bundle = artifacts()
    if bundle.checkpoint_sha256 != CHECKPOINT:
        raise ValueError("Unexpected scratch model")
    normalizer, _, _ = _normalizer(bundle)
    model = PopulationModel(bundle.model_config)
    _weights(bundle, model)
    return model.eval().requires_grad_(False).to(DEVICE), normalizer


def geometry(inputs, base):
    """The final 16 coefficients are also used by the WebGL policy worker."""
    p = torch.arange(361, device=DEVICE)[None, :]
    row, col = p // 19, p % 19
    h, w = 10 - (row - 9).abs(), 10 - (col - 9).abs()
    x, y = torch.minimum(h, w), torch.maximum(h, w)
    last = inputs["history_actions"][:, -1:].long()
    valid = (last >= 0) & (last < 361)
    distance = torch.maximum((row - last // 19).abs(), (col - last % 19).abs())
    ply = inputs["ply"][:, None]
    early, opening = ply < 20, ply < 60
    board = F.pad(inputs["board"][:, :2].float(), (1, 1, 1, 1))
    adj = (board[:, :, :-2, 1:-1] + board[:, :, 2:, 1:-1] +
           board[:, :, 1:-1, :-2] + board[:, :, 1:-1, 2:]).flatten(2)
    metrics = [early & (x == a) & (y == b) for a, b in ((4, 4), (3, 4), (3, 3), (3, 5), (4, 5))]
    metrics += [early & (y <= 6), opening & (x <= 3), opening & (x >= 5),
                valid & (distance >= 7), valid & (distance <= 2), adj[:, 1] > 0, adj[:, 0] > 0,
                (x <= 2).expand_as(distance), (x >= 5).expand_as(distance)]
    spatial = F.pad(torch.stack(metrics, -1).float(), (0, 0, 0, 1))
    legal_scores = base.masked_fill(~inputs["legal"], 0)
    passing = torch.zeros_like(base)
    passing[:, -1] = 1
    return torch.cat([spatial, legal_scores[:, :, None] * .25, passing[:, :, None]], -1)


def read_player(stage, player, pins):
    path = OUT / stage / f"{player}.npz"
    if file_hash(path) != pins[player]:
        raise ValueError("Changed observations")
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


@torch.no_grad()
def blocks(model, normalizer, data):
    raw = {k: data[k] for k in INPUT_KEYS}
    normalized = apply_normalizer(raw, normalizer)
    captured = []
    hook = model.board_policy.register_forward_pre_hook(lambda _, args: captured.append(args[0]))
    try:
        for offset in range(0, len(data["target"]), 128):
            part = slice(offset, offset + 128)
            x = {k: torch.from_numpy(v[part]).to(DEVICE) for k, v in normalized.items()}
            base, values = model(model_inputs(x, model.config))
            if base.device != DEVICE or values.device != DEVICE:
                raise RuntimeError("No CPU inference")
            if not torch.equal(torch.isfinite(base), x["legal"]):
                raise ValueError("Invalid legal scores")
            trunk = captured.pop().flatten(2).transpose(1, 2)
            x["ply"] = torch.from_numpy(raw["scalars"][part, 5]).to(DEVICE)
            extra = geometry(x, base)
            features = torch.cat([F.pad(trunk, (0, 0, 0, 1)), extra], -1)
            target = torch.from_numpy(data["target"][part]).to(DEVICE)
            if not torch.isfinite(base.gather(1, target[:, None])).all():
                raise ValueError("Illegal target")
            yield features, base, target, part
    finally:
        hook.remove()


def samples(groups):
    group_pins = [item["pin"] for item in groups["training"]]
    for i in range(12):
        data = read_player("groups", i, group_pins)
        yield data, data["tags"], True
    history = load("history.json")
    for i in range(60):
        player = player_id(i, False)
        data = read_player("history", player, history["pins"])
        dev = {k: v[data["game"] >= 35] for k, v in data.items()}
        yield dev, np.full((len(dev["game"]), 1), groups["tags"]["35"][player]), False


def bank(model, normalizer, groups):
    size = (12 * 200 + 60 * 5) * 32
    x = torch.empty((size, 362, WIDTH), dtype=torch.float16, device=DEVICE)
    base = torch.empty((size, 362), device=DEVICE)
    target = torch.empty(size, device=DEVICE, dtype=torch.long)
    offset = 0
    indices, codes, fitting = [], [], []
    for data, tags, train in samples(groups):
        end = offset + len(tags)
        indices.append(np.repeat(np.arange(offset, end), tags.shape[1]))
        codes.append(tags.ravel())
        fitting.append(np.full(tags.size, train))
        for points, logits, labels, part in blocks(model, normalizer, data):
            sl = slice(offset, offset + len(labels))
            x[sl] = points
            base[sl] = logits
            target[sl] = labels
            offset += len(labels)
        if offset != end:
            raise ValueError("Missing style labels")
    mapping = [torch.from_numpy(np.concatenate(v)).to(DEVICE) for v in (indices, codes, fitting)]
    return x[:offset], base[:offset], target[:offset], *mapping


def policy(x, base, weights):
    return base + torch.bmm(x.float(), weights.unsqueeze(-1)).squeeze(-1)


class Readout(nn.Module):
    def __init__(self):
        super().__init__()
        self.default = nn.Parameter(torch.zeros(WIDTH, device=DEVICE))
        self.projection = nn.Parameter(.002 * torch.randn(8, WIDTH, device=DEVICE))
        self.codes = nn.Parameter(.15 * torch.randn(10, 8, device=DEVICE))

    def forward(self, who, drop=False):
        codes = self.codes[who]
        if drop:
            codes = codes * (torch.rand(len(who), 1, device=DEVICE) >= .2)
        return self.default + codes @ self.projection


@torch.no_grad()
def monitor(rows, indices, readout, control):
    x, base, target, indices_map, who, _ = rows
    result = []
    for block in indices.split(BATCH):
        idx = indices_map[block]
        variants = [base[idx], policy(x[idx], base[idx], control.expand(len(idx), -1)),
                    policy(x[idx], base[idx], readout.default.expand(len(idx), -1)),
                    policy(x[idx], base[idx], readout(who[block]))]
        result.append(torch.stack([torch.stack([F.cross_entropy(v, target[idx], reduction="none"),
                                                 (v.argmax(1) == target[idx]).float()], 1)
                                   for v in variants], 1))
    scores = torch.cat(result).mean(0).tolist()
    return {name: dict(nll=n, top1=t) for name, (n, t) in zip(("base", "population", "default", "correct"), scores)}


def train(rows):
    x, base, target, indices_map, who, fitting = rows
    readout = Readout()
    control = nn.Parameter(torch.zeros(WIDTH, device=DEVICE))
    optimizer = torch.optim.AdamW([
        dict(params=[readout.default, control], lr=.00055),
        dict(params=[readout.projection], lr=.00045),
        dict(params=[readout.codes], lr=.025),
    ], weight_decay=.1)
    fit = torch.where(fitting)[0]
    dev = torch.where(~fitting)[0]
    curves = []
    for epoch in range(EPOCHS + 1):
        if epoch:
            for block in fit[torch.randperm(len(fit), device=DEVICE)].split(BATCH):
                idx = indices_map[block]
                optimizer.zero_grad(set_to_none=True)
                features = x[idx].float()
                y = target[idx]
                player = policy(features, base[idx], readout(who[block], drop=True))
                pop = policy(features, base[idx], control.expand(len(idx), -1))
                loss = (F.cross_entropy(player, y) + F.cross_entropy(pop, y)
                        + .005 * readout.codes.square().mean() + .5 * readout.projection.square().mean())
                loss.backward()
                optimizer.step()
        result = dict(epoch=epoch, train=monitor(rows, fit, readout, control),
                      validation=monitor(rows, dev, readout, control))
        curves.append(result)
        print(epoch, result["validation"], flush=True)
        torch.save(dict(adapter=readout.state_dict(), control=control.detach(), metrics=result),
                   OUT / f"epoch-{epoch}.pt")
    save("curves.json", dict(fit=len(fit), dev=len(dev), epochs=curves))
    return readout.requires_grad_(False), control.detach()


def fit(model, normalizer):
    groups = load("groups.json")
    with timed("frozen features"):
        rows = bank(model, normalizer, groups)
    with timed("shared styles and population control"):
        readout, control = train(rows)
    save("profiles.json", dict(default=readout.default.tolist(), population=control.tolist(),
                               styles=readout(torch.arange(10, device=DEVICE)).tolist()))
    save("freeze.json", dict(archive=PIN, checkpoint=CHECKPOINT, seed=SEED,
                             history=file_hash(OUT / "history.json"), policy=file_hash(__file__),
                             profiles=file_hash(OUT / "profiles.json"), epochs=EPOCHS,
                             groups=file_hash(OUT / "groups.json"),
                             selection=file_hash(Path(__file__).with_name("persona_groups.py")),
                             preparation=file_hash(Path(__file__).with_name("persona_data.py")),
                             evaluation=file_hash(Path(__file__).with_name("persona_score.py")),
                             final=file_hash(OUT / f"epoch-{EPOCHS}.pt")))


if __name__ == "__main__":
    os.umask(0o077)
    with timed(sys.argv[1]):
        model, normalizer = backbone()
        if sys.argv[1] == "probe":
            data = read_player("history", 0, load("history.json")["pins"])
            feat, base, y, _ = next(blocks(model, normalizer, data))
            assert torch.equal(base, policy(feat, base, torch.zeros(len(y), WIDTH, device=DEVICE)))
            print(feat.shape, base.device, F.cross_entropy(base, y).item())
        elif sys.argv[1] == "fit" and not (OUT / "freeze.json").exists():
            fit(model, normalizer)
        else:
            raise ValueError("Expected probe or first fit")
