"""Small, private E3 comparison. Only the new policy sees player information."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kenggo.encoding import INPUT_KEYS, NORMALIZED, SCALARS, VERSION, apply_normalizer
from kenggo.kgs_source import RANKS
from kenggo.learner import ModelConfig, PopulationModel
from tools import persona_data as source
from tools import persona_individual as prior
from tools.persona_policy import DEVICE, file_hash, read_player, shifted

OUT = Path("runs/e3-persona-input-2026-12-23")
SEED = source.SEED
CONFIG = ModelConfig(target_rank_only=True, history_input=64, history=16)
KINDS = ("population", "input", "output")
BATCH = 256
EPOCHS = 5
BASE = "4f9b9c8272ad962d4bfaccf6240af3cb94cc7d02"
RECORD = "a6bf3f6414784f801c2c40a40bbe63bbd08c8544e6bc96c859eb096330d48140"


def train_mask(rows):
    return (rows["player"] % 10 < 5) & (rows["game"] < 35)


def normalizer(rows):
    fit = train_mask(rows)
    count, mean, scale = np.zeros(16, dtype=int), np.zeros(16), np.ones(16)
    for j in NORMALIZED:
        values = rows["scalars"][fit & rows["scalar_valid"][:, j], j].astype(np.float64)
        if len(values):
            count[j], mean[j], scale[j] = len(values), values.mean(), values.std() or 1.
    return dict(version="scalar_normalizer_v1", encoding=VERSION, fit_role="train", fitted=True,
                scalars=list(SCALARS), mean=mean.tolist(), scale=scale.tolist(), count=count.tolist())


def sample_history(player, game, limit, size):
    rng = np.random.default_rng(SEED + 1)
    prefix = game < limit
    return np.stack([rng.choice(np.flatnonzero(prefix & (player == i)), size=size)
                     for i in range(120)], axis=1)


def paired(gain):
    if gain.shape != (12, 5) or not np.isfinite(gain).all():
        raise ValueError("Expected one difference per profile in this cohort")
    draws = np.random.default_rng(SEED).integers(0, 5, size=(10000, 12, 5))
    means = gain[np.arange(12)[None, :, None], draws].mean((1, 2))
    return dict(mean=float(gain.mean()), better=int((gain > 0).sum()),
                ci=np.quantile(means, [.025, .975]).tolist())


def encode(x):
    """Cache only the visible window. The legal masks come from full game replay."""
    action, color, valid = (x["history_" + k][:, -16:] for k in ("actions", "colors", "valid"))
    on_board = valid & (action < 361)
    history = torch.zeros((*action.shape, 361), device=DEVICE, dtype=torch.int8)
    history.scatter_(2, action.clamp(0, 360).long().unsqueeze(-1), (color * on_board).unsqueeze(-1))
    flags = torch.cat([color * (valid & (action == 361)), valid], 1)
    planes = torch.cat([x["board"], x["legal"][:, :361].reshape(-1, 1, 19, 19)], 1)
    visible = x["scalar_valid"]
    meta = torch.cat([x["scalars"].masked_fill(~visible, 0.), visible.float()], 1)
    return dict(board=planes.contiguous(memory_format=torch.channels_last),
                history=history.view(-1, 16, 19, 19).contiguous(memory_format=torch.channels_last),
                flags=flags.float(), rank=x["ranks"][:, 0].long(), context=meta, legal=x["legal"])


class ScratchPolicy(nn.Module):
    """The experiment reuses A's layer definitions, without a value path or trained weights."""

    def __init__(self, kind):
        super().__init__()
        if kind not in KINDS:
            raise ValueError("Unknown conditioning site")
        self.kind = kind
        layers = PopulationModel(CONFIG)
        for name in ("stem", "rank_embedding", "metadata", "history_stem", "history_metadata",
                     "stem_norm", "blocks", "board_policy", "pass_policy"):
            setattr(self, name, getattr(layers, name))
        if kind != "population":
            self.profiles = nn.Embedding(60, 8)
            nn.init.normal_(self.profiles.weight, std=.15)
            self.inject = nn.Linear(8, CONFIG.channels, bias=False)
            nn.init.zeros_(self.inject.weight)

    def forward(self, x, z=None, *, return_map=False):
        if not x["board"].is_cuda:
            raise RuntimeError("The policy requires CUDA")
        context = torch.cat((x["context"], self.rank_embedding(x["rank"]),
                             torch.ones_like(x["context"][:, :1])), 1)
        hidden = self.metadata[0](context)
        if self.kind == "input" and z is not None:
            # Two linear maps summed here equal one linear layer on [context, z].
            hidden = hidden + self.inject(z)
        features = self.metadata[2](F.relu(hidden)) + self.history_metadata(x["flags"])
        stem = self.stem(x["board"].float()) + self.history_stem(x["history"].float())
        trunk = self.blocks(F.relu(self.stem_norm(stem + features[:, :, None, None])))
        points = self.board_policy(trunk).flatten(1)
        if self.kind == "output" and z is not None:
            points = points + torch.bmm(self.inject(z).unsqueeze(1), trunk.flatten(2)).squeeze(1)
        passing = self.pass_policy(trunk.mean((2, 3)))
        logits = torch.cat((points, passing), 1).float()
        if not logits.is_cuda:
            raise RuntimeError("Policy left CUDA")
        masked = logits.masked_fill(~x["legal"], -torch.inf)
        return (masked, trunk) if return_map else masked


def new_policy(kind):
    torch.manual_seed(SEED)
    return ScratchPolicy(kind).to(device=DEVICE, memory_format=torch.channels_last)


def save(name, data):
    with (OUT / name).open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)


def load(name):
    return json.loads((OUT / name).read_text())


def checkpoint(name, value):
    path = OUT / name
    with path.open("xb") as f:
        torch.save(value, f)
    return file_hash(path)


def start():
    prior.verify()
    if file_hash(prior.OUT / "games.json") != RECORD:
        raise ValueError("Changed historical scores")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This comparison needs CUDA BF16 support")
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)


@contextmanager
def timed(stage):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    cpu = time.process_time()
    ok = False
    try:
        yield
        torch.cuda.synchronize()
        ok = True
    finally:
        record = dict(stage=stage, elapsed=time.monotonic()-begin, cpu=time.process_time()-cpu,
                      completed=ok, backend="cuda", device=torch.cuda.get_device_name(),
                      torch=torch.__version__, peak_bytes=torch.cuda.max_memory_allocated())
        with (OUT / "ledger.jsonl").open("a") as f:
            print(json.dumps(record), file=f)
        print(record, flush=True)


def read(stage):
    spec = source.load(stage + ".json")
    pieces = []
    for i in range(120):
        x = read_player(stage, i, spec["pins"])
        y = x["target"]
        expected = [g["moves"] for g in spec["games"][i]]
        if stage == "history":
            expected = np.minimum(expected, 32)
        if not np.array_equal(np.bincount(x["game"]), expected):
            raise ValueError("Incomplete player sample")
        if (not x["rank_valid"][:, 0].all() or x["rank_valid"][:, 1].any()
                or not (x["ranks"][:, 0] == RANKS.index(f"{12-i//10}k") + 1).all()
                or x["scalar_valid"][:, 9:].any() or not x["scalar_valid"][:, :9].all()
                or not x["legal"][np.arange(len(y)), y].all()):
            raise ValueError("Invalid rank, mask or action")
        pieces.append(dict(x, player=np.full(len(y), i)))
    return {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}


def prepare(rows, norm):
    arrays = apply_normalizer({k: rows[k] for k in INPUT_KEYS}, norm)
    raw = {k: torch.as_tensor(v, device=DEVICE) for k, v in arrays.items()}
    x = encode(raw)
    for key in ("player", "game", "target"):
        x[key] = torch.as_tensor(rows[key], device=DEVICE)
    x["ply"] = torch.as_tensor(rows["scalars"][:, 5], device=DEVICE)
    x["previous"] = raw["history_actions"][:, -1:]
    x["local"] = x["player"] // 10 * 5 + x["player"] % 5
    return x


def take(x, idx):
    return {k: v.index_select(0, idx) for k, v in x.items()}


def score(logits, batch):
    if not logits.is_cuda or not torch.equal(torch.isfinite(logits), batch["legal"]):
        raise RuntimeError("Invalid legal distribution")
    y = batch["target"]
    return torch.stack([F.cross_entropy(logits, y, reduction="none"), (logits.argmax(1) == y).float()], 1)


@torch.no_grad()
def monitor(net, x, indices):
    values = []
    for idx in indices.split(BATCH):
        batch = take(x, idx)
        z = None if net.kind == "population" else net.profiles(batch["local"])
        values.append(score(net(batch, z), batch))
    loss, match = torch.cat(values).mean(0).tolist()
    return dict(nll=loss, top1=match, moves=len(indices))


def fit_one(kind, x, fit, dev):
    model = new_policy(kind)
    shared = [p for k, p in model.named_parameters() if not k.startswith(("inject.", "profiles."))]
    groups = [dict(params=shared, lr=.001)]
    if kind != "population":
        groups += [dict(params=model.inject.parameters(), lr=.002),
                   dict(params=model.profiles.parameters(), lr=.02)]
    optimizer = torch.optim.AdamW(groups, weight_decay=.01, fused=True)
    order = torch.Generator(device=DEVICE).manual_seed(SEED)
    drop = torch.Generator(device=DEVICE).manual_seed(SEED + 1)
    audit = torch.Generator(device=DEVICE).manual_seed(SEED + 2)
    sample = fit[torch.randperm(len(fit), device=DEVICE, generator=audit)[:4096]]
    records = []
    for epoch in range(EPOCHS + 1):
        total = torch.zeros(2, device=DEVICE)
        if epoch:
            model.train()
            order_idx = fit[torch.randperm(len(fit), device=DEVICE, generator=order)]
            for ids in order_idx.split(BATCH):
                batch = take(x, ids)
                optimizer.zero_grad(set_to_none=True)
                z = None
                if kind != "population":
                    keep = torch.rand((len(ids), 1), device=DEVICE, generator=drop) >= .2
                    z = model.profiles(batch["local"]) * keep
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(batch, z)
                    loss = F.cross_entropy(logits, batch["target"])
                total[0] += len(ids) * loss.detach()
                total[1] += (logits.detach().argmax(1) == batch["target"]).sum()
                if kind != "population":
                    loss = loss + .005 * model.profiles.weight.square().mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
                optimizer.step()
        model.eval()
        row = dict(epoch=epoch, online=(total / len(fit)).tolist() if epoch else None,
                   train=monitor(model, x, sample), validation=monitor(model, x, dev))
        print(kind, row, flush=True)
        digest = checkpoint(f"{kind}-{epoch}.pt", dict(state=model.state_dict(), metrics=row))
        records.append(dict(row, sha256=digest))
    return records


def pins():
    files = [Path(__file__), Path(prior.__file__), Path(source.__file__),
             Path("tools/persona_policy.py"), Path("src/kenggo/learner.py"), Path("src/kenggo/encoding.py"),
             Path("environments/cuda/requirements.lock"), source.OUT / "history.json",
             source.OUT / "evaluation.json", prior.OUT / "games.json", prior.OUT / "freeze.json"]
    return {str(p): file_hash(p) for p in files}


def restore(kind):
    spec = load("fit.json")
    if spec["inputs"] != pins():
        raise ValueError("Changed training inputs")
    path = OUT / f"{kind}-{EPOCHS}.pt"
    if file_hash(path) != spec["curves"][kind][-1]["sha256"]:
        raise ValueError("Changed checkpoint")
    net = new_policy(kind)
    net.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True)["state"])
    return net.eval().requires_grad_(False)


def fit():
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    start()
    with timed("prepare"):
        rows = read("history")
        norm = normalizer(rows)
        x = prepare(rows, norm)
        fit = torch.where(torch.as_tensor(train_mask(rows), device=DEVICE))[0]
        validation = torch.where((x["player"] % 10 < 5) & (x["game"] >= 35))[0]
        if (len(fit), len(validation), len(rows["target"])) != (65850, 9459, 150816):
            raise ValueError("Unexpected history support")
        protocol = dict(base=BASE, inputs=pins(), seed=SEED, config=CONFIG.to_dict(),
                        normalizer=norm, training=len(fit), validation=len(validation),
                        epochs=EPOCHS, batch=BATCH, groups=list(KINDS))
        save("protocol.json", protocol)
    curves = {}
    for kind in KINDS:
        with timed("fit " + kind):
            curves[kind] = fit_one(kind, x, fit, validation)
    if pins() != protocol["inputs"]:
        raise ValueError("Changed source while training")
    save("fit.json", dict(protocol, curves=curves))


if __name__ == "__main__":
    os.umask(0o077)
    fit()
