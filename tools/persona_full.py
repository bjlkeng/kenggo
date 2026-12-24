"""Full E3 experiment on a private copy of the rank-conditioned policy, without value."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from kenggo.continuation_data import read
from kenggo.supervised import TrainingData
from tools import persona_scratch as small
from tools.persona_full_data import CACHE, PLAYERS, ROOT, TOTAL, save, sha
from tools.persona_scratch import CONFIG, DEVICE, KINDS

SEEDS = (20261129, 20261223, 20261224)
BATCH, INTERVAL, ROUNDS = 128, 7813, 12
STEPS = INTERVAL * ROUNDS
HISTORY_SIZE = 65850
HISTORY_EPOCH = (HISTORY_SIZE + BATCH - 1) // BATCH
DEADLINE = datetime(2026, 12, 26, 21, 8, tzinfo=timezone.utc).timestamp()


def bounds():
    if not os.sched_getaffinity(0) <= set(range(10)) or time.time() >= DEADLINE - 300:
        raise RuntimeError("Outside approved CPU affinity or wall budget")


def setup():
    bounds()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU")
    small.prior.verify()


def history_slot(step):
    count = 10 * HISTORY_EPOCH
    pos = step * count // STEPS
    return pos if (step + 1) * count // STEPS > pos else None


def encode(raw):
    inputs = small.encode(raw)
    inputs["rank"] = inputs["rank"].masked_fill(~raw["rank_valid"][:, 0], 0)
    return inputs


class PlayerPolicy(small.ScratchPolicy):
    def __init__(self, kind):
        super().__init__(kind)
        if kind != "population":
            self.profiles = nn.Embedding(PLAYERS + 60, 8)
            nn.init.normal_(self.profiles.weight, std=.15)

    def forward(self, x, z=None, *, return_map=False):
        if not x["board"].is_cuda:
            raise RuntimeError("No CPU policy evaluations")
        visible = (x["rank"] != 0).unsqueeze(1)
        context = torch.cat([x["context"], self.rank_embedding(x["rank"]), visible.float()], 1)
        hidden = self.metadata[0](context)
        if z is not None:
            if self.kind == "population":
                raise ValueError("The population model has no player input")
            adjustment = self.inject(z * visible)
            if self.kind == "input":
                hidden = hidden + adjustment
        features = self.metadata[2](F.relu(hidden)) + self.history_metadata(x["flags"])
        stem = self.stem(x["board"].float()) + self.history_stem(x["history"].float())
        trunk = self.blocks(F.relu(self.stem_norm(stem + features[:, :, None, None])))
        points = self.board_policy(trunk).flatten(1)
        if self.kind == "output" and z is not None:
            points = points + torch.bmm(adjustment.unsqueeze(1), trunk.flatten(2)).squeeze(1)
        logits = torch.cat((points, self.pass_policy(trunk.mean((2, 3)))), 1)
        if not logits.is_cuda:
            raise RuntimeError("Policy left CUDA")
        masked = logits.masked_fill(~x["legal"], -torch.inf)
        return (masked, trunk) if return_map else masked


def make_model(kind, seed):
    torch.manual_seed(seed)
    return PlayerPolicy(kind).to(DEVICE, memory_format=torch.channels_last)


def cached(name, spec):
    raw = {}
    for k, stamp in spec["files"][name].items():
        path = CACHE / name / (k + ".npy")
        if sha(path) != stamp:
            raise ValueError(f"Changed {name} array {k}")
        array = np.load(path, allow_pickle=False, mmap_mode="c")
        raw[k] = torch.from_numpy(array).to(DEVICE)
    return raw


def historical(norm):
    rows = small.read("history")
    idx = (rows["player"] % 10 < 5)
    earlier = {k: v[idx] for k, v in rows.items()}
    x = small.prepare(earlier, norm)
    x["profile"] = x["local"] + PLAYERS
    fit = torch.where(x["game"] < 35)[0]
    dev = torch.where(x["game"] >= 35)[0]
    if len(fit) != HISTORY_SIZE or len(dev) != 9459:
        raise ValueError("Historical sample changed")
    return x, fit, dev


def sampler():
    # TrainingData.indices uses only the row count and caches the two most recent permutations.
    return TrainingData({}, {}, range(TOTAL), "", "", "")


def gather(raw, idx):
    inputs = small.take(raw, idx)
    x = encode(inputs)
    x.update(profile=inputs["profile"].long(), target=inputs["target"].long())
    return x


def train_one(model, optimizer, x, rng):
    optimizer.zero_grad(set_to_none=True)
    n = len(x["target"])
    hide = torch.rand(n, 1, generator=rng, device=DEVICE) < .10
    for left in (9, 25):
        x["context"][:, left:left+7].masked_fill_(hide, 0)
    keep = torch.rand(n, 1, generator=rng, device=DEVICE) >= .20
    z = None
    if model.kind != "population":
        z = model.profiles(x["profile"]) * keep * (x["rank"] != 0)[:, None]
    logits = model(x, z)
    y = x["target"]
    loss = F.cross_entropy(logits, y)
    objective = loss if z is None else loss + .005 * z.square().mean()
    objective.backward()
    optimizer.step()
    return torch.stack((loss.detach() * n, (logits.detach().argmax(1) == y).sum(),
                        hide.sum(), (keep.flatten() & (x["rank"] != 0)).sum()))


@torch.no_grad()
def measure(model, data, history_indices=None):
    model.eval()
    n = len(data["target"])
    idx = torch.arange(n, device=DEVICE) if history_indices is None else history_indices
    scores = []
    for indices in idx.split(256):
        x = gather(data, indices) if history_indices is None else small.take(data, indices)
        z = model.profiles(x["profile"]) if model.kind != "population" and history_indices is not None else None
        scores.append(small.score(model(x, z), x))
    scores = torch.cat(scores).double()
    if history_indices is None:
        w = data["weight"]
        overall = (scores * w[:, None]).sum(0)
        n = int((w > 0).sum())
    else:
        overall = scores.mean(0)
        n = len(idx)
    return dict(nll=float(overall[0]), top1=float(overall[1]), moves=n)


def interval(model, optimizer, raw, sampler, history, number, seed):
    model.train()
    lr = .0003 if number <= 10 else .00009
    for i, group in enumerate(optimizer.param_groups):
        group["lr"] = lr * (10 if i == 1 else 1)
    x, fit, _ = history
    generator = torch.Generator(device=DEVICE).manual_seed(seed * 100 + number)
    counts, sums = [0, 0], torch.zeros((2, 4), dtype=torch.float64, device=DEVICE)
    last_epoch = None
    for step in range((number - 1) * INTERVAL, number * INTERVAL):
        if step % 256 == 0:
            bounds()
            if not torch.isfinite(sums).all():
                raise RuntimeError("Invalid online metrics")
        ids = sampler.indices(step, BATCH, seed, full_batch=True)
        batch = gather(raw, torch.tensor(ids, device=DEVICE))
        sums[0] += train_one(model, optimizer, batch, generator)
        counts[0] += BATCH
        slot = history_slot(step)
        if slot is not None:
            epoch, offset = divmod(slot, HISTORY_EPOCH)
            if epoch != last_epoch:
                order = np.random.default_rng([seed, 19, epoch]).permutation(HISTORY_SIZE)
                last_epoch = epoch
            select = order[offset*BATCH:(offset+1)*BATCH]
            batch = small.take(x, fit[torch.tensor(select, device=DEVICE)])
            sums[1] += train_one(model, optimizer, batch, generator)
            counts[1] += len(select)
    return [dict(nll=loss/n, top1=matches/n, positions=n, hidden_clocks=int(hide),
                 visible_codes=int(keep) if model.kind != "population" else 0)
            for n, (loss, matches, hide, keep) in zip(counts, sums.tolist())]


def sources():
    paths = [Path(__file__), Path(small.__file__), Path("tools/persona_full_data.py"),
             Path("src/kenggo/learner.py"), Path("src/kenggo/supervised.py"),
             Path("src/kenggo/encoding.py"), CACHE / "manifest.json",
             small.source.OUT / "history.json", small.source.OUT / "evaluation.json",
             Path("environments/cuda/requirements.lock")]
    return {str(p.resolve().relative_to(Path.cwd())): sha(p) for p in paths}


def log(name, record):
    with (ROOT / name).open("a") as f:
        print(json.dumps(record, allow_nan=False), file=f)
    print(record, flush=True)


def read_cache():
    spec = json.loads((CACHE / "manifest.json").read_text())
    if sha("tools/persona_full_data.py") != spec["source"] or spec["train_positions"] != TOTAL:
        raise ValueError("Changed training cache")
    return spec


def check_new_round(directory, n):
    if (directory / f"round-{n:02}.pt").exists() or any(
            (directory / f"round-{i:02}.json").exists() for i in range(n+1, ROUNDS+1)):
        raise ValueError("Check incomplete round before resuming")


def train(seed, kind, train, diagnostics, history, stamp, probe=False):
    model = make_model(kind, seed)
    common = [p for k, p in model.named_parameters() if k != "profiles.weight"]
    groups = [dict(params=common)]
    if kind != "population":
        groups.append(dict(params=model.profiles.parameters()))
    optimizer = torch.optim.AdamW(groups, lr=.0003, weight_decay=0, fused=True)
    samples = sampler()
    if probe:
        rng = torch.Generator(device=DEVICE).manual_seed(seed)
        for _ in range(2):
            torch.cuda.synchronize()
            start = time.monotonic()
            for step in range(24):
                indices = samples.indices(step, BATCH, seed, full_batch=True)
                x = gather(train, torch.tensor(indices, device=DEVICE))
                stats = train_one(model, optimizer, x, rng)
            torch.cuda.synchronize()
            print(kind, "24 steps", time.monotonic()-start, stats.tolist(), flush=True)
        ix = history[1][:128]
        train_one(model, optimizer, small.take(history[0], ix), rng)
        print(kind, measure(model, history[0], history[2][:512]), flush=True)
        return
    directory = ROOT / str(seed) / kind
    directory.mkdir(parents=True, exist_ok=True)
    for n in range(ROUNDS+1):
        bounds()
        path = directory / f"round-{n:02}.pt"
        receipt = path.with_suffix(".json")
        if receipt.exists():
            record = json.loads(receipt.read_text())
            if (record["sources"] != stamp or record["sha256"] != sha(path)
                    or (record["round"], record["seed"], record["kind"]) != (n, seed, kind)):
                raise ValueError("Resume would change training")
            state = torch.load(path, weights_only=True, map_location=DEVICE)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            continue
        check_new_round(directory, n)
        start = time.monotonic()
        online = interval(model, optimizer, train, samples, history, n, seed) if n else None
        torch.cuda.synchronize()
        trained = time.monotonic() - start
        metrics = {k: measure(model, data) for k, data in diagnostics.items()}
        metrics["history"] = measure(model, history[0], history[2])
        torch.cuda.synchronize()
        if sources() != stamp:
            raise ValueError("Code or configuration changed")
        record = dict(kind=kind, seed=seed, round=n, train_seconds=trained, online=online, metrics=metrics)
        temp = path.with_suffix(".partial")
        with temp.open("wb") as stream:
            torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), info=record), stream)
        temp.rename(path)
        save(receipt, dict(record, sha256=sha(path), sources=stamp))
        log("progress.jsonl", dict(record, seconds=time.monotonic()-start,
                                   peak=torch.cuda.max_memory_allocated(), at=time.time()))


def run(probe):
    start, cpu = time.monotonic(), time.process_time()
    completed = False
    setup()
    stamp = sources()
    spec = read_cache()
    try:
        print("Loading", time.time(), torch.cuda.get_device_name(), flush=True)
        raw = cached("train", spec)
        monitors = {name: cached(name, spec) for name in spec["diagnostics"]}
        history = historical(read(spec["normalizer"]))
        if probe:
            for kind in KINDS:
                train(SEEDS[0], kind, raw, monitors, history, stamp, True)
            print("population diagnostic", measure(make_model("population", SEEDS[0]),
                                                    monitors["train_monitor"]), flush=True)
        else:
            for i, seed in enumerate(SEEDS):
                for kind in KINDS[i:] + KINDS[:i]:
                    train(seed, kind, raw, monitors, history, stamp)
        completed = True
    finally:
        log("training-costs.jsonl", dict(probe=probe, completed=completed, seconds=time.monotonic()-start,
            cpu=time.process_time()-cpu, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
            torch=torch.__version__, affinity=sorted(os.sched_getaffinity(0)), at=time.time()))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    run(parser.parse_args().probe)
