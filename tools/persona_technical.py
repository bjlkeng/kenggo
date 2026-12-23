"""Read the sealed profile pilot and export an offline technical report. No model runs."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from kenggo.learning_review import insert
from tools import persona_data as source
from tools.persona_individual import OUT, load, verify
from tools.persona_policy import file_hash, player_id, shifted
from tools.persona_review import PRIOR, PRIOR_HASH
from tools.persona_score import summarize

DEST = Path("runs/e3-anonymous-technical-2026-12-23")
TEMPLATE = Path(__file__).with_suffix(".html")
NAMES = ("Corner", "4-4", "3-4", "3-3", "Low line", "High line", "Contact", "Invasion", "Tenuki")
COUNT = 120
# The commentary and monitoring results refer to one sealed study.
STUDY = {
    OUT / "freeze.json": "fe513a438cd0fe2eaf62b73460a80aef2a49f3444056d77d1a2e359865e64ad3",
    OUT / "results.json": "79bf3a4639f5f1dc5c654db5c1daf377cc557f6b99454aa1a6eb9b03afb98f75",
    OUT / "games.json": "a6bf3f6414784f801c2c40a40bbe63bbd08c8544e6bc96c859eb096330d48140",
    OUT / "openings.json": "4f5a6c573311631196a99ffe38170aec47967f7b16bbe191587899b8704cad91",
    OUT / "resources.json": "fe753d80d85963e243ebc83788783471a7032a08797767c236a44290a539260a",
    OUT / "checked-tests.json": "65f68307cc66615780fd8b2d055ede7820db23fa1dd30a6371fe42135059ba27",
    OUT / "example.json": "10155fac3147fe0ac6dbe7ff5945b56e475040034ff76a3995ed9aa62ea66728",
    source.OUT / "curves.json": "313fc9eb65dc8f7f575bb699029569f60c7e129ad026dd2613b3e07def0b20f8",
}


def pca(x):
    center = x - x.mean(axis=0)
    u, s, v = np.linalg.svd(center, full_matrices=False)
    signs = np.sign(v[np.arange(len(v)), np.abs(v).argmax(axis=1)])
    return u * s * signs, s**2 / (s @ s)


def distances(x):
    d = np.sum((x[:, None] - x[None, :])**2, axis=-1)
    np.fill_diagonal(d, np.inf)
    return d


def affinity(x, perplexity):
    """Solve a bandwidth per point, then symmetrize the conditional probabilities."""
    if not 1 < perplexity < len(x):
        raise ValueError("Perplexity must lie between one and the sample size")
    d = distances(x)
    d -= d.min(axis=1, keepdims=True)
    lo, hi = np.full((len(x), 1), -30.), np.full((len(x), 1), 30.)
    for _ in range(50):
        mid = (lo + hi) / 2
        p = np.exp(-np.exp(mid) * d)
        p /= p.sum(axis=1, keepdims=True)
        entropy = -(p * np.log(np.maximum(p, 1e-300))).sum(axis=1, keepdims=True)
        lo = np.where(entropy > np.log(perplexity), mid, lo)
        hi = np.where(entropy > np.log(perplexity), hi, mid)
    if not np.allclose(entropy, np.log(perplexity), atol=1e-6):
        raise ValueError("Perplexity could not be matched")
    return (p + p.T) / (2 * len(x))


def tsne(x):
    """Small exact t-SNE. Only the 120 saved codes enter this visualization."""
    p = affinity(x, 20)
    y = np.random.default_rng(source.SEED).normal(0, 1e-4, (len(x), 2))
    velocity = np.zeros_like(y)
    gains = np.ones_like(y)
    for step in range(750):
        inv = 1 / (1 + distances(y))
        q = inv / inv.sum()
        diff = ((4 if step < 150 else 1) * p - q) * inv
        grad = 4 * (diff.sum(axis=1, keepdims=True) * y - diff @ y)
        gains = np.where(np.sign(grad) != np.sign(velocity), gains + .2, np.maximum(.01, .8*gains))
        velocity = (.5 if step < 150 else .8) * velocity - 20 * gains * grad
        y += velocity
        y -= y.mean(axis=0)
    return y


def residual(x):
    groups = x.reshape(12, -1)
    return (groups - groups.mean(axis=1, keepdims=True)).reshape(x.shape)


def correlation(x, y):
    return float(np.corrcoef(residual(x), residual(y))[0, 1])


def neighbors(x):
    return distances(x).argsort(axis=1)[:, :5]


def retention(x, points):
    return np.mean([len(set(a) & set(b)) / 5 for a, b in zip(neighbors(x), neighbors(points))])


def later_counts(data):
    """Apply the first nine history definitions to stored target placements, excluding passes."""
    use = (data["target"] < 361) & (data["scalars"][:, 5] < 180)
    action = data["target"][use]
    ply = data["scalars"][use, 5]
    last = data["history_actions"][use, -1]
    r, c = np.divmod(action, 19)
    x, y = np.sort([10 - np.abs(r-9), 10 - np.abs(c-9)], axis=0)
    opening = ply < 20
    middle = ply >= 20
    d = np.maximum(abs(r - last//19), abs(c - last%19))
    board = np.pad(data["board"][use, :2], ((0, 0), (0, 0), (3, 3), (3, 3)))
    i = np.arange(len(action))
    contact = (board[i, 1, r+2, c+3] | board[i, 1, r+4, c+3] |
               board[i, 1, r+3, c+2] | board[i, 1, r+3, c+4])
    local = np.lib.stride_tricks.sliding_window_view(board, (7, 7), axis=(2, 3))[i, :, r, c]
    invasion = (local[:, 1].sum((1, 2)) >= 3) & ~local[:, 0].any((1, 2))
    masks = [opening] * 4 + [ply < 60] * 2 + [middle] * 2 + [middle & (last >= 0) & (last < 361)]
    flags = [y <= 6, (x == 4) & (y == 4), (x == 3) & (y == 4), (x == 3) & (y == 3),
             x <= 3, x >= 5, contact, invasion, d >= 7]
    return np.array([[int((m & f).sum()), int(m.sum())] for m, f in zip(masks, flags)])


def observations():
    spec = source.load("evaluation.json")
    result = []
    for i, pin in enumerate(spec["pins"]):
        path = source.OUT / "evaluation" / f"{i}.npz"
        if file_hash(path) != pin:
            raise ValueError("Changed observation file")
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(np.bincount(data["game"]), [g["moves"] for g in spec["games"][i]]):
                raise ValueError("Mismatched observation counts")
            result.append(later_counts(data))
    return np.array(result)


def ordered_vectors(saved):
    matrix = np.empty((COUNT, 8))
    for name, adapted in (("known", False), ("new", True)):
        z = saved[name][40].numpy()
        if z.shape != (60, 8) or not np.isfinite(z).all():
            raise ValueError("Incomplete historical profiles")
        for j, vector in enumerate(z):
            matrix[player_id(j, adapted)] = vector
    return matrix


def label(i):
    return f"{12 - i//10}k {chr(65 + i%10)}"


def account_summary(games, results):
    output, sensitivity = {}, []
    for name, rows in games.items():
        if summarize(rows) != results[name]:
            raise ValueError("Changed paired metrics")
        groups = {}
        for j, r in enumerate(rows):
            i = player_id(j//10, name == "new")
            if r["player"] != i or r["game"] != j%10 or r["rank"] != label(i).split()[0]:
                raise ValueError("Changed cohort or order")
            groups.setdefault(i, []).append(r)
        gains, counts = [], []
        for i, group in groups.items():
            metrics = {k: np.mean([r["metrics"][k] for r in group], axis=0).tolist()
                       for k in group[0]["metrics"]}
            moves = [r["moves"] for r in group]
            delta = [r["metrics"]["default"][0] - r["metrics"]["correct"][0] for r in group]
            output[i] = dict(metrics=metrics, moves=moves, deltas=delta, other=label(shifted(i)))
            counts.append(moves)
            gains.append(delta)
        weights = np.array(counts)
        gain = np.array(gains)
        keep = weights >= 20
        if not keep.any(1).all():
            raise ValueError("Empty sensitivity cohort")
        sensitivity.append(dict(group=name, median=np.median(gain.mean(1)),
                                pooled=np.average(gain, weights=weights), removed=int((~keep).sum()),
                                filtered=((gain*keep).sum(1)/keep.sum(1)).mean()))
    return output, sensitivity


def profiles(accounts, signal):
    saved = torch.load(OUT / "embeddings.pt", map_location="cpu", weights_only=True)
    x = ordered_vectors(saved)
    pc, variance = pca(x)
    embedding = tsne(x)
    training = np.array(signal["tallies"]).reshape(COUNT, 2, 10, 2).sum(1)[:, :9]
    later = observations()
    if training.shape != later.shape or (later[:, :, 1] == 0).any():
        raise ValueError("Incomplete player statistics")
    h, e = [v[:, :, 0] / v[:, :, 1] for v in (training, later)]
    if not np.allclose(h, np.array(signal["rates"])[:, :9]):
        raise ValueError("Incorrect history feature order")
    opening = load("openings.json")
    probs = np.array([[opening[label(i).split()[0]][label(i)[-1]][k] for k in ("star", "komoku")]
                      for i in range(COUNT)])
    nearest = neighbors(x)
    players = [dict(id=label(i), rank=12-i//10, code=label(i)[-1], known=i%10<5,
                    xy=pc[i, :2].tolist(), tsne=embedding[i].tolist(), near=nearest[i].tolist(),
                    earlier=training[i].tolist(), later=later[i].tolist(), opening=probs[i].tolist(),
                    **accounts[i]) for i in range(COUNT)]
    traits = [dict(name=tag, repeat=signal["correlations"][tag],
                   transfer=correlation(h[:, j], e[:, j]),
                   axes=[[correlation(pc[:, a], m[:, j]) for m in (h, e)] for a in (0, 1)])
              for j, tag in enumerate(NAMES)]
    if len(np.unique(x, axis=0)) != COUNT:
        raise ValueError("Duplicate profiles")
    cohort = {}
    for name, adapted in (("known", False), ("new", True)):
        keep = (np.arange(COUNT) % 10 >= 5) == adapted
        cohort[name] = [correlation(a[keep], b[keep]) for a, b in (
            (probs[:, 0], e[:, 1]), (probs[:, 1], e[:, 2]), (pc[:, 0], e[:, 1]),
            (pc[:, 1], e[:, 6]), (pc[:, 1], e[:, 8]))]
    return dict(players=players, traits=traits, variance=variance.tolist(), cohort=cohort,
                retained=[retention(x, z) for z in (pc[:, :2], embedding)],
                policy=[[correlation(probs[:, a], m[:, a+1]) for m in (h, e)] for a in (0, 1)],
                openingSD=np.std(probs.reshape(12, 10, 2), axis=1).mean(0).tolist())


def validate_run():
    for path, expected in STUDY.items():
        if file_hash(path) != expected:
            raise ValueError(f"Changed study file {path}")
    verify()
    runs = load("results.json")
    if set(runs) != {"new", "known"} or sum(v["moves"] for v in runs.values()) != 124416:
        raise ValueError("Missing comparisons")
    curves = load("curves.json")
    if len(curves["epochs"]) != 11:
        raise ValueError("Incomplete learning record")
    for n, epoch in enumerate(curves["epochs"]):
        snapshot = torch.load(OUT / f"epoch-{n}.pt", map_location="cpu", weights_only=True)
        if snapshot["metrics"] != epoch or epoch["epoch"] != n:
            raise ValueError("Learning record differs from saved checkpoint")
    shape = json.loads(Path("dist/play/policy.json").read_text())
    if (shape["checkpoint"] != load("shared.json")["checkpoint"]
            or sum(int(np.prod(v)) for v in shape["shapes"].values()) != 2414226):
        raise ValueError("Changed browser model")
    accounts, sensitivity = account_summary(load("games.json"), runs)
    signal = source.load("signal.json")
    projection = profiles(accounts, signal)
    return dict(projection=projection, results=runs, curves=curves, adaptation=load("adaptation.json"),
                earlier=source.load("curves.json"), sensitivity=sensitivity,
                costs=load("resources.json")["individual"])


def build(directory=DEST):
    output = directory / "index.html"
    manifest = directory / "index.manifest.json"
    if output.exists() or manifest.exists():
        raise FileExistsError("Preserve sealed pages. Use a new output directory.")
    data = validate_run()
    raw = PRIOR.read_bytes()
    if sha256(raw).hexdigest() != PRIOR_HASH:
        raise ValueError("Changed earlier learning review")
    earlier = json.loads(re.search(r'id="learning-data" type="application/json">(.*?)</script>',
                                   raw.decode(), re.S)[1])
    files = [
        Path(__file__), TEMPLATE, PRIOR, Path("src/kenggo/learning_review.py"), Path("tools/learning_review.html"),
        Path("src/kenggo/learner.py"), Path("src/kenggo/encoding.py"), Path("dist/play/policy.json"),
        Path("web/src/game.ts"), Path("web/src/wide.json"), Path("web/src/policy.worker.ts"),
        Path("plan/e0_evaluation_protocol.md"), Path("plan/e4_step_tune_v1.md"),
        Path("reports/e4_step_tune_2026-12-21.md"), Path("reports/e2_rank_gap_scratch_2026-12-13.md"),
        Path("reports/e3_persona_individual_2026-12-23.md"),
        *[Path(f"tools/persona_{n}.py") for n in ("policy", "data", "score", "individual", "individual_site")],
        *[OUT / f"epoch-{n}.pt" for n in range(11)],
        *[OUT / n for n in ("embeddings.pt", "curves.json", "games.json", "adaptation.json", "results.json",
                            "shared.json", "freeze.json", "example.json", "resources.json", "openings.json",
                            "tailnet-browser.log", "checked-tests.json", "profiles.json")],
        *[source.OUT / n for n in ("curves.json", "freeze.json", "results.json", "history.json",
                                   "signal.json", "evaluation.json")],
    ]
    pins = {str(p): file_hash(p) for p in files}
    data["pins"] = {k: v for k, v in pins.items() if k.endswith(
        ("embeddings.pt", "policy.json", "games.json", "results.json", "curves.json", "signal.json",
         "persona_individual.py", "learner.py", "encoding.py", "step_tune_v1.md", "persona_technical.py"))}
    encoded = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = TEMPLATE.read_text()
    if template.count("__REPORT_DATA__") != 1:
        raise ValueError("Missing or duplicated report marker")
    page = insert(template.replace("__REPORT_DATA__", encoded), earlier)
    directory.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(page)
    with manifest.open("x") as file:
        json.dump(dict(sha256=file_hash(output), inputs=pins, base="abda3010fafdd2b69b245b047427130f20d40c83",
                       evaluation_shards=source.load("evaluation.json")["pins"],
                       note="Offline analysis of anonymous profiles. No new inference or training."), file, indent=2)
    print(output, file_hash(output))


if __name__ == "__main__":
    os.umask(0o077)
    build()
