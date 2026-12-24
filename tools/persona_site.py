"""Build only the local pilot. The ordinary web bundle never imports the experiment."""

from hashlib import sha256
import json
import os
import shutil
import subprocess

from tools.persona_data import OUT, load
from tools.persona_score import verify
from web.bundle import NOTICES, WEB, page


TRAITS = [
    ("Star points", "4-4 points in the first 20 moves"),
    ("3-4 openings", "3-4 points in the first 20 moves"),
    ("Low lines", "lines 1–3 in the first 60 moves"),
    ("Contact", "points touching an opponent stone on moves 21–180"),
    ("Tenuki", "points far from the last move on moves 21–180"),
]


def profiles():
    verify()
    params = load("profiles.json")
    ranks = {}
    for item in load("groups.json")["training"]:
        rank = item["rank"]
        ranks[rank] = {"default": dict(label="Default · Shared policy", weights=params["default"],
                                       detail="The trained default without a style adjustment. Unrated.")}
        for j, letter in enumerate("ABCDEFGHIJ"):
            short, long = TRAITS[j // 2]
            direction = "Less" if j % 2 else "More"
            count = item["sizes"][j]
            detail = (f"Based on {count} games at this level with {direction.lower()} play on {long}. "
                      "Shared style. Unrated.")
            ranks[rank][letter] = dict(label=f"{letter} · {short} · {direction.lower()}", detail=detail,
                                       weights=params["styles"][j])
    digest = sha256(json.dumps(ranks, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return dict(id=digest, ranks=ranks)


def build(pack, directory, *, joint_policy=None):
    frontend = (directory / "frontend").resolve()
    subprocess.run(["node_modules/.bin/tsc", "--noEmit"], cwd=WEB, check=True)
    subprocess.run(["node_modules/.bin/vite", "build", "--outDir", frontend, "--emptyOutDir"],
                   cwd=WEB, check=True)
    html = page(profiles=pack, frontend=frontend, joint_policy=joint_policy)
    output = directory / "site"
    output.mkdir(exist_ok=True)
    revision = sha256(html).hexdigest()
    for name in ("index.html", "KengGo.html"):
        (output / name).write_bytes(html)
    shutil.copyfile(NOTICES, output / "licenses.txt")
    (output / "sw.js").write_text((WEB / "sw.js").read_text().replace("BUILD_HASH", revision))
    print(pack["id"], revision, len(html))


if __name__ == "__main__":
    os.umask(0o077)
    build(profiles(), OUT)
