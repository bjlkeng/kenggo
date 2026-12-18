"""Build KataGo's input encoder and export the pinned v8 lead network for WebGL."""

from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import hashlib
import json
import subprocess
import tarfile

import numpy as np

from kenggo.checkpoints import read_json
from tools import build_katago_reference as reference
from web.export import DIST, PIN, ROOT, SOURCE
from web.notices import NETWORK, native_notices


MODEL = ".cache/katago-referee/kata1-b10c128-s1141046784-d204142634.txt.gz"


def build_encoder(model_hash):
    archive = ROOT / ".cache/katago-reference/source.tar.gz"
    reference.fetch_archive(archive, offline=True, evidence={})
    with TemporaryDirectory() as work:
        cpp = Path(work) / "cpp"
        reference.extract_source(archive, Path(work), {})
        (cpp / "neuralnet").mkdir()
        with tarfile.open(archive) as source:
            def read(name):
                return source.extractfile(f"KataGo-{reference.COMMIT}/{name}").read()

            for name in ("nninputs.h", "nninputs.cpp"):
                (cpp / "neuralnet" / name).write_bytes(read("cpp/neuralnet/" + name))
            native_notices(cpp, read("LICENSE").decode(), reference.COMMIT, Path(MODEL).name, model_hash)
        subprocess.run([
            "g++", "-std=c++17", "-O2", "-pthread", "-I", cpp,
            ROOT / "web/features.cpp", cpp / "neuralnet/nninputs.cpp",
            *(cpp / name for name in reference.SOURCES), "-o", DIST.parent / "kenggo-features",
        ], check=True, timeout=reference.MAX_BUILD_SECONDS)


def export_lead(files):
    model = ROOT / MODEL
    if reference.sha256(model) != files[MODEL]:
        raise ValueError("The KataGo lead model differs from the E4 pin")
    with gzip.open(model, "rt") as stream:
        lines = stream.read().splitlines()
    tensors = {}

    def numbers(first, count):
        return np.fromstring(" ".join(lines[first:first+count]), dtype="<f4", sep=" ")

    def conv(name):
        start = lines.index(name) + 1
        shape = tuple(map(int, lines[start:start+4]))
        tensors[name] = numbers(start + 6, shape[0]).reshape(shape)

    def linear(name):
        start = lines.index(name) + 1
        rows, cols = map(int, lines[start:start+2])
        tensors[name] = numbers(start + 2, rows).reshape(rows, cols)

    def norm(name):
        start = lines.index(name) + 1
        eps = float(lines[start + 1])
        mean = numbers(start + 4, 1)
        variance = numbers(start + 5, 1)
        scaled = int(lines[start + 2])
        gamma = numbers(start + 6, 1) if scaled else 1
        scale = gamma / np.sqrt(variance + eps)
        tensors[name + "/scale"] = scale
        tensors[name + "/bias"] = numbers(start + 6 + scaled, 1) - mean * scale

    conv("conv1")
    linear("ginputw")
    for i in range(1, 11):
        block = f"rconv{i}/"
        norm(block + "norm1")
        if i in (5, 8):
            conv(block + "w1a")
            conv(block + "w1b")
            norm(block + "norm1b")
            linear(block + "w1r")
        else:
            conv(block + "w1")
        norm(block + "norm2")
        conv(block + "w2")
    norm("trunk/norm")
    conv("v1/w")
    norm("v1/norm")
    for head in ("v2", "v3", "sv3"):
        linear(head + "/w")
        bias = head + "/b"
        tensors[bias] = numbers(lines.index(bias) + 2, 1)
    data = b"".join(t.astype("<f4", copy=False).tobytes() for t in tensors.values())
    digest = hashlib.sha256(data).hexdigest()
    (DIST / f"{digest}.bin").write_bytes(data)
    (DIST / "lead.json").write_text(json.dumps({
        "sha256": digest, "model": files[MODEL], "license": NETWORK.read_text(),
        "shapes": {name: t.shape for name, t in tensors.items()},
    }))
    print(f"Lead {digest}  {len(data):,} bytes")


if __name__ == "__main__":
    files = read_json(SOURCE, PIN)["model_and_engines"]["human_inputs"]["files"]
    export_lead(files)
    build_encoder(files[MODEL])
