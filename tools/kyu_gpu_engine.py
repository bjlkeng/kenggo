"""Prepare the CUDA KataGo referee used by the cross-rank timing probe."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

from kenggo.checkpoints import file_hash
from kenggo.katago_referee import CUDA_PROFILE, KataGoReferee, Profile


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/kyu-selfplay-preflight-engine"
OUTPUT = ROOT / "runs/e4-cross-rank-preflight-2026-12-05/engine"
RUNTIME = CACHE / "cuda-runtime"
ARCHIVE_URL = ("https://github.com/lightvector/KataGo/releases/download/v1.18.1/"
               "katago-v1.18.1-cuda13.2-cudnn9.24.0-linux-x64.zip")
ARCHIVE_SHA256 = "7294a8d0717726d7a8cc33015d2eca71496cfbef6c0fbb69e5f30d6711f9f689"
PROFILE_SHA256 = "ad174588ea75d60a38cdb2991f6569205e8d8dcd5823c0e6284531a5ab04cb0d"
OLD_PROFILE_SHA256 = "2831d93dfbba8713a7e3fb00a1318bd4024ae9defd8032e39737f807ee4a1be4"
CONFIG = OUTPUT / "katago-cuda.cfg"
PROFILE = OUTPUT / "profile-v1.json"
MODEL = ROOT / ".cache/katago-referee/kata1-b10c128-s1141046784-d204142634.txt.gz"
NATIVE = ROOT / ".cache/katago-reference/katago-reference"


def gpu_referee(*, trace_sink=None):
    """Open the pinned FP32 engine. Both empirical decisions and one-visit queries verify its CUDA startup."""
    profile = Profile.load(PROFILE, PROFILE_SHA256)
    return KataGoReferee(profile, engine=RUNTIME / "usr/bin/katago", model=MODEL, native=NATIVE,
                         config=CONFIG, runtime_root=RUNTIME, trace_sink=trace_sink)


def _prepare_runtime(archive, directory):
    if file_hash(archive) != ARCHIVE_SHA256:
        raise ValueError(f"Expected the KataGo 1.18.1 CUDA release archive from {ARCHIVE_URL}")
    appimage = directory / "katago.AppImage"
    with zipfile.ZipFile(archive) as source, source.open("katago") as member, appimage.open("xb") as target:
        shutil.copyfileobj(member, target)
    runtime = directory / "cuda-runtime"
    subprocess.run(["unsquashfs", "-no-xattrs", "-processors", "1", "-d", runtime,
                    "-offset", "944632", appimage, "usr/bin/katago", "usr/lib"], check=True, timeout=90)
    nvidia = ROOT / ".cache/venvs/cuda/lib/python3.12/site-packages/nvidia"
    libraries = list((nvidia / "cudnn/lib").glob("libcudnn*.so.9"))
    libraries.extend(nvidia / "cu13/lib" / name for name in
                     ("libcublas.so.13", "libcublasLt.so.13", "libcudart.so.13", "libnvrtc.so.13",
                      "libnvrtc-builtins.so.13.2", "libnvJitLink.so.13"))
    (runtime / "cuda-libs").mkdir()
    for library in libraries:
        destination = runtime / "cuda-libs" / library.name
        try:
            os.link(library, destination)
        except OSError:
            shutil.copyfile(library, destination)
    return runtime


def prepare(archive):
    """Materialize or verify the release artifacts without executing a neural prediction."""
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if PROFILE.exists():
        with gpu_referee():
            return
    with tempfile.TemporaryDirectory(dir=CACHE) as work:
        directory = Path(work)
        runtime = RUNTIME if RUNTIME.exists() else _prepare_runtime(archive, directory)
        old = Profile.load(ROOT / "manifests/e1_katago_referee_profile_v2.json", OLD_PROFILE_SHA256).data
        config = directory / CONFIG.name
        base = ROOT / "configs/katago_referee_v1.cfg"
        if file_hash(base) != old["artifacts"]["config"]:
            raise ValueError("The original analysis configuration differs from the CPU profile")
        config.write_bytes(base.read_bytes() + b"cudaDeviceToUse = 0\ncudaUseFP16 = false\n")
        old.update(schema=CUDA_PROFILE, profile_id="katago_b10_cuda_fp32_32_128_v1",
                   engine_version="KataGo v1.18.1;92ee95c0a4b25fec214da00951ab69e97e207729;CUDA",
                   cuda_device_name="NVIDIA GeForce RTX 3090", library_dirs=["usr/lib", "cuda-libs"])
        old["artifacts"].update(engine=file_hash(runtime / "usr/bin/katago"), config=file_hash(config))
        old["runtime_files"] = {path.relative_to(runtime).as_posix(): file_hash(path)
                                for lib in old["library_dirs"] for path in (runtime / lib).iterdir()}
        profile = directory / PROFILE.name
        profile.write_text(json.dumps(old, sort_keys=True, indent=2) + "\n")
        pinned = Profile.load(profile, PROFILE_SHA256)
        with KataGoReferee(pinned, engine=runtime / "usr/bin/katago", model=MODEL, config=config,
                           native=NATIVE, runtime_root=runtime):
            pass
        if runtime != RUNTIME:
            runtime.rename(RUNTIME)
        if CONFIG.exists():
            if CONFIG.read_bytes() != config.read_bytes():
                raise ValueError("The destination already contains a different configuration")
        else:
            os.link(config, CONFIG)
        os.link(profile, PROFILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help=f"download {ARCHIVE_URL} and supply its local path")
    prepare(parser.parse_args().archive)
    print(PROFILE, PROFILE_SHA256)
