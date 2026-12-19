"""Build the search feature module with the pinned Linux x86-64 Emscripten SDK."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os
import re
import shutil
import subprocess
import tarfile

from tools import build_katago_reference as reference
from web.export import ROOT, DIST
from web.notices import append


REVISION = "aaa43392544d695232b70eda706d751f18980c2a"
SHA256 = "5f1565fe45a1223cedf3b0300f5089c2c64954d2895b2aaedc85043c719be965"
URL = f"https://storage.googleapis.com/webassembly/emscripten-releases-builds/linux/{REVISION}/wasm-binaries.tar.xz"
CACHE = ROOT / ".cache/play/serverless"


def compiler():
    CACHE.mkdir(exist_ok=True, parents=True)
    archive = CACHE / "emsdk-4.0.23.tar.xz"
    if not archive.exists():
        subprocess.run(["curl", "--retry", "3", "-fLsS", URL, "-o", archive.with_suffix(".part")], check=True)
        archive.with_suffix(".part").rename(archive)
    if reference.sha256(archive) != SHA256:
        raise ValueError(f"Unexpected Emscripten archive at {archive}")
    sdk = CACHE / REVISION
    if not sdk.exists():
        with TemporaryDirectory(dir=CACHE) as temp, tarfile.open(archive) as source:
            source.extractall(temp, filter="data")
            (Path(temp) / "install").rename(sdk)
    config = sdk / ".emscripten"
    config.write_text(f"BINARYEN_ROOT = {str(sdk)!r}\nLLVM_ROOT = {str(sdk / 'bin')!r}\n"
                      f"NODE_JS = {shutil.which('node')!r}\n")
    return sdk / "emscripten", config


def build_wasm(cpp):
    em, config = compiler()
    subprocess.run([
        em / "em++", "-std=c++17", "-O3", "-flto", "-DNDEBUG", f"-ffile-prefix-map={cpp}=cpp", "-I", cpp,
        ROOT / "web/features.cpp", cpp / "neuralnet/nninputs.cpp",
        *(cpp / name for name in reference.SOURCES),
        "--no-entry", "-sSTANDALONE_WASM=1", "-sSTACK_SIZE=2097152", "-sFILESYSTEM=0",
        f"-Wl,--why-extract={CACHE / 'linked.tsv'}",
        "-sMALLOC=emmalloc", "-Wl,--export=moves", "-Wl,--export=encode", "-o", DIST / "features.wasm",
    ], env=dict(os.environ, EM_CONFIG=str(config), EMCC_CORES="3", BINARYEN_CORES="3"),
        check=True, timeout=reference.MAX_BUILD_SECONDS)
    lib = em / "system/lib"
    math_headers = dict.fromkeys(
        header for path in sorted((lib / "libc/musl/src/math").glob("*.c"))
        for header in re.findall(r"/\*.*?\*/", path.read_text(), flags=re.DOTALL)
        if "copyright" in header.lower()
    )
    append(
        "## Emscripten 4.0.23",
        *(f"Copyright {year} The Emscripten Authors. All rights reserved."
          for year in (2018, 2019, 2020, 2021, 2022, 2023, 2025)),
        (em / "LICENSE").read_text(), (em / "AUTHORS").read_text(),
        "## musl", (lib / "libc/musl/COPYRIGHT").read_text(),
        "## Additional musl math notices", *math_headers,
        "## LLVM runtime libraries (compiler-rt, libc++, libc++abi, libunwind and LLVM libc)",
        *dict.fromkeys((lib / name / "LICENSE.TXT").read_text()
                       for name in ("compiler-rt", "libcxx", "libcxxabi", "libunwind", "llvm-libc")),
    )
