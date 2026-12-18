"""Check the reviewed play dependencies and assemble notices for the release."""

from hashlib import sha256
from importlib.metadata import distributions
from pathlib import Path
import json
import sys


WEB = Path(__file__).resolve().parent
NOTICES = WEB.parent / "dist/play/licenses.txt"
NETWORK = WEB / "licenses/katago-network.txt"
PERMISSIVE = {"Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "MIT", "PSF-2.0"}

# Review bundled code too. The previous NumPy wheel included LGPL libquadmath.
REVIEWED = {
    "package-lock.json": "326fa45279d81d833d574316a2cd50870631ce9e11d7e72052e69caa4d12b28c",
    "uv.lock": "cf54fe9e75717d03087b78b58a263b0ebcc2cf4c3ff12feac97e0f7bf96fadb7",
    "licenses/katago-network.txt": "df70dbe5dbbd09390f1f90880fff5fabc581b55790b3c058639ecd16a22532d4",
    "licenses/service.txt": "56221665e990983a9e62c0f138f68d64283b401328db9ac3f5e5347a3112224d",
    "licenses/sgfmill.txt": "b112a71d7305a4ecb72b9bc09e0fc72667c47fc142c88d96b44851d9e1dec648",
}
REVIEWED_NATIVE = {
    "pydantic_core/_pydantic_core.cpython-312-x86_64-linux-gnu.so":
        "5a4a3db332322933011ec4f09f465550a5688d0a57a96ddcfb9eef0818a9f9ed",
}


def check_dependencies(root=WEB):
    for name, expected in REVIEWED.items():
        if sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Review third-party terms before updating {name}")
    for path, pkg in json.loads((root / "package-lock.json").read_text())["packages"].items():
        if path and pkg.get("license") not in PERMISSIVE:
            raise ValueError(f"Unapproved license for {path}")


def append(*sections):
    with NOTICES.open("a", encoding="utf-8") as out:
        for section in sections:
            out.write("\n\n" + section.strip() + "\n")


def browser_notices():
    # Vite's main bundle report omits the worker and generated helpers.
    modules = WEB / "node_modules"
    append(
        "## KengGo application code",
        (WEB.parent / "LICENSE").read_text(),
        "## WebGL worker\n\n"
        "@tensorflow/tfjs-core, @tensorflow/tfjs-backend-webgl and shared code from "
        "@tensorflow/tfjs-backend-cpu 4.22.0\nCopyright 2017–2024 Google LLC and Google Inc.\n"
        "long 4.0.0 by Daniel Wirtz\n"
        "These packages and idb-keyval use the Apache License, Version 2.0.",
        (modules / "long/LICENSE").read_text(),
        "## seedrandom and Alea",
        (modules / "seedrandom/seedrandom.js").read_text().split("*/", 1)[0].removeprefix("/*"),
        (modules / "seedrandom/lib/alea.js").read_text().split("(function", 1)[0],
        "## Build helpers",
        (modules / "vite/LICENSE.md").read_text().split("# Licenses of bundled dependencies")[0],
        (modules / "rollup/LICENSE.md").read_text().split("# Licenses of bundled dependencies")[0],
        (modules / "esbuild/LICENSE.md").read_text(),
    )


def native_notices(cpp, license_text, revision, model, model_hash):
    if (revision != "fd0723fdbc0e9d82cf269c9630af8c27c57c07c4" or
            model_hash != "3d8a24697ba25fe4da39af4c2b6bd405907b0ad8295322f5a550fa2d8fe4a2f4"):
        raise ValueError("Review the source and network licenses for this KataGo version")
    header = (cpp / "external/nlohmann_json/json.hpp").read_text()
    sha = (cpp / "core/sha2.cpp").read_text()

    def comment(source, marker="/*"):
        start = source.index(marker)
        return source[start:source.index("*/", start) + 2]

    append(
        f"## KataGo search weights\n\n{model}\nSHA-256 {model_hash}\n"
        "https://katagotraining.org/network_license/\n\n"
        "KengGo converts the trunk and value head for WebGL and folds batch normalization.",
        NETWORK.read_text(),
        f"## KataGo position features\n\nhttps://github.com/lightvector/KataGo/tree/{revision}",
        license_text,
        "## SHA-2",
        comment(sha),
        "## JSON for Modern C++ 3.8.0\n\n"
        "The MIT license below also covers these components.\n"
        "Grisu2 — Copyright (c) 2009 Florian Loitsch.\n"
        "UTF-8 decoder — Copyright (c) 2008-2009 Bjoern Hoehrmann <bjoern@hoehrmann.de>",
        comment(header),
        "## Hedley",
        comment(header, "/* Hedley"),
    )


def service_notices():
    native = {}
    for package in sorted(distributions(), key=lambda p: p.name):
        license_id = package.metadata.get("License-Expression") or package.metadata.get("License")
        if license_id not in PERMISSIVE:
            raise ValueError(f"Unapproved license for {package.name}: {license_id}")
        files = []
        for f in package.files:
            if f.name.lower().startswith(("license", "licence", "notice", "copying")):
                files.append(package.locate_file(f))
            if f.suffix in (".so", ".a", ".pyd", ".dll", ".dylib") or ".so." in f.name:
                native[str(f)] = sha256(package.locate_file(f).read_bytes()).hexdigest()
        if package.name == "sgfmill":
            files.append(WEB / "licenses/sgfmill.txt")
        if not files:
            raise ValueError(f"Missing license text for {package.name}")
        append(f"## {package.name} {package.version} ({license_id})", *(f.read_text() for f in files))
    if native != REVIEWED_NATIVE:
        raise ValueError("Review native libraries and their bundled dependencies before deploying")
    append((WEB / "licenses/service.txt").read_text())


if __name__ == "__main__":
    check_dependencies()
    if sys.argv[1:] == ["browser"]:
        browser_notices()
    elif sys.argv[1:] == ["service"]:
        service_notices()
    elif sys.argv[1:]:
        raise SystemExit("Expected browser or service")
