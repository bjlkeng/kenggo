"""Package the complete game as one HTML file plus optional static hosting files."""

from base64 import b64encode
from hashlib import sha256
from pathlib import Path
import json
import shutil

from kenggo.go import digest
from web.notices import check_dependencies, WEB, NOTICES


DIST = NOTICES.parent
OUTPUT = DIST.parent / "standalone"


def binary(path: Path):
    data = path.read_bytes()
    return {"data": b64encode(data).decode(), "sha256": sha256(data).hexdigest()}


def weights(name, expected):
    manifest = json.loads((DIST / f"{name}.json").read_text())
    file = binary(DIST / f"{expected}.bin")
    if manifest["sha256"] != expected or file["sha256"] != expected:
        raise ValueError(f"Unexpected {name} weights")
    return manifest | file


def page(*, profiles=None, frontend=DIST, joint_policy=None):
    check_dependencies()
    if bool(profiles and profiles.get("joint")) != (joint_policy is not None):
        raise ValueError("Joint profiles need their own policy")
    if joint_policy is not None:
        policy = joint_policy
        checkpoint = "15feae97d0822d1e4f3b7b5f2ab2e8e16b8dd7a47c10d63a2bd03264cea4117e"
        if policy["sha256"] != "4c22e990af647ad6e5f49fed136baec61402018c0dfbfb7dd33f99c76203d534":
            raise ValueError("Unexpected joint policy weights")
    else:
        policy = weights("policy", "f2321054ce01431d44ccb6d1b6af251d2a8ded94a6bca24a233918fbc8ea54fc")
        checkpoint = "73c56a9961bae458423646cef66e55ead8c804d8861956ebece16ffe4173fb95"
    lead = weights("lead", "7fd288455337ef55549acfa31bee74b4b908bf16caf9a5ad02827583864fee95")
    if (policy["checkpoint"] != checkpoint or
            digest(policy["normalizer"]) != "a43bfd16c04b854d8a97b6db559c7eb2103ee95c76a763b7878430c912b77c72"):
        raise ValueError("Unexpected checkpoint or fitted scalar normalizer")
    assets = dict(policy=policy, lead=lead, features=binary(DIST / "features.wasm"), licenses=NOTICES.read_text())
    if profiles is not None:
        assets["profiles"] = profiles
    embedded = json.dumps(assets, separators=(",", ":")).replace("<", "\\u003c")
    script, = (frontend / "assets").glob("*.js")
    styles, = (frontend / "assets").glob("*.css")
    js = script.read_text().replace("</script", "<\\/script")
    pin = b64encode(sha256(js.encode()).digest()).decode()
    csp = (f"default-src 'none'; script-src 'sha256-{pin}' 'wasm-unsafe-eval'; worker-src blob: 'self'; "
           "style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'")
    html = (frontend / "index.html").read_text()
    icon = 'data:image/svg+xml;base64,' + binary(frontend / "mark.svg")["data"]
    substitutions = {
        '<title>': f'<meta http-equiv="Content-Security-Policy" content="{csp}">\n    <title>',
        'href="/mark.svg"': f'href="{icon}"',
        'src="/mark.svg"': f'src="{icon}"',
        f'<script type="module" crossorigin src="/assets/{script.name}"></script>': '',
        f'<link rel="stylesheet" crossorigin href="/assets/{styles.name}">': f'<style>{styles.read_text()}</style>',
        '</body>': (f'<script type="application/json" id="assets">{embedded}</script>\n'
                    f'    <script type="module">{js}</script>\n  </body>'),
    }
    for key, value in substitutions.items():
        if html.count(key) != 1:
            raise ValueError(f"Unexpected build output for {key}")
        html = html.replace(key, value)
    return html.encode()


def bundle():
    html = page()
    revision = sha256(html).hexdigest()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "KengGo.html"):
        (OUTPUT / name).write_bytes(html)
    shutil.copyfile(NOTICES, OUTPUT / "licenses.txt")
    (OUTPUT / "sw.js").write_text((WEB / "sw.js").read_text().replace("BUILD_HASH", revision))
    print(f"KengGo.html {revision}  {len(html):,} bytes")


if __name__ == "__main__":
    bundle()
