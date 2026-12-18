#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
python3 web/notices.py
npm --prefix web ci --ignore-scripts
npm --prefix web run build
OMP_NUM_THREADS=1 uv run --locked python web/export.py
OMP_NUM_THREADS=1 uv run --locked python -m web.build_search

base="$HOME/.local/share/kenggo-play"
mkdir -p "$base" "$HOME/.config/systemd/user"
release=$(mktemp -d "$base/release.XXXXXXXX")
mkdir -p "$release"/{web,dist,src/kenggo}
cp web/{service.py,pyproject.toml,uv.lock} "$release/web/"
cp src/kenggo/{__init__,adjudication,go,kgs_source,match_sgf,rules_replay,sgf_audit}.py "$release/src/kenggo/"
uv sync --directory "$release/web" --locked --no-dev --python 3.12.13
"$release/web/.venv/bin/python" -I web/notices.py service
cp -r dist/play dist/kenggo-features "$release/dist/"
(cd "$release" && PYTHONPATH=src web/.venv/bin/python -c 'import web.service')
if [[ -L "$base/current" ]]; then
  ln -sfnT "$release" "$base/current"
else
  ln -sT "$release" "$base/current"
fi
install -m 644 web/kenggo-play.service "$HOME/.config/systemd/user/"
systemctl --user daemon-reload
systemctl --user enable kenggo-play.service
systemctl --user restart kenggo-play.service
curl --retry 10 --retry-connrefused --retry-delay 1 --fail --silent --show-error http://127.0.0.1:8031/ -o /dev/null
echo "KengGo is listening on 127.0.0.1:8031 from $release"
