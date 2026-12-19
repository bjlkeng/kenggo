#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  ""|--build-only|--file-host) ;;
  *) echo "Usage: bash web/install.sh [--build-only|--file-host]" >&2; exit 2 ;;
esac
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
python3 web/notices.py
npm --prefix web ci --ignore-scripts
npm --prefix web run build
OMP_NUM_THREADS=1 uv run --locked python web/export.py
OMP_NUM_THREADS=1 uv run --locked python -m web.build_search
uv run --locked python -m web.bundle
npm --prefix web test
uv run --locked python -m unittest discover -s web/tests -v
uv run --locked python web/tests/check_sgf.py
if [[ ${1:-} == --build-only ]]; then exit 0; fi

base="$HOME/.local/share/kenggo-play"
mkdir -p "$base"
release=$(mktemp -d "$base/static.XXXXXXXX")
cp dist/standalone/{index.html,KengGo.html,licenses.txt,sw.js} "$release/"
ln -sT "$release" "$release.next"
mv -Tf "$release.next" "$base/site"
echo "Static site at $base/site"

if [[ ${1:-} == --file-host ]]; then
  mkdir -p "$HOME/.config/systemd/user"
  install -m 644 web/kenggo-static.service "$HOME/.config/systemd/user/"
  systemctl --user daemon-reload
  if systemctl --user cat kenggo-play.service &>/dev/null; then
    systemctl --user disable --now kenggo-play.service
  fi
  systemctl --user enable --now kenggo-static.service
  curl --retry 10 --retry-connrefused --retry-delay 1 -fsS http://127.0.0.1:8031/ | cmp - "$release/index.html"
  echo "Static downloads on 127.0.0.1:8031"
fi
