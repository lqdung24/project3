#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
mkdir -p build
case "${1:-build}" in
  build)
    if [[ -x .tools/tectonic ]]; then
      .tools/tectonic --keep-logs --print --synctex --outdir build main.tex
    elif command -v tectonic >/dev/null 2>&1; then
      tectonic --keep-logs --print --synctex --outdir build main.tex
    elif command -v xelatex >/dev/null 2>&1; then
      xelatex -file-line-error -synctex=1 -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
      xelatex -file-line-error -synctex=1 -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
    else
      echo 'Cần Tectonic hoặc XeLaTeX. Xem README.md.' >&2
      exit 1
    fi
    ;;
  *)
    echo 'Cách dùng: bash build.sh' >&2
    exit 2
    ;;
esac
