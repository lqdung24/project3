#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if command -v tectonic >/dev/null 2>&1; then
    tectonic --keep-logs --print --synctex rl-mac-vi.tex
elif command -v xelatex >/dev/null 2>&1; then
    xelatex -file-line-error -synctex=1 -interaction=nonstopmode -halt-on-error rl-mac-vi.tex
    xelatex -file-line-error -synctex=1 -interaction=nonstopmode -halt-on-error rl-mac-vi.tex
elif [[ -x slides/.tools/tectonic ]]; then
    slides/.tools/tectonic --keep-logs --print --synctex rl-mac-vi.tex
elif [[ -x /tmp/opencode/tectonic ]]; then
    /tmp/opencode/tectonic --keep-logs --print --synctex rl-mac-vi.tex
else
    echo 'Cần cài Tectonic hoặc XeLaTeX để biên dịch bản tiếng Việt.' >&2
    exit 1
fi
