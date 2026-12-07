#!/usr/bin/env bash
# Launch the Kokoro Speak daemon from this repo, with CUDA libraries from the
# venv's NVIDIA wheels on LD_LIBRARY_PATH (onnxruntime-gpu needs libcudart;
# without this the import fails — the old nohup launch path died exactly so).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SHARE="${KOKORO_SPEAK_HOME:-${HOME}/.local/share/kokoro-speak}"
VENV="${SHARE}/.venv"
PY="${VENV}/bin/python"

if [[ ! -x "${PY}" ]]; then
  echo "kokoro-speak: venv missing at ${VENV} — run install.sh" >&2
  exit 1
fi

SITE="$("${PY}" -c 'import site; print(site.getsitepackages()[0])')"
lib_dirs=()
while IFS= read -r d; do
  lib_dirs+=("$d")
done < <(find "${SITE}/nvidia" -type d -name lib 2>/dev/null | sort)
if ((${#lib_dirs[@]})); then
  export LD_LIBRARY_PATH="$(IFS=:; echo "${lib_dirs[*]}")${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

export PYTHONPATH="${REPO}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
# KOKORO_FORCE_CPU=1 skips CUDA entirely (debugging)
exec "${PY}" -m kokoro_speak.daemon
