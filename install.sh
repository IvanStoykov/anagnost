#!/usr/bin/env bash
# Kokoro Speak installer — sets up everything, then calibrates for this machine.
#
#   ./install.sh                      full install + benchmark
#   ./install.sh --skip-calibrate     skip the benchmark (defaults are safe)
#   ./install.sh --no-wireplumber     don't touch PipeWire/WirePlumber config
#   ./install.sh --no-keybinding      don't set the Ctrl+Escape GNOME binding
#   ./install.sh --with-int8          also fetch the int8 model (CPU candidate)
#
# Idempotent: reuses an existing venv and already-downloaded models.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARE="${KOKORO_SPEAK_HOME:-${HOME}/.local/share/kokoro-speak}"
CONFIG_DIR="${HOME}/.config/kokoro-speak"
BIN_DIR="${HOME}/.local/bin"
UNIT_DIR="${HOME}/.config/systemd/user"
UNIT="kokoro-speak.service"
MODELS_DIR="${SHARE}/models"
VENV="${SHARE}/.venv"

DO_WIREPLUMBER=1
DO_KEYBINDING=1
DO_CALIBRATE=1
WITH_INT8=0
for arg in "$@"; do
  case "$arg" in
    --no-wireplumber) DO_WIREPLUMBER=0 ;;
    --no-keybinding) DO_KEYBINDING=0 ;;
    --skip-calibrate) DO_CALIBRATE=0 ;;
    --with-int8) WITH_INT8=1 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mwarning:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# --- 1. system packages -----------------------------------------------------
# Check capabilities, not package names; only sudo-install what's truly missing.
log "checking system capabilities"
missing=()
command -v python3 >/dev/null || missing+=(python3)
command -v curl >/dev/null || missing+=(curl)
command -v xclip >/dev/null || command -v xsel >/dev/null || command -v wl-paste >/dev/null \
  || missing+=(xclip)
/usr/bin/python3 -c "import gi" 2>/dev/null || missing+=(python3-gi gir1.2-gtk-3.0)
command -v espeak-ng >/dev/null || warn "espeak-ng not found (bundled espeak is used; fine)"
if [[ ! -x "${VENV}/bin/python" ]] && ! command -v uv >/dev/null; then
  python3 -m venv --help >/dev/null 2>&1 || missing+=(python3-venv)
fi
if ((${#missing[@]})); then
  if command -v apt-get >/dev/null; then
    log "installing: ${missing[*]}"
    sudo apt-get install -y "${missing[@]}"
  else
    die "missing packages and no apt-get: ${missing[*]}"
  fi
fi

# --- 2. GPU detection -------------------------------------------------------
NVIDIA=0
if command -v nvidia-smi >/dev/null && nvidia-smi -L 2>/dev/null | grep -q GPU; then
  NVIDIA=1
  log "NVIDIA GPU detected: $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
  log "no NVIDIA GPU — CPU-only install"
fi

# --- 3. python venv ---------------------------------------------------------
mkdir -p "$SHARE" "$MODELS_DIR" "$BIN_DIR" "$UNIT_DIR"
venv_ok=0
if [[ -x "${VENV}/bin/python" ]]; then
  SITE="$("${VENV}/bin/python" -c 'import site; print(site.getsitepackages()[0])' 2>/dev/null || true)"
  if [[ -n "${SITE:-}" ]]; then
    libs="$(find "${SITE}/nvidia" -type d -name lib 2>/dev/null | sort | tr '\n' ':')"
    if LD_LIBRARY_PATH="${libs}${LD_LIBRARY_PATH:-}" "${VENV}/bin/python" -c \
        "import kokoro_onnx, sounddevice, onnxruntime" 2>/dev/null; then
      venv_ok=1
      log "reusing existing venv"
    fi
  fi
fi

if [[ "$venv_ok" == 0 ]]; then
  log "creating venv"
  if command -v uv >/dev/null; then
    uv venv "$VENV"
    INSTALLER=(uv pip install --python "${VENV}/bin/python")
  else
    python3 -m venv "$VENV"
    INSTALLER=("${VENV}/bin/python" -m pip install)
  fi
  REQ="${REPO}/requirements.txt"
  [[ "$NVIDIA" == 1 ]] && REQ="${REPO}/requirements-nvidia.txt"
  log "installing python deps from $(basename "$REQ")"
  "${INSTALLER[@]}" -r "$REQ"
fi

# nvidia-ml-py is needed even on the reused venv (added after it was created)
if ! "${VENV}/bin/python" -c "import pynvml" 2>/dev/null; then
  log "adding nvidia-ml-py"
  if command -v uv >/dev/null; then
    uv pip install --python "${VENV}/bin/python" "nvidia-ml-py>=12"
  else
    "${VENV}/bin/python" -m pip install "nvidia-ml-py>=12"
  fi
fi

# --- 4. models ----------------------------------------------------------------
download() { # url dest expected_size
  local url="$1" dest="$2" want="$3"
  if [[ -f "$dest" ]] && [[ "$(stat -c%s "$dest")" == "$want" ]]; then
    log "reusing $(basename "$dest")"
    return
  fi
  log "downloading $(basename "$dest") (~$((want / 1048576)) MiB)"
  curl -fL --retry 3 -o "${dest}.part" "$url"
  [[ "$(stat -c%s "${dest}.part")" == "$want" ]] || die "size mismatch for $dest"
  mv "${dest}.part" "$dest"
}

BASE_URL="https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0"
download "${BASE_URL}/kokoro-v1.0.onnx"      "${MODELS_DIR}/kokoro-v1.0.onnx"      325532387
download "${BASE_URL}/voices-v1.0.bin"       "${MODELS_DIR}/voices-v1.0.bin"        28214398
if [[ "$NVIDIA" == 1 ]]; then
  download "${BASE_URL}/kokoro-v1.0.fp16.onnx" "${MODELS_DIR}/kokoro-v1.0.fp16.onnx" 177464787
fi
if [[ "$WITH_INT8" == 1 ]]; then
  download "${BASE_URL}/kokoro-v1.0.int8.onnx" "${MODELS_DIR}/kokoro-v1.0.int8.onnx"  92361271
fi

# --- 5. client ---------------------------------------------------------------
chmod +x "${REPO}/src/kokoro_speak/client.py"
ln -sfn "${REPO}/src/kokoro_speak/client.py" "${BIN_DIR}/speak-selection"
log "client: ${BIN_DIR}/speak-selection"

# --- 6. systemd user service ---------------------------------------------------
sed "s|__REPO__|${REPO}|g" "${REPO}/systemd/kokoro-speak.service.template" \
  > "${UNIT_DIR}/${UNIT}"
systemctl --user daemon-reload
systemctl --user enable --now "$UNIT"
log "service enabled (starts at login, restarts on failure)"

# --- 7. keybinding ---------------------------------------------------------------
if [[ "$DO_KEYBINDING" == 1 ]]; then
  if [[ "${XDG_SESSION_TYPE:-}" == "wayland" ]]; then
    warn "Wayland: GNOME custom keybindings work, but selection reading needs wl-clipboard"
  fi
  /usr/bin/python3 "${REPO}/scripts/keybinding.py" add "${BIN_DIR}/speak-selection"
fi

# --- 8. wireplumber ----------------------------------------------------------------
WP_CONF_SRC="${REPO}/wireplumber/50-disable-suspension.conf"
WP_CONF_DIR="${HOME}/.config/wireplumber/wireplumber.conf.d"
if [[ "$DO_WIREPLUMBER" == 1 ]]; then
  mkdir -p "$WP_CONF_DIR"
  if ! cmp -s "$WP_CONF_SRC" "${WP_CONF_DIR}/50-disable-suspension.conf" 2>/dev/null; then
    cp "$WP_CONF_SRC" "$WP_CONF_DIR/"
    systemctl --user restart wireplumber pipewire 2>/dev/null || true
    log "wireplumber: audio idle-suspend disabled (no more clipped first words)"
  fi
fi

# --- 9. wait for daemon, then calibrate ---------------------------------------------
log "waiting for daemon"
for _ in $(seq 1 150); do
  "${BIN_DIR}/speak-selection" status >/dev/null 2>&1 && break
  sleep 0.2
done

if [[ "$DO_CALIBRATE" == 1 ]]; then
  "${BIN_DIR}/speak-selection" calibrate || warn "calibration failed; safe defaults in use"
  systemctl --user restart "$UNIT"
fi

cat <<EOF

$(printf '\033[1;32m')Kokoro Speak installed.$(printf '\033[0m')

  Highlight text and press Ctrl+Escape — it reads. Press again to stop.
  The floating bar controls pause, sentence skip, speed, and voice.

  Optional CLI: speak-selection status | calibrate | ui | stop
  Logs:         journalctl --user -u ${UNIT} -f
  Uninstall:    ${REPO}/uninstall.sh
EOF
