#!/usr/bin/env bash
# Kokoro Speak remover.
#
#   ./uninstall.sh                    remove everything (models too)
#   ./uninstall.sh --keep-models      keep the ~600MB model download
#   ./uninstall.sh --keep-config      keep config.toml/auto.toml
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHARE="${KOKORO_SPEAK_HOME:-${HOME}/.local/share/kokoro-speak}"
CONFIG_DIR="${HOME}/.config/kokoro-speak"
BIN_DIR="${HOME}/.local/bin"
UNIT="${HOME}/.config/systemd/user/kokoro-speak.service"

KEEP_MODELS=0
KEEP_CONFIG=0
for arg in "$@"; do
  case "$arg" in
    --keep-models) KEEP_MODELS=1 ;;
    --keep-config) KEEP_CONFIG=1 ;;
    -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown flag: $arg" >&2; exit 2 ;;
  esac
done

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }

log "stopping service"
systemctl --user disable --now kokoro-speak.service 2>/dev/null || true
rm -f "$UNIT"
systemctl --user daemon-reload

log "removing keybinding"
/usr/bin/python3 "${REPO}/scripts/keybinding.py" remove || true

log "removing client"
rm -f "${BIN_DIR}/speak-selection"

WP_CONF="${HOME}/.config/wireplumber/wireplumber.conf.d/50-disable-suspension.conf"
if [[ -f "$WP_CONF" ]] && cmp -s "${REPO}/wireplumber/50-disable-suspension.conf" "$WP_CONF"; then
  rm -f "$WP_CONF"
  systemctl --user restart wireplumber pipewire 2>/dev/null || true
  log "wireplumber rule removed"
fi

if [[ "$KEEP_MODELS" == 1 && -d "${SHARE}/models" ]]; then
  log "removing ${SHARE} except models/"
  find "$SHARE" -mindepth 1 -maxdepth 1 ! -name models -exec rm -rf {} +
else
  log "removing ${SHARE}"
  rm -rf "$SHARE"
fi

if [[ "$KEEP_CONFIG" == 0 ]]; then
  log "removing ${CONFIG_DIR}"
  rm -rf "$CONFIG_DIR"
fi

rm -f "${XDG_RUNTIME_DIR:-/tmp}"/kokoro-speak*.sock "${XDG_RUNTIME_DIR:-/tmp}"/kokoro-speak.lock 2>/dev/null || true

log "done. The repo at ${REPO} can be deleted manually."
