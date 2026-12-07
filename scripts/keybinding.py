#!/usr/bin/env python3
"""Add or remove the Ctrl+Escape GNOME custom keybinding for speak-selection.

Stdlib only (runs on system python3). Read-modify-writes the
custom-keybindings gsettings list; safe to run repeatedly.

Usage:
  keybinding.py add /path/to/speak-selection
  keybinding.py remove
"""

from __future__ import annotations

import ast
import subprocess
import sys

SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
KEY_SCHEMA = "org.gnome.settings-daemon.plugins.media-keys.custom-keybinding"
PATH_BASE = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"
NAME = "Speak Selection (Kokoro)"
BINDING = "<Ctrl>Escape"
COMMAND_MARKER = "speak-selection"


def gsettings(*args: str) -> str:
    out = subprocess.run(
        ["gsettings", *args], capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def get_binding_list() -> list[str]:
    raw = gsettings("get", SCHEMA, "custom-keybindings")
    if raw.startswith("@as"):
        return []
    try:
        return list(ast.literal_eval(raw))
    except (ValueError, SyntaxError):
        return []


def set_binding_list(paths: list[str]) -> None:
    rendered = "[" + ", ".join(f"'{p}'" for p in paths) + "]"
    gsettings("set", SCHEMA, "custom-keybindings", rendered)


def entry_command(path: str) -> str:
    try:
        raw = gsettings("get", f"{KEY_SCHEMA}:{path}", "command")
        return ast.literal_eval(raw) if raw.startswith("'") else raw
    except Exception:
        return ""


def add(command: str) -> None:
    paths = get_binding_list()
    for path in paths:
        if COMMAND_MARKER in entry_command(path):
            break
    else:
        used = {p.rsplit("/", 1)[-1] for p in paths}
        n = 0
        while f"custom{n}" in used:
            n += 1
        path = f"{PATH_BASE}/custom{n}/"
        paths.append(path)
        set_binding_list(paths)
    gsettings("set", f"{KEY_SCHEMA}:{path}", "name", NAME)
    gsettings("set", f"{KEY_SCHEMA}:{path}", "command", command)
    gsettings("set", f"{KEY_SCHEMA}:{path}", "binding", BINDING)
    print(f"keybinding: {BINDING} -> {command} ({path})")


def remove() -> None:
    paths = get_binding_list()
    kept = []
    removed = 0
    for path in paths:
        if COMMAND_MARKER in entry_command(path):
            gsettings("reset", f"{KEY_SCHEMA}:{path}", "name")
            gsettings("reset", f"{KEY_SCHEMA}:{path}", "command")
            gsettings("reset", f"{KEY_SCHEMA}:{path}", "binding")
            removed += 1
        else:
            kept.append(path)
    if removed:
        set_binding_list(kept)
    print(f"keybinding: removed {removed} entr{'ies' if removed != 1 else 'y'}")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "add":
        print("usage: keybinding.py add /path/to/speak-selection", file=sys.stderr)
        sys.exit(2)
    if len(sys.argv) == 3 and sys.argv[1] == "add":
        add(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "remove":
        remove()
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
