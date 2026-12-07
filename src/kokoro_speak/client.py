#!/usr/bin/env python3
"""speak-selection — the hotkey client. Stdlib only; runs on system python3.

Daily use needs nothing but the hotkey: if the daemon isn't running, this
starts it via systemd and speaks anyway. Only if that fails do you get a
notification. CLI subcommands are optional power-user tooling.

Usage:
  speak-selection [toggle]   speak highlighted text / stop  (the hotkey)
  speak-selection stop|pause
  speak-selection status     human-readable daemon status
  speak-selection ui         show the control bar
  speak-selection calibrate  re-benchmark this machine (RTF, backend, arena)
  echo "text" | speak-selection speak   (scripting/testing)
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
SOCKET = RUNTIME / "kokoro-speak.sock"
UNIT = "kokoro-speak.service"


def notify(title: str, body: str = "") -> None:
    if shutil.which("notify-send"):
        subprocess.run(
            ["notify-send", "-a", "Speak Selection", "-t", "2000", title, body],
            check=False,
        )


def send(msg: dict, timeout: float = 30.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(SOCKET))
        s.sendall((json.dumps(msg) + "\n").encode())
        data = b""
        while b"\n" not in data:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
        if not data:
            return {"ok": False, "error": "empty reply"}
        return json.loads(data.decode().split("\n", 1)[0])
    finally:
        s.close()


def ping() -> bool:
    if not SOCKET.exists():
        return False
    try:
        return bool(send({"cmd": "ping"}, timeout=1.0).get("ok"))
    except Exception:
        return False


def ensure_daemon() -> None:
    """Mac-like: the hotkey just works. Start (and if needed restart) the
    service without the user ever knowing its name."""
    if ping():
        return
    subprocess.run(["systemctl", "--user", "start", UNIT], check=False)
    for _ in range(150):  # cold start = model load, give it 15s
        if ping():
            return
        _sleep(0.1)
    # One automatic restart for a wedged daemon, then a plain-English error.
    subprocess.run(["systemctl", "--user", "restart", UNIT], check=False)
    for _ in range(150):
        if ping():
            return
        _sleep(0.1)
    notify(
        "Speak Selection isn't starting",
        "Run: journalctl --user -u kokoro-speak -n 50",
    )
    sys.exit(1)


def _sleep(s: float) -> None:
    import time

    time.sleep(s)


def get_selection() -> str:
    wayland = bool(os.environ.get("WAYLAND_DISPLAY")) and os.environ.get(
        "XDG_SESSION_TYPE"
    ) == "wayland"
    if wayland and shutil.which("wl-paste"):
        for args in (["wl-paste", "--primary", "--no-newline"], ["wl-paste", "--no-newline"]):
            try:
                out = subprocess.run(args, capture_output=True, text=True, timeout=2)
                if out.stdout.strip():
                    return out.stdout
            except Exception:
                pass
    if shutil.which("xclip"):
        for sel in ("primary", "clipboard"):
            try:
                out = subprocess.run(
                    ["xclip", "-out", "-selection", sel],
                    capture_output=True,
                    text=True,
                    timeout=2,
                )
                if out.stdout.strip():
                    return out.stdout
            except Exception:
                pass
    elif shutil.which("xsel"):
        for args in (["xsel", "--primary", "--output"], ["xsel", "--clipboard", "--output"]):
            try:
                out = subprocess.run(args, capture_output=True, text=True, timeout=2)
                if out.stdout.strip():
                    return out.stdout
            except Exception:
                pass
    return ""


def cmd_status() -> int:
    st = send({"cmd": "status"}, timeout=5)
    if not st.get("ok"):
        print("daemon not ready")
        return 1
    state = "idle"
    if st.get("calibrating"):
        state = "calibrating"
    elif st.get("paused"):
        state = "paused"
    elif st.get("playing"):
        state = f"playing {st.get('index', 0) + 1}/{st.get('total', 0)}"
    rtf = st.get("rtf_cuda") if st.get("backend") == "cuda" else st.get("rtf_cpu")
    rtf_s = f", RTF {rtf:.3f}" if rtf else ""
    vram = st.get("vram_free_mb")
    vram_s = f", vram free {vram} MiB" if vram is not None else ""
    print(
        f"{state} · backend {st.get('backend')}{rtf_s}{vram_s} · "
        f"voice {st.get('voice')} · speed {st.get('speed'):.2f}x"
    )
    return 0


def cmd_calibrate() -> int:
    print("Calibrating (benchmarks CPU thread counts and CUDA if available)...")
    resp = send({"cmd": "calibrate"}, timeout=180)
    if not resp.get("ok"):
        print(f"calibration failed: {resp.get('error')}")
        return 1
    p = resp.get("profile", {})
    print(f"backend order : {p.get('backend_order')}")
    print(f"cpu threads   : {p.get('cpu_threads')} (RTF {p.get('rtf_cpu')})")
    if p.get("rtf_cuda"):
        print(
            f"cuda          : RTF {p.get('rtf_cuda')} "
            f"(arena {p.get('cuda_arena_mb')} MiB)"
        )
    return 0


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "toggle"

    if cmd in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    if cmd in ("-v", "--version", "version"):
        ensure_daemon()
        st = send({"cmd": "status"}, timeout=5)
        print(st.get("version", "unknown"))
        return 0

    ensure_daemon()

    if cmd == "status":
        return cmd_status()
    if cmd == "calibrate":
        return cmd_calibrate()
    if cmd == "ui":
        send({"cmd": "show_ui"})
        return 0
    if cmd == "stop":
        send({"cmd": "stop"})
        return 0
    if cmd == "pause":
        send({"cmd": "toggle_pause"})
        return 0
    if cmd in ("faster", "slower", "skip_forward", "skip_back"):
        resp = send({"cmd": cmd})
        if cmd in ("faster", "slower") and resp.get("speed"):
            notify("Speak Selection", f"Speed {resp['speed']:.2f}x")
        return 0

    if cmd in ("speak", "toggle", ""):
        text = ""
        if not sys.stdin.isatty():
            text = sys.stdin.read()
        if not text.strip():
            text = get_selection()
        if not text.strip():
            st = send({"cmd": "status"}, timeout=5)
            if st.get("busy"):
                send({"cmd": "stop"})
                notify("Speak Selection", "Stopped")
                return 0
            notify("Speak Selection", "No text selected")
            return 0
        resp = send({"cmd": "toggle", "text": text})
        if resp.get("action") == "stopped":
            notify("Speak Selection", "Stopped")
        elif not resp.get("ok"):
            notify("Speak Selection", f"Error: {resp.get('error', 'unknown')}")
            return 1
        return 0

    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
