#!/usr/bin/env python3
"""Floating Mac-like speech control bar for Kokoro Speak.

Runs on the system python3 (needs python3-gi / GTK3). All controls act on
the playhead: speed is a live playback-stretch (instant, no gap), skips are
relative to what you're hearing, voice swaps resynthesize from the current
sentence.
"""

from __future__ import annotations

import json
import os
import socket
import threading
from pathlib import Path

import gi

gi.require_version("Gtk", "3.0")
gi.require_version("Gdk", "3.0")
from gi.repository import Gdk, GLib, Gtk, Pango  # noqa: E402

RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
DAEMON_SOCK = RUNTIME / "kokoro-speak.sock"
UI_SOCK = RUNTIME / "kokoro-speak-ui.sock"


def daemon_cmd(msg: dict, timeout: float = 2.0) -> dict:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(DAEMON_SOCK))
        s.sendall((json.dumps(msg) + "\n").encode())
        data = b""
        while b"\n" not in data:
            chunk = s.recv(65536)
            if not chunk:
                break
            data += chunk
        if not data:
            return {}
        return json.loads(data.decode().split("\n", 1)[0])
    except Exception:
        return {}
    finally:
        s.close()


class ControlBar(Gtk.Window):
    def __init__(self) -> None:
        super().__init__(title="Speak")
        self.set_decorated(False)
        self.set_keep_above(True)
        self.set_resizable(False)
        self.set_border_width(10)
        self.set_type_hint(Gdk.WindowTypeHint.UTILITY)
        self.stick()

        css = b"""
        window {
          background-color: rgba(28, 28, 30, 0.94);
          border-radius: 14px;
          border: 1px solid rgba(255,255,255,0.12);
        }
        button, combobox {
          min-height: 34px;
          padding: 0 10px;
          border-radius: 8px;
          background: rgba(255,255,255,0.08);
          color: #f5f5f7;
          border: none;
          font-weight: 600;
        }
        button:hover { background: rgba(255,255,255,0.16); }
        label { color: #d2d2d7; font-size: 12px; }
        .speed { color: #f5f5f7; font-weight: 700; min-width: 48px; }
        .preview { color: #a1a1a6; font-size: 11px; }
        """
        provider = Gtk.CssProvider()
        provider.load_from_data(css)
        Gtk.StyleContext.add_provider_for_screen(
            Gdk.Screen.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION
        )

        root = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        self.add(root)
        row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        root.pack_start(row, False, False, 0)

        self.btn_back = Gtk.Button(label="⏮")
        self.btn_pause = Gtk.Button(label="⏸")
        self.btn_fwd = Gtk.Button(label="⏭")
        self.btn_slower = Gtk.Button(label="🐢")
        self.btn_faster = Gtk.Button(label="🐇")
        self.speed_label = Gtk.Label(label="1.10×")
        self.speed_label.get_style_context().add_class("speed")
        self.voice_combo = Gtk.ComboBoxText()
        self.btn_stop = Gtk.Button(label="⏹")

        for w in (
            self.btn_back, self.btn_pause, self.btn_fwd,
            self.btn_slower, self.speed_label, self.btn_faster,
            self.voice_combo, self.btn_stop,
        ):
            row.pack_start(w, False, False, 0)

        self.meta = Gtk.Label(label="Ready", xalign=0)
        self.meta.set_ellipsize(Pango.EllipsizeMode.END)
        self.meta.set_max_width_chars(60)
        self.meta.get_style_context().add_class("preview")
        root.pack_start(self.meta, False, False, 0)

        self.btn_back.connect("clicked", lambda *_: daemon_cmd({"cmd": "skip_back"}))
        self.btn_fwd.connect("clicked", lambda *_: daemon_cmd({"cmd": "skip_forward"}))
        self.btn_pause.connect("clicked", lambda *_: daemon_cmd({"cmd": "toggle_pause"}))
        self.btn_slower.connect("clicked", lambda *_: daemon_cmd({"cmd": "slower"}))
        self.btn_faster.connect("clicked", lambda *_: daemon_cmd({"cmd": "faster"}))
        self.btn_stop.connect("clicked", self.on_stop)
        self.voice_combo.connect("changed", self.on_voice_changed)
        self.connect("button-press-event", self.on_drag)
        self.connect("delete-event", self.on_delete)

        self._voices_loaded = False
        self._updating_voice = False
        self._voice_timer = 0
        self._pending_voice: str | None = None
        self._drag = None

        self.set_position(Gtk.WindowPosition.CENTER)
        GLib.timeout_add(80, self._place_bottom)
        GLib.timeout_add(400, self.poll_status)
        threading.Thread(target=self.subscribe_loop, daemon=True).start()
        threading.Thread(target=self.ui_server_loop, daemon=True).start()

        self.show_all()

    def _place_bottom(self) -> bool:
        try:
            display = self.get_display()
            monitor = display.get_primary_monitor() or display.get_monitor(0)
            geo = monitor.get_geometry()
            w, h = self.get_size()
            self.move(geo.x + (geo.width - w) // 2, geo.y + geo.height - h - 48)
        except Exception:
            pass
        return False

    def on_drag(self, _widget, event):
        if event.type == Gdk.EventType.BUTTON_PRESS and event.button == 1:
            self.begin_move_drag(event.button, int(event.x_root), int(event.y_root), event.time)
        return True

    def on_delete(self, *_args):
        self.hide()
        return True  # don't destroy — daemon may show again

    def on_stop(self, *_args):
        daemon_cmd({"cmd": "stop"})
        self.hide()

    def on_voice_changed(self, combo):
        """Debounce: scrolling the combo fires 'changed' per row; only send
        the final choice after 300ms of stillness."""
        if self._updating_voice:
            return
        voice = combo.get_active_text()
        if not voice:
            return
        self._pending_voice = voice
        if self._voice_timer:
            GLib.source_remove(self._voice_timer)
        self._voice_timer = GLib.timeout_add(300, self._commit_voice)

    def _commit_voice(self) -> bool:
        self._voice_timer = 0
        if self._pending_voice:
            daemon_cmd({"cmd": "set_voice", "voice": self._pending_voice})
            self._pending_voice = None
        return False

    def apply_status(self, st: dict) -> None:
        if not st:
            return
        busy = bool(st.get("busy"))
        paused = bool(st.get("paused"))
        speed = float(st.get("speed", 1.0))
        voice = st.get("voice") or ""
        backend = st.get("backend") or "?"
        idx = int(st.get("index", 0))
        total = int(st.get("total", 0))
        preview = st.get("preview") or st.get("text_preview") or ""

        self.speed_label.set_text(f"{speed:.2f}×")
        self.btn_pause.set_label("▶" if paused else "⏸")

        if not self._voices_loaded and st.get("voices"):
            self._updating_voice = True
            self.voice_combo.remove_all()
            for v in st["voices"]:
                if v.startswith(("af_", "am_", "bf_", "bm_")):
                    self.voice_combo.append_text(v)
            self._voices_loaded = True
            self._updating_voice = False

        if voice and self._voices_loaded:
            model = self.voice_combo.get_model()
            for i, row in enumerate(model):
                if row[0] == voice:
                    self._updating_voice = True
                    self.voice_combo.set_active(i)
                    self._updating_voice = False
                    break

        if st.get("calibrating"):
            self.meta.set_text("Calibrating…")
        elif busy:
            self.meta.set_text(f"{idx + 1}/{max(total, 1)} · {backend} · {preview}")
            if not self.get_visible():
                self.show_all()
                self._place_bottom()
        else:
            self.meta.set_text(f"Idle · {backend}")

    def poll_status(self) -> bool:
        self.apply_status(daemon_cmd({"cmd": "status"}))
        return True

    def subscribe_loop(self) -> None:
        import time

        while True:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(str(DAEMON_SOCK))
                s.sendall(b'{"cmd":"subscribe"}\n')
                buf = b""
                while True:
                    chunk = s.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if not line:
                            continue
                        try:
                            st = json.loads(line.decode())
                        except json.JSONDecodeError:
                            continue
                        GLib.idle_add(self.apply_status, st)
            except Exception:
                time.sleep(1.0)

    def ui_server_loop(self) -> None:
        if UI_SOCK.exists():
            try:
                UI_SOCK.unlink()
            except OSError:
                pass
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(UI_SOCK))
        UI_SOCK.chmod(0o600)
        server.listen(4)
        while True:
            conn, _ = server.accept()
            try:
                raw = b""
                while b"\n" not in raw:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    raw += chunk
                msg = json.loads(raw.decode().split("\n", 1)[0]) if raw else {}
                cmd = msg.get("cmd")
                if cmd == "show":
                    GLib.idle_add(self.show_all)
                    GLib.idle_add(self._place_bottom)
                elif cmd == "hide":
                    GLib.idle_add(self.hide)
            except Exception:
                pass
            finally:
                conn.close()


def main() -> int:
    if UI_SOCK.exists():
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.settimeout(0.3)
            s.connect(str(UI_SOCK))
            s.sendall(b'{"cmd":"show"}\n')
            s.close()
            return 0
        except Exception:
            try:
                UI_SOCK.unlink()
            except OSError:
                pass

    win = ControlBar()
    win.connect("destroy", Gtk.main_quit)
    Gtk.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
