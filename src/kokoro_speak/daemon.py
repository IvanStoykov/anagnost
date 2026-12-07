#!/usr/bin/env python3
"""Kokoro Speak daemon — sentence-level TTS with persistent audio.

Design notes:
- synthesis always runs at speed 1.0; playback speed is applied by the
  audio engine's WSOLA feeder, so speed changes are instant and never
  invalidate the audio cache (keyed by sentence index + voice)
- the playhead (engine.play_idx) drives skip/voice-change restarts, so
  controls act on what you're hearing, not on the synthesis head
- CUDA engages when the calibrated profile says so and VRAM is free;
  any CUDA failure mid-synth falls back to CPU without dropping the
  sentence, and a background probe upgrades back when the GPU recovers
"""

from __future__ import annotations

import fcntl
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import __version__
from .audio import AudioEngine
from .chunker import PAUSE_MARKER, clean_text, split_chunks
from .config import (
    AUTO_PATH,
    CONFIG_PATH,
    MODEL_FP16,
    MODEL_FP32,
    SAMPLE_RATE,
    SHARE,
    SPEED_STEP,
    VOICES_PATH,
    clamp_speed,
    load_auto_profile,
    load_user_config,
    save_user_config,
)
from .hardware import HardwareInfo, VRAMCache

RUNTIME = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp"))
SOCKET_PATH = RUNTIME / "kokoro-speak.sock"
UI_SOCKET_PATH = RUNTIME / "kokoro-speak-ui.sock"
LOCK_PATH = RUNTIME / "kokoro-speak.lock"
CONTROL_UI = Path(__file__).resolve().parent / "control_ui.py"

PARAGRAPH_PAUSE_MS = 450
JOIN_SILENCE_MS = 35
FADE_SAMPLES = 192          # 8ms @ 24kHz, edges of the passage only
PREFETCH_AHEAD = 2
CACHE_CAP = 64
BACKEND_RETRY_S = 120

VOICE_PRIORITY = [
    "af_heart", "af_bella", "af_sarah", "af_nicole", "af_nova", "af_sky",
    "am_adam", "am_michael", "am_fenrir", "am_puck",
    "bf_emma", "bf_isabella", "bm_george", "bm_daniel",
]

_lock = threading.RLock()
# RLock: _create_audio may re-enter via backend.switch_to_cpu on CUDA failure
_synth_lock = threading.RLock()
_generation = 0
_busy = False
_calibrating = False
_sentences: list[str] = []
_index = 0
_cache: dict[tuple[int, str], np.ndarray] = {}
_cfg: dict = {}
_profile: dict = {}
_preview = ""
_voices: list[str] = []
_status_listeners: list[socket.socket] = []
_ui_proc: subprocess.Popen | None = None
_ui_lock = threading.Lock()

engine = AudioEngine()
vram = VRAMCache()
hw = HardwareInfo()


# ---------------------------------------------------------------------------
# Backend management
# ---------------------------------------------------------------------------

class Backend:
    """Owns the active Kokoro session; handles CUDA<->CPU transitions."""

    def __init__(self) -> None:
        self.kokoro = None
        self.name = "cpu"
        self.last_cuda_attempt = 0.0

    def build(self, name: str):
        import onnxruntime as ort
        from kokoro_onnx import Kokoro

        # Silence cuDNN "Fallback mode" autotune warnings flooding the journal
        ort.set_default_logger_severity(4)
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        if name == "cuda":
            threads = 2
            opts.intra_op_num_threads = threads
            model = MODEL_FP16 if MODEL_FP16.exists() else MODEL_FP32
            arena = int(_profile.get("cuda_arena_mb", 1024)) * 1024 * 1024
            providers = [
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "gpu_mem_limit": arena,
                        # Sentence lengths vary -> power-of-two buckets reuse
                        # blocks better than exact-size carving (less pinning)
                        "arena_extend_strategy": "kNextPowerOfTwo",
                        "cudnn_conv_algo_search": "DEFAULT",
                        "do_copy_in_default_stream": True,
                    },
                ),
                "CPUExecutionProvider",
            ]
        else:
            threads = int(_profile.get("cpu_threads", 4))
            opts.intra_op_num_threads = max(1, threads)
            model = MODEL_FP32
            providers = ["CPUExecutionProvider"]

        print(f"Loading Kokoro [{name}] model={model.name} ...", flush=True)
        sess = ort.InferenceSession(str(model), sess_options=opts, providers=providers)
        active = sess.get_providers()
        print(f"Session providers: {active}", flush=True)
        if name == "cuda" and "CUDAExecutionProvider" not in active:
            raise RuntimeError("CUDA EP requested but not active")
        _guard_speed_interface(sess)
        k = Kokoro.from_session(sess, str(VOICES_PATH))
        # Warm G2P + graph so the first real utterance isn't a cold hit
        t0 = time.time()
        k.create("Ready.", voice="af_heart", speed=1.0, lang="en-us", trim=False)
        print(f"[{name}] warmup ok in {time.time() - t0:.2f}s", flush=True)
        return k

    def start(self) -> None:
        order = list(_profile.get("backend_order", ["cuda", "cpu"]))
        free = vram.free_mb()
        need = int(_profile.get("vram_min_mb", 1800))
        for name in order:
            if name == "cuda":
                if "CUDAExecutionProvider" not in hw.onnx_providers:
                    continue
                if free is None or free < need:
                    print(f"CUDA skipped: free VRAM {free} MiB < {need}", flush=True)
                    continue
            try:
                self.kokoro = self.build(name)
                self.name = name
                self.last_cuda_attempt = time.time() if name == "cuda" else 0.0
                return
            except Exception as exc:
                print(f"[{name}] unavailable: {exc}", flush=True)
                self.last_cuda_attempt = time.time() if name == "cuda" else 0.0
        if self.kokoro is None:
            self.kokoro = self.build("cpu")
            self.name = "cpu"

    def switch_to_cpu(self, reason: str) -> None:
        if self.name == "cpu" and self.kokoro is not None:
            return
        print(f"backend -> cpu ({reason})", flush=True)
        with _synth_lock:
            old = self.kokoro
            self.kokoro = self.build("cpu")
            self.name = "cpu"
        del old
        broadcast_status()

    def maybe_upgrade(self) -> None:
        """Background: retry CUDA when VRAM is healthy again."""
        if self.name != "cpu":
            return
        if "cuda" not in _profile.get("backend_order", []):
            return
        if "CUDAExecutionProvider" not in hw.onnx_providers:
            return
        if time.time() - self.last_cuda_attempt < BACKEND_RETRY_S:
            return
        free = vram.free_mb()
        if free is None or free < int(_profile.get("vram_min_mb", 1800)):
            return
        self.last_cuda_attempt = time.time()
        try:
            k = self.build("cuda")
        except Exception as exc:
            print(f"cuda upgrade failed: {exc}", flush=True)
            return
        with _synth_lock:
            old = self.kokoro
            self.kokoro = k
            self.name = "cuda"
        del old
        print("backend -> cuda (VRAM healthy)", flush=True)
        broadcast_status()


def _guard_speed_interface(sess) -> None:
    """kokoro-onnx 0.5.0 casts speed to int32 on newer 'input_ids' exports.

    Harmless here (synthesis is pinned to 1.0x; WSOLA handles rate), but log
    loudly so a future model swap doesn't silently ignore the contract.
    """
    names = [i.name for i in sess.get_inputs()]
    if "input_ids" in names:
        print(
            "WARNING: newer Kokoro export detected; kokoro-onnx 0.5.0 truncates "
            "speed to int32 on this interface. Synthesis is fixed at 1.0x so "
            "playback rate is unaffected.",
            flush=True,
        )


backend = Backend()


def _backend_watchdog() -> None:
    while True:
        time.sleep(30)
        try:
            backend.maybe_upgrade()
        except Exception as exc:
            print(f"backend watchdog: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Audio post-processing
# ---------------------------------------------------------------------------

def silence_ms(ms: float) -> np.ndarray:
    return np.zeros(max(0, int(SAMPLE_RATE * ms / 1000.0)), dtype=np.float32)


def prepare_audio(
    audio: np.ndarray, *, fade_in: bool, fade_out: bool, join_gap: bool
) -> np.ndarray:
    out = np.asarray(audio, dtype=np.float32).reshape(-1)
    if out.size == 0:
        return out
    peak = float(np.max(np.abs(out)))
    if peak > 0.95:
        out = out * (0.95 / peak)
    n = FADE_SAMPLES
    if (fade_in or fade_out) and out.size >= n * 2:
        out = out.copy()
        if fade_in:
            out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
        if fade_out:
            out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
    if join_gap:
        out = np.concatenate([out, silence_ms(JOIN_SILENCE_MS)])
    return out


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def _is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return any(
        s in msg
        for s in (
            "failed to allocate",
            "out of memory",
            "oom",
            "bfc_arena",
            "cudaerror",
            "cudnn_status_alloc_failed",
        )
    )


def _create_audio(text: str, voice: str, lang: str):
    assert backend.kokoro is not None
    try:
        return backend.kokoro.create(
            text, voice=voice, speed=1.0, lang=lang, trim=False
        )
    except Exception as exc:
        if backend.name == "cuda":
            # OOM or a wedged CUDA context (e.g. after suspend): keep speaking.
            print(f"CUDA synth failed ({exc}); retrying on CPU", flush=True)
            backend.switch_to_cpu("cuda synth failure")
            return backend.kokoro.create(
                text, voice=voice, speed=1.0, lang=lang, trim=False
            )
        raise


def synthesize_chunk(idx: int, *, is_first: bool, is_last: bool) -> np.ndarray | None:
    with _lock:
        if idx < 0 or idx >= len(_sentences):
            return None
        text = _sentences[idx]
        voice = _cfg["voice"]
        lang = _cfg["lang"]
        gen = _generation
        n_units = len(_sentences)

    if text == PAUSE_MARKER:
        return silence_ms(PARAGRAPH_PAUSE_MS)

    key = (idx, voice)
    with _lock:
        raw = _cache.get(key)
    if raw is None:
        with _synth_lock:
            with _lock:
                raw = _cache.get(key)
                if raw is None and gen != _generation:
                    return None
            if raw is None:
                try:
                    audio, _sr = _create_audio(text, voice, lang)
                    raw = np.asarray(audio, dtype=np.float32).reshape(-1)
                except Exception as exc:
                    print(f"synth skip[{idx}]: {exc} :: {text[:60]!r}", flush=True)
                    return silence_ms(80)
                with _lock:
                    if gen != _generation:
                        return None
                    _cache[key] = raw
                    if len(_cache) > CACHE_CAP:
                        for old in list(_cache)[:16]:
                            _cache.pop(old, None)

    with _lock:
        next_is_pause = idx + 1 < n_units and _sentences[idx + 1] == PAUSE_MARKER
    use_gap = not is_last and not next_is_pause
    return prepare_audio(
        raw,
        fade_in=is_first,
        fade_out=is_last,
        join_gap=use_gap,
    )


def prefetch_worker(start_idx: int, generation: int) -> None:
    i = start_idx
    while True:
        with _lock:
            if generation != _generation or not _busy:
                return
            if i >= len(_sentences):
                return
            behind = i > _index + PREFETCH_AHEAD
            text = _sentences[i] if i < len(_sentences) else ""
            already = (i, _cfg["voice"]) in _cache or text == PAUSE_MARKER
        if behind:
            time.sleep(0.05)
            continue
        if not already:
            synthesize_chunk(i, is_first=False, is_last=False)
        i += 1


# ---------------------------------------------------------------------------
# Session control
# ---------------------------------------------------------------------------

def status_dict() -> dict:
    with _lock:
        total = len([s for s in _sentences if s != PAUSE_MARKER])
        idx = engine.play_idx
        preview = ""
        if 0 <= idx < len(_sentences) and _sentences[idx] != PAUSE_MARKER:
            preview = _sentences[idx][:100]
        return {
            "ok": True,
            "version": __version__,
            "playing": _busy and not engine.paused,
            "paused": _busy and engine.paused,
            "busy": _busy,
            "calibrating": _calibrating,
            "index": idx,
            "total": len(_sentences),
            "speakable_total": total,
            "voice": _cfg.get("voice", ""),
            "speed": engine.speed,
            "lang": _cfg.get("lang", ""),
            "backend": backend.name,
            "rtf_cuda": _profile.get("rtf_cuda", 0.0),
            "rtf_cpu": _profile.get("rtf_cpu", 0.0),
            "vram_free_mb": vram.free_mb(),
            "voices": _voices,
            "preview": preview,
            "text_preview": _preview[:120],
        }


def broadcast_status() -> None:
    payload = (json.dumps(status_dict()) + "\n").encode()
    dead: list[socket.socket] = []
    for sock in list(_status_listeners):
        try:
            sock.sendall(payload)
        except OSError:
            dead.append(sock)
    for sock in dead:
        try:
            _status_listeners.remove(sock)
            sock.close()
        except Exception:
            pass


def stop() -> None:
    global _generation, _busy
    with _lock:
        _generation += 1
        _busy = False
    engine.purge()
    broadcast_status()


def speak_session(generation: int, play_gen: int) -> None:
    global _busy, _index
    try:
        with _lock:
            if not _sentences:
                return
            idx0 = max(0, int(_index))
            while idx0 < len(_sentences) and _sentences[idx0] == PAUSE_MARKER:
                idx0 += 1
            if idx0 >= len(_sentences):
                return
            _index = idx0
            n_units = len(_sentences)

        t0 = time.time()
        first_reported = False
        idx = idx0
        while True:
            with _lock:
                if generation != _generation:
                    return
                if idx >= n_units:
                    break

            while (
                generation == _generation
                and play_gen == engine.play_gen
                and engine.raw_q.qsize() > PREFETCH_AHEAD + 1
            ):
                time.sleep(0.02)
            if generation != _generation or play_gen != engine.play_gen:
                return

            audio = synthesize_chunk(
                idx, is_first=(idx == idx0), is_last=(idx >= n_units - 1)
            )
            if generation != _generation or play_gen != engine.play_gen:
                return
            if audio is None:
                idx += 1
                continue
            if not first_reported and idx == idx0:
                print(f"speak: first audio in {time.time() - t0:.2f}s", flush=True)
                first_reported = True
            if not engine.enqueue_raw(play_gen, idx, audio):
                return
            broadcast_status()
            with _lock:
                _index = idx + 1
            if idx == idx0:
                threading.Thread(
                    target=prefetch_worker, args=(idx0 + 1, generation), daemon=True
                ).start()
            idx += 1

        # End-of-session sentinel: flush the stretcher tail so the final
        # syllables aren't swallowed.
        engine.enqueue_raw(play_gen, -1, None, timeout=5)
        while (
            generation == _generation
            and play_gen == engine.play_gen
            and _busy
            and not engine.drained()
        ):
            time.sleep(0.05)
        print("speak: done", flush=True)
    except Exception as exc:
        print(f"speak error: {exc}", flush=True)
    finally:
        with _lock:
            still_mine = generation == _generation
            if still_mine:
                _busy = False
        engine.paused = False
        broadcast_status()
        if still_mine:
            schedule_ui("hide")


def start_speak(text: str, msg: dict) -> None:
    global _generation, _busy, _sentences, _index, _cfg, _preview

    stop()
    cfg = load_user_config()
    if msg.get("voice"):
        cfg["voice"] = msg["voice"]
    if msg.get("speed") is not None:
        cfg["speed"] = clamp_speed(msg["speed"])
    if msg.get("lang"):
        cfg["lang"] = msg["lang"]
    v = cfg["voice"]
    if v.startswith(("bf_", "bm_")):
        cfg["lang"] = "en-gb"
    elif v.startswith(("af_", "am_")):
        cfg["lang"] = "en-us"

    chunks = split_chunks(text)
    if not chunks:
        return

    with _lock:
        _generation += 1
        generation = _generation
        _cfg = cfg
        _sentences = chunks
        _index = 0
        _preview = clean_text(text)[:200]
        _busy = True
        _cache.clear()

    save_user_config(cfg)
    engine.speed = cfg["speed"]

    if cfg.get("show_controls", True):
        schedule_ui("show")

    print(
        f"speak: {len(chunks)} units, voice={cfg['voice']} "
        f"speed={cfg['speed']} backend={backend.name}",
        flush=True,
    )
    threading.Thread(
        target=speak_session, args=(generation, engine.play_gen), daemon=True
    ).start()


def skip(delta: int) -> None:
    """Jump relative to the PLAYHEAD (what's being heard), then continue."""
    global _index, _generation, _busy
    with _lock:
        if not _busy or not _sentences:
            return
        target = int(np.clip(engine.play_idx + delta, 0, len(_sentences) - 1))
        _index = target
        _generation += 1
        generation = _generation
        _busy = True
    engine.purge()
    threading.Thread(
        target=speak_session, args=(generation, engine.play_gen), daemon=True
    ).start()
    broadcast_status()


def set_speed(speed: float) -> float:
    """Instant: the stretcher picks this up within ~10ms. No resynthesis."""
    speed = clamp_speed(speed)
    engine.speed = speed
    with _lock:
        _cfg["speed"] = speed
        save_user_config(_cfg)
    print(f"speed -> {speed} (playback stretch)", flush=True)
    broadcast_status()
    return speed


def set_voice(voice: str) -> None:
    """Resynthesize from the playhead in the new voice; cache makes
    switching back to a previous voice instant."""
    global _cfg
    if voice not in _voices:
        return
    with _lock:
        _cfg["voice"] = voice
        _cfg["lang"] = "en-gb" if voice.startswith(("bf_", "bm_")) else "en-us"
        save_user_config(_cfg)
    print(f"voice -> {voice}", flush=True)
    if _busy:
        skip(0)
    broadcast_status()


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def run_calibrate() -> dict:
    global _calibrating, _profile
    with _lock:
        if _calibrating:
            return {"ok": False, "error": "already calibrating"}
        _calibrating = True
    broadcast_status()
    try:
        from .bench import run_calibration

        profile = run_calibration(hw, progress=lambda m: print(m, flush=True))
        with _lock:
            _profile = profile
        # Adopt the winning backend if it differs from the current one
        want = profile["backend_order"][0]
        if want != backend.name:
            try:
                k = backend.build(want)
                with _synth_lock:
                    old = backend.kokoro
                    backend.kokoro = k
                    backend.name = want
                del old
            except Exception as exc:
                print(f"post-calibrate switch to {want} failed: {exc}", flush=True)
        return {"ok": True, "profile": {k: v for k, v in profile.items()}}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
    finally:
        with _lock:
            _calibrating = False
        broadcast_status()


# ---------------------------------------------------------------------------
# Control bar UI
# ---------------------------------------------------------------------------

def _session_display_env() -> dict:
    """Display vars from the live GUI session (gnome-shell's own environ).

    The daemon may start at login before gnome-session imports DISPLAY into
    the systemd --user environment, and UI spawns happen long after — so
    resolve the display at spawn time, not from our (possibly stale) env.
    """
    env: dict[str, str] = {}
    try:
        out = subprocess.run(
            ["pgrep", "-u", str(os.getuid()), "-n", "-x", "gnome-shell"],
            capture_output=True, text=True, timeout=2,
        )
        pid = out.stdout.strip().split("\n")[0] if out.stdout.strip() else ""
        if pid:
            with open(f"/proc/{pid}/environ", "rb") as f:
                for kv in f.read().split(b"\0"):
                    if kv.startswith((b"DISPLAY=", b"WAYLAND_DISPLAY=", b"XAUTHORITY=")):
                        k, _, v = kv.partition(b"=")
                        env[k.decode()] = v.decode()
    except Exception:
        pass
    if not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
        env["DISPLAY"] = os.environ.get("DISPLAY", ":0")
    return env


def send_to_ui(msg: dict) -> None:
    if not UI_SOCKET_PATH.exists():
        return
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(0.4)
    try:
        s.connect(str(UI_SOCKET_PATH))
        s.sendall((json.dumps(msg) + "\n").encode())
    finally:
        s.close()


def schedule_ui(action: str) -> None:
    def _run() -> None:
        global _ui_proc
        with _ui_lock:
            if action == "show":
                alive = _ui_proc is not None and _ui_proc.poll() is None
                if alive:
                    try:
                        send_to_ui({"cmd": "show"})
                        return
                    except Exception:
                        try:
                            _ui_proc.terminate()
                        except Exception:
                            pass
                        _ui_proc = None
                if not CONTROL_UI.exists():
                    return
                env = os.environ.copy()
                if not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
                    env.update(_session_display_env())
                log_f = Path("/tmp/kokoro-speak-ui.log").open("a", encoding="utf-8")
                _ui_proc = subprocess.Popen(
                    ["/usr/bin/python3", str(CONTROL_UI)],
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=env,
                )
                time.sleep(0.35)
                if _ui_proc.poll() is not None:
                    print(
                        f"UI exited early code={_ui_proc.returncode} "
                        "(see /tmp/kokoro-speak-ui.log)",
                        flush=True,
                    )
                    _ui_proc = None
            elif action == "hide":
                try:
                    send_to_ui({"cmd": "hide"})
                except Exception:
                    pass

    threading.Thread(target=_run, daemon=True).start()


# ---------------------------------------------------------------------------
# Socket protocol
# ---------------------------------------------------------------------------

def handle_client(conn: socket.socket) -> None:
    try:
        raw = b""
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            raw += chunk
            if b"\n" in raw:
                break
        if not raw:
            return
        msg = json.loads(raw.decode("utf-8").split("\n", 1)[0])
        cmd = msg.get("cmd")

        if cmd == "stop":
            stop()
            schedule_ui("hide")
            reply = {"ok": True, "action": "stop"}
        elif cmd == "toggle":
            if _busy:
                stop()
                schedule_ui("hide")
                reply = {"ok": True, "action": "stopped"}
            else:
                start_speak(msg.get("text", ""), msg)
                reply = {"ok": True, "action": "speaking"}
        elif cmd == "speak":
            start_speak(msg.get("text", ""), msg)
            reply = {"ok": True, "action": "speaking"}
        elif cmd == "pause":
            engine.paused = True
            broadcast_status()
            reply = {"ok": True, "action": "paused"}
        elif cmd == "resume":
            engine.paused = False
            broadcast_status()
            reply = {"ok": True, "action": "resumed"}
        elif cmd == "toggle_pause":
            engine.paused = not engine.paused and _busy
            broadcast_status()
            reply = {"ok": True, "action": "paused" if engine.paused else "resumed"}
        elif cmd == "slower":
            reply = {"ok": True, "speed": set_speed(engine.speed - SPEED_STEP)}
        elif cmd == "faster":
            reply = {"ok": True, "speed": set_speed(engine.speed + SPEED_STEP)}
        elif cmd == "set_speed":
            reply = {"ok": True, "speed": set_speed(msg.get("speed", engine.speed))}
        elif cmd == "skip_forward":
            skip(1)
            reply = {"ok": True, "action": "skip_forward"}
        elif cmd == "skip_back":
            skip(-1)
            reply = {"ok": True, "action": "skip_back"}
        elif cmd == "set_voice":
            set_voice(str(msg.get("voice", "")))
            reply = {"ok": True, "voice": _cfg.get("voice", "")}
        elif cmd == "calibrate":
            if _busy:
                reply = {"ok": False, "error": "stop playback before calibrating"}
            else:
                reply = run_calibrate()
        elif cmd == "status":
            reply = status_dict()
        elif cmd == "subscribe":
            conn.sendall((json.dumps(status_dict()) + "\n").encode())
            _status_listeners.append(conn)
            return
        elif cmd == "ping":
            reply = {"ok": True, "pong": True}
        elif cmd == "show_ui":
            schedule_ui("show")
            reply = {"ok": True}
        else:
            reply = {"ok": False, "error": "unknown_cmd"}
        conn.sendall((json.dumps(reply) + "\n").encode())
    except Exception as exc:
        try:
            conn.sendall((json.dumps({"ok": False, "error": str(exc)}) + "\n").encode())
        except OSError:
            pass
    finally:
        if conn not in _status_listeners:
            conn.close()


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

def acquire_single_instance() -> None:
    fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("Another kokoro-speak daemon holds the lock; exiting.", file=sys.stderr)
        sys.exit(1)
    # Keep the fd open for the process lifetime
    globals()["_lock_fd"] = fd


def main() -> int:
    global _cfg, _profile, _voices

    acquire_single_instance()

    if not MODEL_FP32.exists() or not VOICES_PATH.exists():
        print(f"Missing model files under {SHARE / 'models'}", file=sys.stderr)
        return 1

    _profile = load_auto_profile()
    _cfg = load_user_config()
    engine.speed = _cfg["speed"]

    try:
        import onnxruntime as ort

        hw.onnx_providers = ort.get_available_providers()
    except Exception as exc:
        print(f"onnxruntime import failed: {exc}", file=sys.stderr)
        return 1

    print(f"kokoro-speak {__version__} starting", flush=True)
    print(f"hardware: {hw.summary()}", flush=True)
    print(f"providers: {hw.onnx_providers}", flush=True)
    print(f"profile: {_profile}", flush=True)

    vram.start()
    engine.start()
    backend.start()

    raw_voices = list(backend.kokoro.get_voices())
    prioritized = [v for v in VOICE_PRIORITY if v in raw_voices]
    _voices = prioritized + sorted(v for v in raw_voices if v not in prioritized)

    print(
        f"Ready [{backend.name}]. voice={_cfg['voice']} speed={engine.speed} "
        f"voices={len(_voices)}",
        flush=True,
    )

    threading.Thread(target=_backend_watchdog, daemon=True).start()

    if SOCKET_PATH.exists():
        SOCKET_PATH.unlink()
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(SOCKET_PATH))
    SOCKET_PATH.chmod(0o600)
    server.listen(16)
    print(f"Listening on {SOCKET_PATH}", flush=True)

    def shutdown(*_args):
        stop()
        engine.close()
        server.close()
        if SOCKET_PATH.exists():
            SOCKET_PATH.unlink()
        sys.exit(0)

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    while True:
        conn, _ = server.accept()
        threading.Thread(target=handle_client, args=(conn,), daemon=True).start()


if __name__ == "__main__":
    raise SystemExit(main())
