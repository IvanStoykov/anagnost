"""Configuration: user prefs (config.toml) layered over machine profile (auto.toml).

config.toml  — things the user chooses: voice, speed, lang, show_controls.
auto.toml    — written by bench.py calibration, not meant to be hand-edited:
               backend order, CPU threads, CUDA arena size, VRAM thresholds,
               measured RTF numbers.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

HOME = Path.home()
SHARE = Path(os.environ.get("KOKORO_SPEAK_HOME", HOME / ".local/share/kokoro-speak"))
CONFIG_DIR = HOME / ".config/kokoro-speak"
CONFIG_PATH = CONFIG_DIR / "config.toml"
AUTO_PATH = CONFIG_DIR / "auto.toml"

MODEL_FP32 = SHARE / "models" / "kokoro-v1.0.onnx"
MODEL_FP16 = SHARE / "models" / "kokoro-v1.0.fp16.onnx"
MODEL_INT8 = SHARE / "models" / "kokoro-v1.0.int8.onnx"
VOICES_PATH = SHARE / "models" / "voices-v1.0.bin"

SAMPLE_RATE = 24000

USER_DEFAULTS = {
    "voice": "af_heart",
    "speed": 1.10,
    "lang": "en-us",
    "show_controls": True,
}

# Safe pre-calibration profile; replaced by bench.py output in auto.toml.
AUTO_DEFAULTS = {
    "backend_order": ["cuda", "cpu"],
    "cpu_threads": 4,
    "cuda_arena_mb": 1024,
    "vram_min_mb": 1800,
    "rtf_cuda": 0.0,
    "rtf_cpu": 0.0,
}

SPEED_MIN, SPEED_MAX, SPEED_STEP = 0.5, 2.0, 0.05


def clamp_speed(speed: float) -> float:
    stepped = round(round(float(speed) / SPEED_STEP) * SPEED_STEP, 2)
    return max(SPEED_MIN, min(SPEED_MAX, stepped))


def load_user_config() -> dict:
    cfg = dict(USER_DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            with CONFIG_PATH.open("rb") as f:
                data = tomllib.load(f)
        except (tomllib.TOMLDecodeError, OSError):
            data = {}
        for k in USER_DEFAULTS:
            if k in data:
                cfg[k] = data[k]
        audio = data.get("audio_pipeline") or {}
        if "default_voice" in audio:
            cfg["voice"] = audio["default_voice"]
        if "default_lang" in audio:
            cfg["lang"] = audio["default_lang"]
        if "speed_factor" in audio:
            cfg["speed"] = audio["speed_factor"]
    cfg["speed"] = clamp_speed(cfg["speed"])
    return cfg


def save_user_config(cfg: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        "# Kokoro Speak — user preferences (the control bar edits this too)\n\n"
        f'voice = "{cfg["voice"]}"\n'
        f"speed = {float(cfg['speed']):.2f}\n"
        f'lang = "{cfg["lang"]}"\n'
        f"show_controls = {str(bool(cfg.get('show_controls', True))).lower()}\n"
    )


def load_auto_profile() -> dict:
    profile = dict(AUTO_DEFAULTS)
    if AUTO_PATH.exists():
        try:
            with AUTO_PATH.open("rb") as f:
                data = tomllib.load(f)
        except (tomllib.TOMLDecodeError, OSError):
            data = {}
        for k in AUTO_DEFAULTS:
            if k in data:
                profile[k] = data[k]
    return profile


def save_auto_profile(profile: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    order = ", ".join(f'"{b}"' for b in profile["backend_order"])
    AUTO_PATH.write_text(
        "# Kokoro Speak — machine profile. Written by `speak-selection calibrate`.\n"
        "# Hand-edits are overwritten on the next calibration.\n\n"
        f"backend_order = [{order}]  # measured fastest-first\n"
        f"cpu_threads = {int(profile['cpu_threads'])}\n"
        f"cuda_arena_mb = {int(profile['cuda_arena_mb'])}\n"
        f"vram_min_mb = {int(profile['vram_min_mb'])}  # free VRAM needed to engage CUDA\n"
        f"rtf_cuda = {float(profile.get('rtf_cuda', 0.0)):.4f}  # measured real-time factor\n"
        f"rtf_cpu = {float(profile.get('rtf_cpu', 0.0)):.4f}\n"
    )
