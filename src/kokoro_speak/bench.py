"""Self-calibration: benchmark synthesis backends on this machine, pick the
fastest, and write ~/.config/kokoro-speak/auto.toml.

Runs inside the daemon (`speak-selection calibrate`) or standalone:
    python -m kokoro_speak.bench

Matrix:
- cpu-fp32 at several thread counts (thread count is the biggest CPU factor)
- cuda-fp16 when an NVIDIA GPU + CUDA EP + enough free VRAM are present,
  with the memory arena sized from what the probe actually leaves free and
  a long-sentence stress pass to prove the arena doesn't OOM mid-read
  (the old fixed 750MB arena caused exactly that: 68 skipped sentences)
"""

from __future__ import annotations

import gc
import time
from typing import Callable

import numpy as np

from .config import (
    MODEL_FP16,
    MODEL_FP32,
    VOICES_PATH,
    load_auto_profile,
    save_auto_profile,
)
from .hardware import HardwareInfo, gpu_free_vram_mb

PROBES = [
    "Hello! This is Kokoro Speak.",
    "The quick brown fox jumps over the lazy dog while the evening crowd "
    "gathers near the riverbank to watch the fireworks.",
    "Calibration measures how long synthesis takes relative to the audio it "
    "produces, so the daemon can choose the fastest backend on this machine, "
    "size the GPU memory arena safely, and keep time to first audio low "
    "enough that pressing the hotkey feels instant, like it does on a Mac.",
]

ARENA_FLOOR_MB = 768
ARENA_CAP_MB = 2048
VRAM_RESERVE_MB = 900


def _make_session(backend: str, threads: int, arena_mb: int):
    import onnxruntime as ort
    from kokoro_onnx import Kokoro

    ort.set_default_logger_severity(4)
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    if backend == "cuda":
        model = MODEL_FP16 if MODEL_FP16.exists() else MODEL_FP32
        providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": 0,
                    "gpu_mem_limit": arena_mb * 1024 * 1024,
                    "arena_extend_strategy": "kNextPowerOfTwo",
                    "cudnn_conv_algo_search": "DEFAULT",
                    "do_copy_in_default_stream": True,
                },
            ),
            "CPUExecutionProvider",
        ]
    else:
        model = MODEL_FP32
        providers = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(model), sess_options=opts, providers=providers)
    if backend == "cuda" and "CUDAExecutionProvider" not in sess.get_providers():
        raise RuntimeError("CUDA EP not active")
    return Kokoro.from_session(sess, str(VOICES_PATH))


def _measure(kokoro, voice: str = "af_heart") -> tuple[float, float]:
    """Returns (RTF, TTFA-ish). RTF = synth seconds per audio second."""
    kokoro.create("Warm up.", voice=voice, speed=1.0, lang="en-us", trim=False)
    total_t = 0.0
    total_audio = 0.0
    ttfa = None
    for probe in PROBES:
        t0 = time.perf_counter()
        audio, sr = kokoro.create(
            probe, voice=voice, speed=1.0, lang="en-us", trim=False
        )
        dt = time.perf_counter() - t0
        if ttfa is None:
            ttfa = dt
        total_t += dt
        total_audio += len(audio) / sr
    return (total_t / max(total_audio, 1e-6)), (ttfa or 0.0)


def run_calibration(
    hw: HardwareInfo, progress: Callable[[str], None] = print
) -> dict:
    profile = load_auto_profile()
    results: dict[str, float] = {}

    progress(f"calibrate: {hw.summary()}")

    # --- CPU thread sweep ---------------------------------------------------
    cpu_count = max(2, hw.cpu_count)
    candidates = sorted({min(t, cpu_count) for t in (2, 4, 6, 8)})
    best_threads, best_rtf, best_ttfa = candidates[0], float("inf"), 0.0
    for threads in candidates:
        kokoro = None
        try:
            kokoro = _make_session("cpu", threads, 0)
            rtf, ttfa = _measure(kokoro)
            results[f"cpu-{threads}t"] = rtf
            progress(f"calibrate: cpu fp32 {threads} threads -> RTF {rtf:.3f}")
            if rtf < best_rtf:
                best_threads, best_rtf, best_ttfa = threads, rtf, ttfa
        except Exception as exc:
            progress(f"calibrate: cpu {threads} threads failed: {exc}")
        finally:
            del kokoro
            gc.collect()
    profile["cpu_threads"] = best_threads
    profile["rtf_cpu"] = round(best_rtf, 4)
    progress(
        f"calibrate: best CPU = {best_threads} threads "
        f"(RTF {best_rtf:.3f}, first-chunk {best_ttfa:.2f}s)"
    )

    # --- CUDA ---------------------------------------------------------------
    cuda_rtf = 0.0
    free = gpu_free_vram_mb()
    can_cuda = (
        hw.has_nvidia
        and "CUDAExecutionProvider" in hw.onnx_providers
        and free is not None
        and free >= ARENA_FLOOR_MB + VRAM_RESERVE_MB
    )
    if can_cuda:
        arena = int(min(ARENA_CAP_MB, max(ARENA_FLOOR_MB, free - VRAM_RESERVE_MB)))
        kokoro = None
        try:
            kokoro = _make_session("cuda", 2, arena)
            cuda_rtf, cuda_ttfa = _measure(kokoro)
            # Stress: three long passages back-to-back; proves the arena
            # survives sustained synthesis instead of OOMing mid-read.
            for _ in range(3):
                kokoro.create(
                    PROBES[-1], voice="am_adam", speed=1.0, lang="en-us", trim=False
                )
            results["cuda-fp16"] = cuda_rtf
            profile["cuda_arena_mb"] = arena
            profile["rtf_cuda"] = round(cuda_rtf, 4)
            progress(
                f"calibrate: cuda fp16 arena={arena}MiB -> RTF {cuda_rtf:.3f} "
                f"(first-chunk {cuda_ttfa:.2f}s)"
            )
        except Exception as exc:
            progress(f"calibrate: cuda unusable ({exc}); staying CPU-first")
            cuda_rtf = 0.0
        finally:
            del kokoro
            gc.collect()
    else:
        progress(f"calibrate: CUDA skipped (gpu={hw.gpu}, free VRAM={free} MiB)")

    # --- pick order -----------------------------------------------------------
    if cuda_rtf and cuda_rtf < best_rtf * 0.8:
        profile["backend_order"] = ["cuda", "cpu"]
        # Engage CUDA only when this much is free at speak time
        profile["vram_min_mb"] = ARENA_FLOOR_MB + VRAM_RESERVE_MB
    else:
        profile["backend_order"] = ["cpu", "cuda"]
    save_auto_profile(profile)
    progress(f"calibrate: backend order {profile['backend_order']} -> auto.toml")
    return profile


def main() -> int:
    hw = HardwareInfo()
    try:
        import onnxruntime as ort

        hw.onnx_providers = ort.get_available_providers()
    except Exception as exc:
        print(f"onnxruntime unavailable: {exc}")
        return 1
    profile = run_calibration(hw)
    print(profile)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
