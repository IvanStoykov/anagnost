"""Persistent playback engine with streaming WSOLA time-stretch.

Synthesis always runs at speed 1.0; the feeder thread stretches to the
*current* speed on the fly. Speed changes take effect within one analysis
hop (~10ms) — no resynthesis, no cache invalidation, no gap. This is what
makes the control bar's speed buttons feel like macOS.

Pipeline:
  synth workers -> raw_q (1.0x chunks, tagged with sentence index)
  feeder thread -> WSOLA -> play_q (small stretched blocks)
  sounddevice callback -> speakers (persistent stream, zero-stuffed when idle)
"""

from __future__ import annotations

import queue
import threading

import numpy as np
import sounddevice as sd

from .config import SAMPLE_RATE

# WSOLA geometry @24kHz: 42ms window, ~10ms hops, ±6.7ms search.
_FRAME = 1024
_HS = 256
_TOL = 160
_BLOCK = 1024  # feeder output block pushed to play_q (~43ms)


class WSOLA:
    """Streaming WSOLA time-stretcher for mono float32.

    speed > 1 compresses time (faster), < 1 stretches it. Speed may change
    between any two output hops without discontinuity.
    """

    def __init__(self, frame: int = _FRAME, hs: int = _HS, tol: int = _TOL):
        self.frame = frame
        self.hs = hs
        self.tol = tol
        self.overlap = frame - hs
        win = np.hanning(frame).astype(np.float32)
        # Normalize so overlap-adding the window at hop hs sums to ~1
        # (raw Hann at hop N/4 has COLA gain 2.0 -> would double amplitude).
        cola = float(np.mean([win[n :: hs].sum() for n in range(hs)]))
        self.win = (win / cola).astype(np.float32)
        self.speed = 1.0
        self.reset()

    def reset(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)
        self.apos = 0
        self.acc = np.zeros(self.frame, dtype=np.float32)
        self.prev_win: np.ndarray | None = None
        self._flush_end: int | None = None

    def feed(self, samples: np.ndarray) -> None:
        if samples.size:
            self.buf = np.concatenate([self.buf, samples])

    def _ready(self) -> bool:
        return len(self.buf) >= self.apos + self.tol + self.frame

    def _emit_one(self) -> np.ndarray | None:
        """Overlap-add one frame; returns hs finalized samples or None.

        The analysis position advances deterministically by ha; the
        correlation search only phase-aligns the window within ±tol.
        Advancing from the *chosen* position instead would let the search
        drift on periodic content and break the output-duration contract.
        """
        if not self._ready():
            return None
        nominal = self.apos
        lo = max(0, nominal - self.tol)
        hi = nominal + self.tol
        if self.prev_win is not None and hi > lo:
            ref = self.prev_win[self.hs :]
            cands = np.lib.stride_tricks.sliding_window_view(
                self.buf[: hi + self.frame], self.frame
            )[lo : hi + 1]
            seg = cands[:, : self.overlap]
            num = seg @ ref
            den = np.linalg.norm(seg, axis=1) * (np.linalg.norm(ref) + 1e-9)
            p = lo + int(np.argmax(num / (den + 1e-9)))
        else:
            p = nominal
        windowed = self.win * self.buf[p : p + self.frame]
        self.acc += windowed
        out = self.acc[: self.hs].copy()
        self.acc[: -self.hs] = self.acc[self.hs :]
        self.acc[-self.hs :] = 0.0
        self.prev_win = windowed
        ha = max(1, int(round(self.hs * self.speed)))
        self.apos = nominal + ha
        # Consume input that's fully behind the search window
        cut = max(0, lo - self.frame)
        if cut:
            self.buf = self.buf[cut:]
            self.apos -= cut
            if self._flush_end is not None:
                self._flush_end -= cut
        return out

    def pull(self, n: int) -> np.ndarray:
        """Up to n stretched samples; fewer when input is starved."""
        parts = []
        got = 0
        while got < n:
            out = self._emit_one()
            if out is None:
                break
            parts.append(out)
            got += len(out)
        if not parts:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(parts)

    def flush(self) -> np.ndarray:
        """Drain remaining input (pad with zeros) + the accumulator tail."""
        self._flush_end = len(self.buf)  # absolute end of real input
        self.buf = np.concatenate(
            [self.buf, np.zeros(self.frame + self.tol, dtype=np.float32)]
        )
        parts = []
        while self.apos < self._flush_end:
            out = self._emit_one()
            if out is None:
                break
            parts.append(out)
        parts.append(self.acc[: self.overlap].copy())
        self.reset()
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class AudioEngine:
    """Persistent zero-stuffed OutputStream + stretch feeder + playhead."""

    def __init__(self) -> None:
        self.raw_q: queue.Queue = queue.Queue(maxsize=8)
        self.play_q: queue.Queue = queue.Queue(maxsize=3)
        self.play_gen = 0
        self.paused = False
        self.play_idx = 0  # sentence index currently being heard
        self._active: np.ndarray | None = None
        self._active_gen = 0
        self._read = 0
        self._stretcher = WSOLA()
        self.speed = 1.0  # read by the feeder every block
        self._stream: sd.OutputStream | None = None
        self._feeder: threading.Thread | None = None
        self._closed = False

    # -- lifecycle ---------------------------------------------------------

    def start(self) -> None:
        self._stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._callback,
            blocksize=1024,
            latency="high",
        )
        self._stream.start()
        self._feeder = threading.Thread(target=self._feeder_loop, daemon=True)
        self._feeder.start()

    def close(self) -> None:
        self._closed = True
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass

    def reopen_stream(self) -> bool:
        """Recover after audio-device loss (unplug, PipeWire restart)."""
        try:
            if self._stream is not None:
                try:
                    self._stream.close()
                except Exception:
                    pass
            self._stream = sd.OutputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                callback=self._callback,
                blocksize=1024,
                latency="high",
            )
            self._stream.start()
            return True
        except Exception:
            return False

    # -- control -----------------------------------------------------------

    def purge(self) -> None:
        """Stop current audio immediately; safe to call from any thread."""
        self.play_gen += 1
        self.paused = False
        for q in (self.raw_q, self.play_q):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def enqueue_raw(self, gen: int, idx: int, audio: np.ndarray | None,
                    timeout: float = 30.0) -> bool:
        """audio=None is the end-of-session sentinel (flushes the stretcher)."""
        if gen != self.play_gen:
            return False
        try:
            self.raw_q.put((gen, idx, audio), timeout=timeout)
            return True
        except queue.Full:
            return False

    # -- feeder ------------------------------------------------------------

    def _feeder_loop(self) -> None:
        local_gen = -1
        while not self._closed:
            try:
                gen, idx, audio = self.raw_q.get(timeout=0.1)
            except queue.Empty:
                continue
            if gen != self.play_gen:
                continue
            if gen != local_gen:
                self._stretcher.reset()
                local_gen = gen
            if idx >= 0:
                self.play_idx = idx
            if audio is None:
                tail = self._stretcher.flush()
                self._push_blocks(gen, tail)
                continue
            self._stretcher.feed(audio)
            while True:
                if gen != self.play_gen or self._closed:
                    break
                self._stretcher.speed = self.speed
                block = self._stretcher.pull(_BLOCK)
                if block.size == 0:
                    break
                if not self._put_play(gen, block):
                    break

    def _push_blocks(self, gen: int, samples: np.ndarray) -> None:
        for off in range(0, len(samples), _BLOCK):
            if gen != self.play_gen or self._closed:
                return
            self._put_play(gen, samples[off : off + _BLOCK])

    def _put_play(self, gen: int, block: np.ndarray) -> bool:
        while not self._closed:
            if gen != self.play_gen:
                return False
            try:
                self.play_q.put((gen, block), timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    # -- realtime callback -------------------------------------------------

    def _callback(self, outdata, frames, _time_info, status) -> None:  # noqa: ANN001
        if self.paused:
            outdata.fill(0.0)
            return
        offset = 0
        while offset < frames:
            if self._active is None:
                try:
                    gen, block = self.play_q.get_nowait()
                except queue.Empty:
                    outdata[offset:] = 0.0
                    break
                if gen != self.play_gen:
                    continue
                self._active = block
                self._active_gen = gen
                self._read = 0
            if self._active_gen != self.play_gen:
                self._active = None
                continue
            remaining = len(self._active) - self._read
            need = frames - offset
            if remaining <= need:
                outdata[offset : offset + remaining, 0] = self._active[self._read :]
                offset += remaining
                self._active = None
                self._read = 0
            else:
                outdata[offset:, 0] = self._active[self._read : self._read + need]
                self._read += need
                offset = frames

    # -- state -------------------------------------------------------------

    def queue_depths(self) -> tuple[int, int]:
        return self.raw_q.qsize(), self.play_q.qsize()

    def drained(self) -> bool:
        return self.raw_q.empty() and self.play_q.empty() and self._active is None
