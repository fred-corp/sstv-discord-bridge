"""Test doubles and helpers."""

from __future__ import annotations

import threading

import numpy as np

from sstv_bridge.dsp import iq_to_int8, modulate_baseband, tx_int8_chunks


class FakeRadio:
    """Byte-stream fake implementing the same interface as radio.HackRF.

    feed() appends arbitrary bytes; read_chunk() returns exactly chunk_bytes
    once enough data is buffered, otherwise blocks until fed or stopped.
    transmit() records the full IQ stream in tx_log (optionally gated by
    tx_gate so tests can pause the worker mid-transmission).
    """

    def __init__(self, chunk_bytes: int):
        self.chunk_bytes = chunk_bytes
        self._buf = bytearray()
        self._cond = threading.Condition()
        self.tx_log: list[bytes] = []
        self.tx_started = threading.Event()
        self.tx_gate = threading.Event()
        self.tx_gate.set()
        self.blocking = threading.Event()
        self.rx_running = False
        self.stopped = False

    def start_rx(self):
        with self._cond:
            self.rx_running = True
            self._cond.notify_all()

    def stop_rx(self):
        with self._cond:
            self.rx_running = False
            self._cond.notify_all()

    def feed(self, data: bytes):
        with self._cond:
            self._buf += data
            self._cond.notify_all()

    def feed_iq(self, iq: np.ndarray):
        self.feed(iq_to_int8(iq))

    def feed_silence(self, n: int = 1):
        for _ in range(n):
            self.feed(bytes(self.chunk_bytes))

    def read_chunk(self, timeout: float = 1.0):
        with self._cond:
            self.blocking.set()
            self._cond.wait_for(
                lambda: len(self._buf) >= self.chunk_bytes or self.stopped,
                timeout=None,
            )
            self.blocking.clear()
            if len(self._buf) >= self.chunk_bytes:
                out = bytes(self._buf[: self.chunk_bytes])
                del self._buf[: self.chunk_bytes]
                return out
            return None

    def transmit(self, chunks, duration_s: float = 0.0):
        self.tx_started.set()
        self.tx_gate.wait(timeout=60)
        self.tx_log.append(b"".join(chunks))

    def drain(self):
        with self._cond:
            self._buf.clear()

    def stop(self):
        with self._cond:
            self.stopped = True
            self._cond.notify_all()


def tone_audio(cfg, freq: float = 1900.0, amp: float = 0.5, seconds: float = 10.0) -> np.ndarray:
    t = np.arange(int(seconds * cfg.audio_rate)) / cfg.audio_rate
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def modulated_chunks(cfg, audio: np.ndarray, modulation: str | None = None) -> list[bytes]:
    mod = modulation or cfg.modulation
    bb = modulate_baseband(audio, mod, cfg.fm_deviation_hz, cfg.audio_rate)
    return list(tx_int8_chunks(bb, max(cfg.decim, 1)))
