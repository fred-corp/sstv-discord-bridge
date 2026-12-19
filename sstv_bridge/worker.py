"""Radio worker: owns the HackRF and runs the LISTENING/RECEIVING/TRANSMITTING
state machine that arbitrates between Discord TX requests and SSTV reception.

One thread owns the device (the HackRF is half-duplex). While TRANSMITTING no
reception happens, so received images can only be posted when not transmitting.
TX requests are rejected while RECEIVING (squelch open or decoding in progress).
"""

from __future__ import annotations

import collections
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from PIL import Image

from .codec import (
    decode_with_fallback,
    encode_image,
    mode_display_name,
    prepare_audio,
    spectral_peaks,
    to_png_bytes,
    to_wav_bytes,
)
from .dsp import RxChain, modulate_baseband, tx_int8_chunks

log = logging.getLogger(__name__)


class RadioState(Enum):
    LISTENING = "listening"
    RECEIVING = "receiving"
    TRANSMITTING = "transmitting"


@dataclass
class TxRequest:
    image: Image.Image
    label: str = ""
    meta: dict = field(default_factory=dict)


class RadioWorker(threading.Thread):
    def __init__(self, cfg, radio, on_event=None):
        super().__init__(name="radio-worker", daemon=True)
        self.cfg = cfg
        self.radio = radio
        self.on_event = on_event or (lambda event: None)
        self._tx_queue: queue.Queue[TxRequest] = queue.Queue()
        self._pending: TxRequest | None = None
        self._state = RadioState.LISTENING
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._chain: RxChain | None = None
        self._squelch_open = False
        self._above = 0
        self._hang = 0
        self._capture: list[np.ndarray] = []
        self._capture_n = 0
        self._prebuffer: collections.deque[np.ndarray] = collections.deque(
            maxlen=cfg.prebuffer_chunks
        )
        self._last_clip_warn = 0.0

    @property
    def state(self) -> RadioState:
        with self._lock:
            return self._state

    def _set_state(self, state: RadioState):
        with self._lock:
            if self._state != state:
                self._state = state
                log.info("radio state -> %s", state.value)

    def request_tx(self, image: Image.Image, label: str = "", meta: dict | None = None) -> bool:
        """Queue an image for transmission. Returns False only when the queue is full.

        Queued images wait while the receiver is busy and are transmitted in
        FIFO order once it becomes free.
        """
        with self._lock:
            waiting = self._tx_queue.qsize() + (1 if self._pending is not None else 0)
            if waiting >= self.cfg.tx_queue_max:
                log.warning("TX queue full (%d waiting), rejecting: %s", waiting, label)
                return False
            self._tx_queue.put(TxRequest(image=image, label=label, meta=meta or {}))
            log.info("TX request queued (%d waiting): %s", waiting + 1, label)
            return True

    def stop(self):
        self._stop_event.set()

    def run(self):
        cfg = self.cfg
        self._chain = RxChain(cfg)
        failures = 0
        try:
            self.radio.start_rx()
            while not self._stop_event.is_set():
                with self._lock:
                    req = self._pending
                    if req is None:
                        try:
                            req = self._tx_queue.get_nowait()
                        except queue.Empty:
                            req = None
                    if req is not None and (
                        self._squelch_open or self._state == RadioState.RECEIVING
                    ):
                        if self._pending is None:
                            self._pending = req
                            log.info(
                                "TX request waiting for receiver to become free: %s",
                                req.label,
                            )
                        req = None
                    elif req is not None:
                        self._pending = None
                if req is not None:
                    self._do_tx(req)
                    self._chain = RxChain(cfg)
                    self._reset_rx_state()
                    try:
                        self.radio.start_rx()
                    except Exception as exc:
                        log.error("failed to restart RX after TX: %s", exc)
                    continue
                try:
                    raw = self.radio.read_chunk(timeout=1.0)
                except Exception as exc:
                    failures += 1
                    log.error("RX error: %s", exc)
                    if self._stop_event.wait(timeout=min(30.0, 2.0 * failures)):
                        break
                    self._chain = RxChain(cfg)
                    self._reset_rx_state()
                    try:
                        self.radio.start_rx()
                    except Exception as exc2:
                        log.error("RX restart failed: %s", exc2)
                    continue
                failures = 0
                if raw is None:
                    continue
                self._warn_iq_clipping(raw)
                audio, rms = self._chain.process(raw)
                self._handle_audio(audio, rms)
        finally:
            self.radio.stop()
            log.info("radio worker stopped")

    def _reset_rx_state(self):
        self._squelch_open = False
        self._above = 0
        self._hang = 0
        self._capture = []
        self._capture_n = 0
        self._prebuffer.clear()
        self._set_state(RadioState.LISTENING)

    def _warn_iq_clipping(self, raw: bytes):
        now = time.monotonic()
        if now - self._last_clip_warn < 30.0:
            return
        a = np.frombuffer(raw, dtype=np.int8)
        if a.size == 0:
            return
        frac = float(np.count_nonzero((a >= 127) | (a <= -128))) / a.size
        if frac > 0.01:
            self._last_clip_warn = now
            log.warning(
                "IQ clipping: %.1f%% of samples at full scale - lower "
                "HACKRF_RX_LNA_DB / HACKRF_RX_VGA_DB",
                frac * 100.0,
            )

    def _handle_audio(self, audio: np.ndarray, rms: float):
        cfg = self.cfg
        log.debug("rx chunk rms=%.4f (threshold %.4f)", rms, cfg.squelch_threshold)
        self._prebuffer.append(audio)
        above = rms >= cfg.squelch_threshold
        if above:
            self._above += 1
            self._hang = 0
            if not self._squelch_open and self._above >= cfg.squelch_attack_chunks:
                self._squelch_open = True
                self._capture = list(self._prebuffer)
                self._capture_n = sum(len(a) for a in self._capture)
                self._set_state(RadioState.RECEIVING)
                log.info("squelch open (rms=%.4f) - receiving", rms)
            elif self._squelch_open:
                self._capture.append(audio)
                self._capture_n += len(audio)
        else:
            self._above = 0
            if self._squelch_open:
                self._hang += 1
                self._capture.append(audio)
                self._capture_n += len(audio)
        if self._squelch_open:
            if self._hang >= cfg.squelch_hang_chunks:
                self._finalize_capture()
            elif self._capture_n >= cfg.max_capture_samples:
                log.warning(
                    "capture limit reached (%.1f s) - finalizing", cfg.max_capture_s
                )
                self._finalize_capture()

    def _finalize_capture(self):
        cfg = self.cfg
        self._squelch_open = False
        self._above = 0
        self._hang = 0
        audio = (
            np.concatenate(self._capture)
            if self._capture
            else np.zeros(0, dtype=np.float32)
        )
        self._capture = []
        self._capture_n = 0
        duration = len(audio) / cfg.audio_rate
        if duration < cfg.min_capture_s:
            log.info("signal too short (%.2f s) - ignoring", duration)
            self._set_state(RadioState.LISTENING)
            return
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
        log.info("capture: %.1f s, peak=%.3f, rms=%.3f", duration, peak, rms)
        audio = prepare_audio(audio)
        if cfg.save_captures:
            try:
                os.makedirs(cfg.capture_dir, exist_ok=True)
                path = os.path.join(
                    cfg.capture_dir, time.strftime("capture_%Y%m%d_%H%M%S") + ".wav"
                )
                with open(path, "wb") as fh:
                    fh.write(to_wav_bytes(audio, cfg.audio_rate))
                log.info("saved capture to %s", path)
            except OSError as exc:
                log.warning("could not save capture: %s", exc)
        peaks = spectral_peaks(audio, cfg.audio_rate)
        if peaks:
            log.info(
                "strongest tones in capture: %s",
                ", ".join(f"{f} Hz" for f, _ in peaks),
            )
        log.info("decoding %.1f s of captured audio", duration)
        try:
            images, used_mode, guessed = decode_with_fallback(
                audio,
                cfg.audio_rate,
                preferred_mode=cfg.sstv_mode,
                force_mode=None if cfg.rx_mode == "AUTO" else cfg.rx_mode,
            )
        except Exception as exc:
            log.error("SSTV decode failed: %s", exc)
            images, used_mode, guessed = [], None, False
        for img in images:
            info = img.info or {}
            mode = info.get("sstv_mode")
            complete = bool(info.get("sstv_complete", True))
            log.info(
                "decoded image: mode=%s complete=%s size=%s",
                mode_display_name(mode),
                complete,
                img.size,
            )
            self._emit(
                {
                    "type": "rx_image",
                    "png": to_png_bytes(img),
                    "mode": mode_display_name(mode) or used_mode or "unknown",
                    "complete": complete,
                    "guessed": guessed,
                }
            )
        if not images:
            log.info("no SSTV image found in capture")
        self._set_state(RadioState.LISTENING)
        self.radio.drain()

    def _do_tx(self, req: TxRequest):
        cfg = self.cfg
        self._set_state(RadioState.TRANSMITTING)
        self._emit({"type": "tx_started", "meta": req.meta, "label": req.label})
        log.info("TX started: %s", req.label)
        duration_s = 0.0
        try:
            audio = encode_image(req.image, cfg.sstv_mode, cfg.audio_rate)
            duration_s = len(audio) / cfg.audio_rate
            bb = modulate_baseband(
                audio.astype(np.float32) / 32768.0,
                cfg.modulation,
                cfg.fm_deviation_hz,
                cfg.audio_rate,
            )
            chunks = tx_int8_chunks(bb, max(cfg.decim, 1))
            self.radio.transmit(chunks, duration_s)
            log.info("TX complete: %s (%.1f s)", req.label, duration_s)
            self._emit(
                {
                    "type": "tx_result",
                    "meta": req.meta,
                    "status": "ok",
                    "label": req.label,
                    "duration_s": duration_s,
                }
            )
        except Exception as exc:
            log.error("TX failed: %s", exc)
            self._emit(
                {
                    "type": "tx_result",
                    "meta": req.meta,
                    "status": "error",
                    "label": req.label,
                    "error": str(exc),
                }
            )
        finally:
            self._set_state(RadioState.LISTENING)

    def _emit(self, event: dict):
        try:
            self.on_event(event)
        except Exception:
            log.exception("event handler failed")
