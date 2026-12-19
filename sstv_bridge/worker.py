"""Radio worker: owns the HackRF and runs the LISTENING/RECEIVING/TRANSMITTING
state machine that arbitrates between Discord TX requests and SSTV reception.

One thread owns the device (the HackRF is half-duplex). While TRANSMITTING no
reception happens, so received images can only be posted when not transmitting.
TX requests are rejected while RECEIVING (squelch open or decoding in progress).
"""

from __future__ import annotations

import collections
import logging
import queue
import threading
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from PIL import Image

from .codec import decode_audio, encode_image, mode_display_name, to_png_bytes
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
        """Queue an image for transmission. Returns False if currently receiving."""
        with self._lock:
            if self._state == RadioState.RECEIVING:
                log.info(
                    "TX request rejected (radio RECEIVING, squelch_open=%s): %s",
                    self._squelch_open,
                    label,
                )
                return False
            self._tx_queue.put(TxRequest(image=image, label=label, meta=meta or {}))
            log.info("TX request queued: %s", label)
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
                req = self._poll_tx()
                if req is not None:
                    if self._squelch_open:
                        log.info("TX skipped, receiver busy: %s", req.label)
                        self._emit(
                            {
                                "type": "tx_result",
                                "meta": req.meta,
                                "status": "busy",
                                "label": req.label,
                            }
                        )
                        continue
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
                audio, rms = self._chain.process(raw)
                self._handle_audio(audio, rms)
        finally:
            self.radio.stop()
            log.info("radio worker stopped")

    def _poll_tx(self) -> TxRequest | None:
        try:
            return self._tx_queue.get_nowait()
        except queue.Empty:
            return None

    def _reset_rx_state(self):
        self._squelch_open = False
        self._above = 0
        self._hang = 0
        self._capture = []
        self._capture_n = 0
        self._prebuffer.clear()
        self._set_state(RadioState.LISTENING)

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
        log.info("decoding %.1f s of captured audio", duration)
        try:
            images = decode_audio(np.clip(audio, -1.0, 1.0), cfg.audio_rate)
        except Exception as exc:
            log.error("SSTV decode failed: %s", exc)
            images = []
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
                    "mode": mode_display_name(mode),
                    "complete": complete,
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
