"""DSP primitives for the HackRF SSTV bridge.

Handles conversion between hackrf_transfer's raw interleaved int8 IQ and
numpy complex arrays, gapless streaming resampling between the HackRF sample
rate and the audio rate, NFM/USB/LSB modulation and demodulation, and the
audio conditioning + squelch detection chain.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import signal

INT8_FULL_SCALE = 127.0


def int8_to_iq(raw: bytes) -> np.ndarray:
    """Convert raw hackrf_transfer bytes (interleaved int8 I,Q) to complex64."""
    a = np.frombuffer(raw, dtype=np.int8)
    if a.size % 2:
        raise ValueError("odd byte count in IQ stream")
    f = a.astype(np.float32) * (1.0 / 128.0)
    return (f[0::2] + 1j * f[1::2]).astype(np.complex64)


def iq_to_int8(iq: np.ndarray) -> bytes:
    """Convert a complex array to interleaved int8 bytes, clipping to full scale."""
    iq = np.asarray(iq, dtype=np.complex64)
    out = np.empty(iq.size * 2, dtype=np.int8)
    out[0::2] = np.clip(iq.real, -1.0, 1.0) * INT8_FULL_SCALE
    out[1::2] = np.clip(iq.imag, -1.0, 1.0) * INT8_FULL_SCALE
    return out.tobytes()


class StreamingResampler:
    """Gapless, duplicate-free streaming wrapper around scipy.signal.resample_poly.

    Feed consecutive chunks of one continuous signal; each call returns only
    the outputs whose filter support lies fully inside the buffered input, so
    chunk boundaries produce no transients, gaps or duplicated samples.
    Chunk lengths must be multiples of the resampling grid (down / gcd(up, down)).
    """

    def __init__(self, up: int, down: int, carry_inputs: int = 8192):
        if up < 1 or down < 1:
            raise ValueError("up and down must be >= 1")
        self.up = up
        self.down = down
        m = max(up, down)
        self._taps_half = 10 * m
        self._grid = down // math.gcd(up, down)
        carry = max(int(carry_inputs), 4 * self._taps_half // up)
        self._carry_n = ((carry + self._grid - 1) // self._grid) * self._grid
        self._carry = np.zeros(0, dtype=np.complex64)
        self._abs_in = 0
        self._emitted = 0

    @property
    def carry_n(self) -> int:
        return self._carry_n

    @property
    def emitted(self) -> int:
        """Absolute index of the next output sample that will be emitted."""
        return self._emitted

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.complex64)
        if x.size == 0:
            return np.zeros(0, dtype=np.complex64)
        if x.size % self._grid:
            raise ValueError(
                f"chunk of {x.size} samples is not a multiple of the resampling grid ({self._grid})"
            )
        buf = np.concatenate([self._carry, x]) if self._carry.size else x
        buf_start = self._abs_in - self._carry.size
        y = signal.resample_poly(buf, self.up, self.down)
        out_start = buf_start * self.up // self.down
        k_lo = out_start + (self._taps_half + self.down - 1) // self.down
        k_hi = out_start + (buf.size * self.up - self._taps_half) // self.down
        emit_lo = max(k_lo, self._emitted)
        if emit_lo <= k_hi:
            out = y[emit_lo - out_start : k_hi - out_start + 1].copy()
            self._emitted = k_hi + 1
        else:
            out = np.zeros(0, dtype=np.complex64)
        self._carry = buf[-self._carry_n :] if buf.size > self._carry_n else buf
        self._abs_in += x.size
        return out


def modulate_baseband(
    audio: np.ndarray, modulation: str, deviation_hz: float, rate: int
) -> np.ndarray:
    """Modulate normalized audio (-1..1) at the audio rate into complex baseband.

    The result is peak-normalized to 0.9 so it can be converted to int8 IQ
    without per-chunk gain pumping.
    """
    a = np.asarray(audio, dtype=np.float64)
    if modulation == "nfm":
        phase = 2.0 * np.pi * np.cumsum(a * deviation_hz) / rate
        iq = np.exp(1j * phase)
    elif modulation == "usb":
        iq = signal.hilbert(a)
    elif modulation == "lsb":
        iq = np.conj(signal.hilbert(a))
    else:
        raise ValueError(f"unknown modulation {modulation!r}")
    iq = iq.astype(np.complex64)
    peak = float(np.max(np.abs(iq))) if iq.size else 0.0
    if peak > 0:
        iq *= 0.9 / peak
    return iq


def tx_int8_chunks(bb: np.ndarray, up: int, chunk_inputs: int = 22050):
    """Yield int8 IQ bytes at the upsampled (HackRF) rate for a whole transmission.

    The yielded stream is exactly ``len(bb) * up`` samples, aligned to absolute
    sample 0 (leading filter-transient outputs are replaced by zeros).
    """
    bb = np.asarray(bb, dtype=np.complex64)
    res = StreamingResampler(up, 1, carry_inputs=4096)
    total_out = bb.size * up
    pieces: list[tuple[int, np.ndarray]] = []
    cursor = 0

    def assemble(out: np.ndarray):
        nonlocal cursor
        if out.size == 0:
            return
        start = res.emitted - out.size
        if start > cursor:
            pieces.append((cursor, np.zeros(start - cursor, dtype=np.complex64)))
            cursor = start
        pieces.append((start, out))
        cursor = start + out.size

    for start in range(0, bb.size, chunk_inputs):
        assemble(res.process(bb[start : start + chunk_inputs]))
    while cursor < total_out:
        before = cursor
        assemble(res.process(np.zeros(res.carry_n, dtype=np.complex64)))
        if cursor == before:
            break

    pos = 0
    for start, arr in pieces:
        if pos >= total_out:
            break
        if start > pos:
            yield iq_to_int8(np.zeros(start - pos, dtype=np.complex64))
            pos = start
        end = min(start + arr.size, total_out)
        if end > start:
            yield iq_to_int8(arr[: end - start])
            pos = end
    if pos < total_out:
        yield iq_to_int8(np.zeros(total_out - pos, dtype=np.complex64))


class BasebandDemod:
    """Complex baseband at the audio rate -> conditioned audio + squelch RMS.

    NFM demodulation is a phase discriminator normalized by the configured
    deviation. USB/LSB select the wanted half of the baseband spectrum with an
    FFT brickwall filter (overlap-save, so chunk edges stay clean) and take the
    real part. The audio is band-pass filtered to the SSTV tone range
    (300-3000 Hz) and the squelch detector measures RMS in the 1000-2500 Hz
    SSTV band.
    """

    SSB_CONTEXT = 8192

    def __init__(self, cfg):
        self.cfg = cfg
        self.modulation = cfg.modulation
        rate = float(cfg.audio_rate)
        nyquist_guard = 0.45 * rate
        self._ssb_ctx = np.zeros(0, dtype=np.complex64)
        self._prev = None
        self._bp_b = signal.firwin(
            129, [300.0, min(3000.0, nyquist_guard)], pass_zero=False, fs=rate
        )
        self._bp_zi = np.zeros(len(self._bp_b) - 1)
        self._sq_b = signal.firwin(
            129, [1000.0, min(2500.0, nyquist_guard)], pass_zero=False, fs=rate
        )
        self._sq_zi = np.zeros(len(self._sq_b) - 1)

    def process(self, bb: np.ndarray) -> tuple[np.ndarray, float]:
        bb = np.asarray(bb, dtype=np.complex64)
        if bb.size == 0:
            return np.zeros(0, dtype=np.float32), 0.0
        if self.modulation == "nfm":
            audio = self._demod_nfm(bb)
        else:
            audio = self._demod_ssb(bb)
        clean, self._bp_zi = signal.lfilter(self._bp_b, [1.0], audio, zi=self._bp_zi)
        sq, self._sq_zi = signal.lfilter(self._sq_b, [1.0], clean, zi=self._sq_zi)
        rms = float(np.sqrt(np.mean(sq**2))) if sq.size else 0.0
        return clean.astype(np.float32), rms

    def _demod_nfm(self, bb: np.ndarray) -> np.ndarray:
        if bb.size == 1:
            d = np.zeros(1, dtype=np.float32)
        else:
            d = np.angle(bb[1:] * np.conj(bb[:-1])).astype(np.float32)
            if self._prev is None:
                d = np.concatenate([[0.0], d])
            else:
                first = np.angle(bb[0] * np.conj(self._prev))
                d = np.concatenate([[first], d])
        self._prev = bb[-1]
        hz = d * (self.cfg.audio_rate / (2.0 * np.pi))
        return hz / self.cfg.fm_deviation_hz

    def _demod_ssb(self, bb: np.ndarray) -> np.ndarray:
        ctx = self._ssb_ctx
        x = np.concatenate([ctx, bb]) if ctx.size else bb
        spectrum = np.fft.fft(x)
        freqs = np.fft.fftfreq(x.size)
        if self.modulation == "usb":
            spectrum[freqs < 0] = 0.0
        else:
            spectrum[freqs > 0] = 0.0
        y = np.fft.ifft(spectrum)
        out = y[ctx.size :]
        self._ssb_ctx = x[-self.SSB_CONTEXT :] if x.size > self.SSB_CONTEXT else x
        return out.real.astype(np.float32)


class RxChain:
    """Streaming HackRF raw int8 IQ -> conditioned SSTV audio + squelch RMS.

    Accepts arbitrarily framed byte chunks; internally buffers until a whole
    number of resampling-grid units is available.
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._decim = max(cfg.decim, 1)
        self._unit_bytes = 2 * self._decim
        self._pending = bytearray()
        self._res = StreamingResampler(1, self._decim, carry_inputs=8192)
        self._demod = BasebandDemod(cfg)

    def process(self, raw: bytes) -> tuple[np.ndarray, float]:
        self._pending += raw
        n = (len(self._pending) // self._unit_bytes) * self._unit_bytes
        if n == 0:
            return np.zeros(0, dtype=np.float32), 0.0
        data = bytes(self._pending[:n])
        del self._pending[:n]
        bb = self._res.process(int8_to_iq(data))
        return self._demod.process(bb)
