"""SSTV encode/decode helpers built on the `sstv` package (Rust-backed)."""

from __future__ import annotations

import io
import logging
import wave

import numpy as np
import sstv
from PIL import Image

log = logging.getLogger(__name__)


def available_modes() -> list[str]:
    return sorted(name for name in dir(sstv.Mode) if name.isupper())


def get_mode(name: str):
    mode = getattr(sstv.Mode, name, None)
    if mode is None or not name.isupper():
        raise ValueError(
            f"unknown SSTV mode {name!r}; choose one of: {', '.join(available_modes())}"
        )
    return mode


def mode_display_name(mode) -> str:
    if mode is None:
        return "unknown"
    return str(mode).split(".")[-1].replace("_", " ").title()


def fit_image(img: Image.Image, width: int, height: int) -> Image.Image:
    """Resize to exactly (width, height), preserving aspect ratio, padded black."""
    img = img.convert("RGB")
    scale = min(width / img.width, height / img.height)
    new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    if new_size != img.size:
        img = img.resize(new_size, Image.LANCZOS)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(img, ((width - new_size[0]) // 2, (height - new_size[1]) // 2))
    return canvas


def encode_image(img: Image.Image, mode_name: str, sample_rate: int) -> np.ndarray:
    """Encode a PIL image into int16 SSTV audio samples at sample_rate."""
    mode = get_mode(mode_name)
    fitted = fit_image(img, mode.image_width, mode.image_height)
    return sstv.encode(fitted, mode, sample_rate=sample_rate)


def prepare_audio(samples: np.ndarray) -> np.ndarray:
    """Return float32 audio safe for the decoder.

    Hot captures are scaled down to 0.95 peak instead of being hard-clipped,
    which would distort the tones; quiet captures are left untouched.
    """
    a = np.asarray(samples, dtype=np.float32)
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak > 0.95:
        a = a * (0.95 / peak)
    return a


def decode_audio(samples: np.ndarray, sample_rate: int, mode_name: str | None = None) -> list[Image.Image]:
    """Decode with VIS auto-detection, or with a forced mode if mode_name is given."""
    a = np.asarray(samples)
    if a.dtype in (np.float32, np.float64):
        a = np.clip(a, -1.0, 1.0)
    mode = get_mode(mode_name) if mode_name else None
    return sstv.decode(a, sample_rate, mode=mode)


def decode_with_fallback(
    samples: np.ndarray,
    sample_rate: int,
    preferred_mode: str | None = None,
    force_mode: str | None = None,
) -> tuple[list[Image.Image], str | None, bool]:
    """Decode a capture. Returns (images, mode_name, guessed).

    With force_mode set, only that mode is tried. Otherwise the mode is
    auto-detected from the VIS header; if that finds nothing (missed or
    corrupted header), each supported mode is retried forced, preferred mode
    first. ``guessed`` is True when a fallback mode produced the image.
    """
    if force_mode:
        images = decode_audio(samples, sample_rate, force_mode)
        return images, mode_display_name(get_mode(force_mode)), False
    images = decode_audio(samples, sample_rate)
    if images:
        return images, mode_display_name(images[0].info.get("sstv_mode")), False
    candidates = ([preferred_mode] if preferred_mode else []) + [
        m for m in available_modes() if m != preferred_mode
    ]
    for name in candidates:
        try:
            images = decode_audio(samples, sample_rate, name)
        except Exception:
            continue
        if images:
            log.info("VIS auto-detect failed; decoded with forced mode %s", name)
            return images, mode_display_name(images[0].info.get("sstv_mode")), True
    return [], None, False


def spectral_peaks(
    samples: np.ndarray,
    sample_rate: int,
    lo: float = 500.0,
    hi: float = 3000.0,
    count: int = 5,
    min_separation_hz: float = 60.0,
) -> list[tuple[float, float]]:
    """Strongest spectral peaks as (Hz, magnitude) within [lo, hi]."""
    a = np.asarray(samples, dtype=np.float32)
    if a.size < 1024:
        return []
    seg = a[: min(a.size, sample_rate * 10)]
    spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    freqs = np.fft.rfftfreq(len(seg), 1.0 / sample_rate)
    mask = (freqs >= lo) & (freqs <= hi)
    masked_freqs = freqs[mask]
    masked_spec = spec[mask]
    peaks: list[tuple[float, float]] = []
    for i in np.argsort(masked_spec)[::-1]:
        f = float(masked_freqs[i])
        if any(abs(f - p[0]) < min_separation_hz for p in peaks):
            continue
        peaks.append((round(f, 1), round(float(masked_spec[i]), 1)))
        if len(peaks) >= count:
            break
    return peaks


def to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    """Render audio as a mono 16-bit WAV (for capture archiving/diagnostics)."""
    a = prepare_audio(samples)
    pcm = (np.clip(a, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
