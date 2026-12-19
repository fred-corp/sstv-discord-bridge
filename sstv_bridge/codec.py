"""SSTV encode/decode helpers built on the `sstv` package (Rust-backed)."""

from __future__ import annotations

import io

import numpy as np
import sstv
from PIL import Image


def available_modes() -> list[str]:
    return sorted(name for name in dir(sstv.Mode) if name.isupper())


def get_mode(name: str):
    mode = getattr(sstv.Mode, name, None)
    if mode is None or not name.isupper():
        raise ValueError(
            f"unknown SSTV_MODE {name!r}; choose one of: {', '.join(available_modes())}"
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


def decode_audio(samples: np.ndarray, sample_rate: int) -> list[Image.Image]:
    """Decode every SSTV image found in the given audio samples."""
    samples = np.asarray(samples)
    if samples.dtype in (np.float32, np.float64):
        samples = np.clip(samples, -1.0, 1.0)
    return sstv.decode(samples, sample_rate)


def to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
