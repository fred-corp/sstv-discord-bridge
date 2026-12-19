"""Hardware-free loopback self-test: image -> SSTV -> modulate -> int8 IQ ->
demodulate -> decode -> image, for each modulation. Used by `main.py --self-test`
and by the test suite."""

from __future__ import annotations

import dataclasses
import logging
import time

import numpy as np
from PIL import Image, ImageDraw

from .codec import (
    decode_audio,
    encode_image,
    fit_image,
    get_mode,
    mode_display_name,
    prepare_audio,
)
from .dsp import RxChain, modulate_baseband, tx_int8_chunks

log = logging.getLogger(__name__)


def make_test_image(mode) -> Image.Image:
    """Deterministic test pattern at the mode's native resolution."""
    w, h = mode.image_width, mode.image_height
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):
        for x in range(w):
            px[x, y] = (
                x * 255 // max(w - 1, 1),
                y * 255 // max(h - 1, 1),
                (x + y) * 255 // max(w + h - 2, 1),
            )
    draw = ImageDraw.Draw(img)
    draw.rectangle([w // 8, h // 8, w // 2, h // 2], outline=(255, 255, 255), width=3)
    draw.ellipse([w // 2, h // 2, w - w // 8, h - h // 8], outline=(255, 255, 0), width=3)
    return img


def run_loopback(cfg, image: Image.Image, modulation: str, pad_s: float = 1.0) -> dict:
    """Run one full simulated over-the-air chain and return statistics."""
    cfg_mod = dataclasses.replace(cfg, modulation=modulation)
    mode = get_mode(cfg.sstv_mode)
    t0 = time.monotonic()
    audio = encode_image(image, cfg.sstv_mode, cfg.audio_rate)
    pad = np.zeros(int(pad_s * cfg.audio_rate), dtype=np.int16)
    audio = np.concatenate([pad, audio, pad])
    bb = modulate_baseband(
        audio.astype(np.float32) / 32768.0,
        modulation,
        cfg.fm_deviation_hz,
        cfg.audio_rate,
    )
    chain = RxChain(cfg_mod)
    out_audio = []
    rms_values = []
    for chunk in tx_int8_chunks(bb, max(cfg.decim, 1)):
        a, rms = chain.process(chunk)
        out_audio.append(a)
        rms_values.append(rms)
    full = np.concatenate(out_audio) if out_audio else np.zeros(0, dtype=np.float32)
    images = decode_audio(prepare_audio(full), cfg.audio_rate)
    elapsed = time.monotonic() - t0

    fitted = fit_image(image, mode.image_width, mode.image_height)
    result = {
        "modulation": modulation,
        "audio_s": len(audio) / cfg.audio_rate,
        "elapsed_s": elapsed,
        "decoded": len(images),
        "rms_min": float(min(rms_values)) if rms_values else 0.0,
        "rms_max": float(max(rms_values)) if rms_values else 0.0,
        "mean_err": None,
        "mode": None,
        "complete": None,
    }
    if images:
        best = None
        for img in images:
            arr = np.asarray(
                img.convert("RGB").resize((mode.image_width, mode.image_height)),
                dtype=np.int16,
            )
            err = float(np.abs(arr - np.asarray(fitted, dtype=np.int16)).mean())
            if best is None or err < best[0]:
                best = (err, img)
        err, img = best
        result["mean_err"] = err
        result["mode"] = mode_display_name(img.info.get("sstv_mode"))
        result["complete"] = bool(img.info.get("sstv_complete", True))
    return result


def run_self_test(cfg) -> int:
    mode = get_mode(cfg.sstv_mode)
    print(f"SSTV bridge self-test (no radio, no Discord)")
    print(f"  mode:        {cfg.sstv_mode} ({mode.image_width}x{mode.image_height})")
    print(f"  audio rate:  {cfg.audio_rate} Hz")
    print(f"  hackrf rate: {cfg.hackrf_rate} Hz (decimation {cfg.decim})")
    print(f"  deviation:   {cfg.fm_deviation_hz} Hz (NFM)")
    print()
    image = make_test_image(mode)
    all_ok = True
    for modulation in ("nfm", "usb", "lsb"):
        res = run_loopback(cfg, image, modulation)
        ok = (
            res["decoded"] >= 1
            and res["mean_err"] is not None
            and res["mean_err"] < 20.0
            and res["complete"]
        )
        all_ok = all_ok and ok
        print(f"[{modulation}] {'PASS' if ok else 'FAIL'}")
        print(f"  transmission : {res['audio_s']:.1f} s of audio, processed in {res['elapsed_s']:.1f} s")
        print(f"  decoded      : {res['decoded']} image(s), mode={res['mode']}, complete={res['complete']}")
        if res["mean_err"] is not None:
            print(f"  mean pixel error vs original: {res['mean_err']:.2f} / 255")
        print(f"  squelch RMS  : min={res['rms_min']:.4f} max={res['rms_max']:.4f} "
              f"(tune SQUELCH_THRESHOLD between these)")
        print()
    print("OVERALL:", "PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1
