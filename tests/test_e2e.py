"""End-to-end loopback tests: image -> SSTV encode -> modulate -> int8 IQ ->
RxChain demod -> SSTV decode -> image, for every modulation."""

import numpy as np
import pytest

from sstv_bridge.codec import decode_audio, encode_image, fit_image, get_mode
from sstv_bridge.dsp import RxChain, modulate_baseband, tx_int8_chunks
from sstv_bridge.selftest import make_test_image, run_loopback


@pytest.fixture(scope="module")
def scottie2_audio():
    mode = get_mode("SCOTTIE_2")
    img = make_test_image(mode)
    return img, encode_image(img, "SCOTTIE_2", 44100)


@pytest.mark.parametrize("modulation", ["nfm", "usb", "lsb"])
def test_full_loopback_decodes_image(make_cfg, scottie2_audio, modulation):
    img, _ = scottie2_audio
    cfg = make_cfg(modulation=modulation)
    res = run_loopback(cfg, img, modulation)
    assert res["decoded"] == 1
    assert res["mode"] == "Scottie 2"
    assert res["complete"] is True
    assert res["mean_err"] < 20.0


def test_default_rate_path_preserves_audio(make_cfg, scottie2_audio):
    """At the real default HackRF rate (decimation 64), the demodulated audio
    must match the original SSTV audio (best-lag correlation)."""
    img, audio = scottie2_audio
    cfg = make_cfg(hackrf_rate=2_822_400, audio_rate=44_100)
    assert cfg.decim == 64
    short = audio[: 44100 * 3].astype(np.float32) / 32768.0
    bb = modulate_baseband(short, "nfm", cfg.fm_deviation_hz, cfg.audio_rate)
    chain = RxChain(cfg)
    out = []
    for chunk in tx_int8_chunks(bb, cfg.decim):
        a, _ = chain.process(chunk)
        out.append(a)
    demod = np.concatenate(out)
    ref = short
    best = 0.0
    for lag in range(-500, 501, 1):
        if lag >= 0:
            a, b = demod[lag:], ref[: len(ref) - lag]
        else:
            a, b = demod[: lag], ref[-lag:]
        n = min(len(a), len(b))
        if n < 1000:
            continue
        a, b = a[:n], b[:n]
        denom = np.std(a) * np.std(b)
        if denom > 0:
            best = max(best, float(np.mean((a - a.mean()) * (b - b.mean())) / denom))
    assert best > 0.8


def test_loopback_with_noise_still_decodes(make_cfg, scottie2_audio):
    img, audio = scottie2_audio
    cfg = make_cfg(modulation="nfm")
    rng = np.random.default_rng(7)
    bb = modulate_baseband(audio.astype(np.float32) / 32768.0, "nfm", cfg.fm_deviation_hz, cfg.audio_rate)
    noise = (rng.standard_normal(bb.size) + 1j * rng.standard_normal(bb.size)) * 0.02
    bb_noisy = (bb + noise).astype(np.complex64)
    chain = RxChain(cfg)
    out = []
    for chunk in tx_int8_chunks(bb_noisy, cfg.decim):
        a, _ = chain.process(chunk)
        out.append(a)
    images = decode_audio(np.clip(np.concatenate(out), -1, 1), cfg.audio_rate)
    assert len(images) == 1
    mode = get_mode("SCOTTIE_2")
    a = np.asarray(fit_image(img, mode.image_width, mode.image_height), dtype=np.int16)
    b = np.asarray(images[0].convert("RGB"), dtype=np.int16)
    assert np.abs(a - b).mean() < 30.0
