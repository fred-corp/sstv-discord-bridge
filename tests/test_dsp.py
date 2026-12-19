import numpy as np
import pytest
from scipy import signal

from sstv_bridge.dsp import (
    BasebandDemod,
    RxChain,
    StreamingResampler,
    int8_to_iq,
    iq_to_int8,
    modulate_baseband,
    tx_int8_chunks,
)


def test_int8_iq_roundtrip():
    rng = np.random.default_rng(0)
    iq = ((rng.standard_normal(10000) + 1j * rng.standard_normal(10000)) * 0.3).astype(
        np.complex64
    )
    iq = np.clip(iq.real, -0.95, 0.95) + 1j * np.clip(iq.imag, -0.95, 0.95)
    raw = iq_to_int8(iq)
    assert len(raw) == 2 * len(iq)
    back = int8_to_iq(raw)
    assert back.dtype == np.complex64
    assert np.max(np.abs(back - iq)) < 0.02


def test_iq_to_int8_clips():
    iq = np.array([2.0 + 0j, -2.0 + 0j, 0.5 + 0.5j], dtype=np.complex64)
    back = int8_to_iq(iq_to_int8(iq))
    assert back[0].real <= 1.0
    assert back[1].real >= -1.0


@pytest.mark.parametrize("decim", [4, 8, 64])
def test_streaming_resampler_down_matches_oneshot(decim):
    rng = np.random.default_rng(1)
    n = (100000 // decim) * decim
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    full = signal.resample_poly(x, 1, decim)
    res = StreamingResampler(1, decim)
    chunk = max((9973 // decim) * decim, 7 * decim)
    parts = [res.process(x[i : i + chunk]) for i in range(0, n, chunk)]
    streamed = np.concatenate(parts)
    start = 10  # first reliable output index for down-sampling
    assert len(streamed) > len(full) - 200
    assert np.allclose(streamed, full[start : start + len(streamed)], atol=1e-4)


@pytest.mark.parametrize("up", [4, 8, 64])
def test_streaming_resampler_up_matches_oneshot(up):
    rng = np.random.default_rng(2)
    n = 5000
    x = (rng.standard_normal(n) + 1j * rng.standard_normal(n)).astype(np.complex64)
    full = signal.resample_poly(x, up, 1)
    res = StreamingResampler(up, 1)
    parts = [res.process(x[i : i + 777]) for i in range(0, n, 777)]
    parts.append(res.process(np.zeros(res.carry_n, dtype=np.complex64)))
    streamed = np.concatenate(parts)
    total_out = n * up
    start = 10 * up  # first reliable output index for up-sampling
    streamed = streamed[: total_out - start]
    assert len(streamed) == total_out - start
    assert np.allclose(streamed, full[start:total_out], atol=1e-4)


def test_streaming_resampler_rejects_unaligned_chunk():
    res = StreamingResampler(1, 64)
    with pytest.raises(ValueError):
        res.process(np.zeros(100, dtype=np.complex64))


def test_tx_int8_chunks_exact_length_and_alignment(make_cfg):
    cfg = make_cfg()
    rng = np.random.default_rng(3)
    bb = ((rng.standard_normal(44100) + 1j * rng.standard_normal(44100)) * 0.4).astype(
        np.complex64
    )
    bb *= 0.85 / np.max(np.abs(bb))  # keep clear of int8 clipping like production does
    up = cfg.decim
    data = b"".join(tx_int8_chunks(bb, up, chunk_inputs=1000))
    assert len(data) == 2 * len(bb) * up
    iq = int8_to_iq(data)
    full = signal.resample_poly(bb, up, 1)
    assert len(iq) == len(full)
    lead = 10 * up
    assert np.max(np.abs(iq[:lead])) == 0.0
    assert np.allclose(iq[lead:], full[lead:], atol=0.02)


def test_nfm_tone_roundtrip(make_cfg):
    cfg = make_cfg(modulation="nfm")
    rate = cfg.audio_rate
    t = np.arange(rate) / rate
    tone = (0.5 * np.sin(2 * np.pi * 1900 * t)).astype(np.float32)
    bb = modulate_baseband(tone, "nfm", cfg.fm_deviation_hz, rate)
    demod = BasebandDemod(cfg)
    audio, rms = demod.process(bb)
    seg = audio[2000:]
    spec = np.abs(np.fft.rfft(seg))
    freqs = np.fft.rfftfreq(len(seg), 1 / rate)
    peak = freqs[int(np.argmax(spec))]
    assert abs(peak - 1900) < 30
    assert abs(float(np.std(seg)) - 0.5 / np.sqrt(2)) < 0.15
    assert rms > 0.1


@pytest.mark.parametrize(
    "tx_mod,rx_mod,expect_pass",
    [("usb", "usb", True), ("usb", "lsb", False), ("lsb", "lsb", True), ("lsb", "usb", False)],
)
def test_ssb_sideband_selectivity(make_cfg, tx_mod, rx_mod, expect_pass):
    cfg_tx = make_cfg(modulation=tx_mod)
    cfg_rx = make_cfg(modulation=rx_mod)
    rate = cfg_tx.audio_rate
    t = np.arange(2 * rate) / rate
    tone = (0.5 * np.sin(2 * np.pi * 1500 * t)).astype(np.float32)
    bb = modulate_baseband(tone, tx_mod, cfg_tx.fm_deviation_hz, rate)
    demod = BasebandDemod(cfg_rx)
    audio, rms = demod.process(bb)
    seg = audio[rate // 2 :]
    spec = np.abs(np.fft.rfft(seg)) ** 2
    freqs = np.fft.rfftfreq(len(seg), 1 / rate)
    idx = int(np.argmin(np.abs(freqs - 1500)))
    ratio = spec[idx] / max(spec.sum(), 1e-12)
    if expect_pass:
        assert ratio > 0.5
        assert rms > 0.05
    else:
        assert float(np.std(seg)) < 0.02  # >30 dB below the pass case (~0.6 RMS)


def test_rx_chain_silence_gives_zero_rms(make_cfg):
    cfg = make_cfg()
    chain = RxChain(cfg)
    audio, rms = chain.process(bytes(2 * cfg.chunk_iq))
    assert rms == 0.0
    assert np.all(audio == 0.0)


def test_rx_chain_tone_detected(make_cfg):
    cfg = make_cfg()
    rate = cfg.audio_rate
    t = np.arange(rate) / rate
    tone = (0.5 * np.sin(2 * np.pi * 1900 * t)).astype(np.float32)
    bb = modulate_baseband(tone, "nfm", cfg.fm_deviation_hz, rate)
    chunks = tx_int8_chunks(bb, cfg.decim)
    chain = RxChain(cfg)
    rms_values = []
    for chunk in chunks:
        _, rms = chain.process(chunk)
        rms_values.append(rms)
    assert max(rms_values) > cfg.squelch_threshold
