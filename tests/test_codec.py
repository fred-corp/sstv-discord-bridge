import io
import wave

import numpy as np
import pytest
from PIL import Image

from sstv_bridge.codec import (
    available_modes,
    decode_audio,
    decode_with_fallback,
    encode_image,
    fit_image,
    get_mode,
    mode_display_name,
    prepare_audio,
    spectral_peaks,
    to_wav_bytes,
)
from sstv_bridge.selftest import make_test_image


def test_available_modes_include_scottie2():
    assert "SCOTTIE_2" in available_modes()


def test_get_mode_rejects_unknown():
    with pytest.raises(ValueError):
        get_mode("BOGUS_MODE")


def test_mode_display_name():
    assert mode_display_name(get_mode("SCOTTIE_2")) == "Scottie 2"
    assert mode_display_name(None) == "unknown"


def test_fit_image_preserves_aspect_and_pads():
    img = Image.new("RGB", (640, 480), (200, 100, 50))
    fitted = fit_image(img, 320, 256)
    assert fitted.size == (320, 256)
    arr = np.asarray(fitted)
    assert (arr[0, 0] == [0, 0, 0]).all()  # top padding
    assert (arr[-1, -1] == [0, 0, 0]).all()  # bottom padding
    center = arr[128, 160]
    assert (center == [200, 100, 50]).all()


def test_fit_image_exact_size_passthrough():
    img = Image.new("RGB", (320, 256), (1, 2, 3))
    fitted = fit_image(img, 320, 256)
    assert np.asarray(fitted).shape == (256, 320, 3)


def test_scottie2_encode_decode_roundtrip():
    mode = get_mode("SCOTTIE_2")
    img = make_test_image(mode)
    audio = encode_image(img, "SCOTTIE_2", 44100)
    assert audio.dtype == np.int16
    assert len(audio) / 44100 > 60  # Scottie 2 is a ~73 s mode
    images = decode_audio(audio, 44100)
    assert len(images) == 1
    out = images[0]
    assert out.size == (mode.image_width, mode.image_height)
    assert out.info.get("sstv_mode") == mode
    assert out.info.get("sstv_complete") is True
    a = np.asarray(fit_image(img, *out.size), dtype=np.int16)
    b = np.asarray(out.convert("RGB"), dtype=np.int16)
    assert np.abs(a - b).mean() < 5.0


def test_decode_silence_returns_no_images():
    silence = np.zeros(44100 * 5, dtype=np.float32)
    assert decode_audio(silence, 44100) == []


def test_decode_float_input_clipped():
    mode = get_mode("SCOTTIE_2")
    img = make_test_image(mode)
    audio = encode_image(img, "SCOTTIE_2", 44100).astype(np.float32) / 32768.0
    loud = np.clip(audio * 4.0, -5.0, 5.0)  # beyond [-1, 1]; decode_audio must clip
    images = decode_audio(loud, 44100)
    assert len(images) == 1


def test_prepare_audio_scales_hot_signal_without_clipping():
    hot = np.linspace(-5.0, 5.0, 1000, dtype=np.float32)
    out = prepare_audio(hot)
    assert float(np.max(np.abs(out))) == pytest.approx(0.95)
    assert out[0] == pytest.approx(-0.95)  # shape preserved, not clipped flat
    quiet = np.linspace(-0.1, 0.1, 1000, dtype=np.float32)
    assert np.array_equal(prepare_audio(quiet), quiet)


def test_decode_with_fallback_auto_detects_valid_recording():
    mode = get_mode("SCOTTIE_2")
    img = make_test_image(mode)
    audio = encode_image(img, "SCOTTIE_2", 44100).astype(np.float32) / 32768.0
    images, used_mode, guessed = decode_with_fallback(audio, 44100, preferred_mode="SCOTTIE_2")
    assert len(images) == 1
    assert used_mode == "Scottie 2"
    assert guessed is False


def test_decode_with_fallback_recovers_missing_header():
    mode = get_mode("SCOTTIE_2")
    img = make_test_image(mode)
    audio = encode_image(img, "SCOTTIE_2", 44100).astype(np.float32) / 32768.0
    cut = audio[int(1.5 * 44100) :]  # VIS header gone
    assert decode_audio(cut, 44100) == []  # auto-detect alone fails
    images, used_mode, guessed = decode_with_fallback(cut, 44100, preferred_mode="SCOTTIE_2")
    assert len(images) == 1
    assert guessed is True
    arr = np.asarray(images[0].convert("RGB"), dtype=np.int16)
    ref = np.asarray(fit_image(img, mode.image_width, mode.image_height), dtype=np.int16)
    assert np.abs(arr - ref).mean() < 20.0


def test_decode_with_fallback_force_mode():
    mode = get_mode("SCOTTIE_2")
    img = make_test_image(mode)
    audio = encode_image(img, "SCOTTIE_2", 44100).astype(np.float32) / 32768.0
    images, used_mode, guessed = decode_with_fallback(audio, 44100, force_mode="SCOTTIE_2")
    assert len(images) == 1
    assert guessed is False
    images, _, _ = decode_with_fallback(audio, 44100, force_mode="MARTIN_1")
    assert images == []  # wrong forced mode finds nothing on a valid recording


def test_spectral_peaks_finds_tone():
    rate = 44100
    t = np.arange(rate) / rate
    tone = (0.5 * np.sin(2 * np.pi * 1900 * t)).astype(np.float32)
    peaks = spectral_peaks(tone, rate)
    assert peaks
    assert any(abs(f - 1900) < 20 for f, _ in peaks)


def test_to_wav_bytes_roundtrip():
    rate = 44100
    t = np.arange(rate) / rate
    tone = (0.5 * np.sin(2 * np.pi * 1900 * t)).astype(np.float32)
    data = to_wav_bytes(tone, rate)
    with wave.open(io.BytesIO(data)) as w:
        assert w.getnchannels() == 1
        assert w.getframerate() == rate
        assert w.getnframes() == len(tone)
