import numpy as np
import pytest
from PIL import Image

from sstv_bridge.codec import (
    available_modes,
    decode_audio,
    encode_image,
    fit_image,
    get_mode,
    mode_display_name,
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
