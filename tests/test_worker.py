"""Worker state-machine tests against a FakeRadio byte stream."""

import io
import threading
import time

import numpy as np
import pytest
from PIL import Image

from sstv_bridge.codec import decode_audio, encode_image, fit_image, get_mode
from sstv_bridge.dsp import RxChain
from sstv_bridge.selftest import make_test_image
from sstv_bridge.worker import RadioState, RadioWorker
from tests.fakes import FakeRadio, modulated_chunks, tone_audio


def wait_for(predicate, timeout=30.0, interval=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


@pytest.fixture
def rig(make_cfg):
    cfg = make_cfg()
    radio = FakeRadio(chunk_bytes=2 * cfg.chunk_iq)
    events = []
    lock = threading.Lock()

    def on_event(event):
        with lock:
            events.append(event)

    worker = RadioWorker(cfg, radio, on_event=on_event)
    worker.start()
    yield cfg, radio, worker, events, lock
    worker.stop()
    radio.stop()
    worker.join(timeout=10)


def events_of_type(events, lock, etype):
    with lock:
        return [e for e in events if e.get("type") == etype]


def test_tx_queued_while_receiving_and_sent_when_free(rig):
    cfg, radio, worker, events, lock = rig
    radio.feed_silence(2)
    for chunk in modulated_chunks(cfg, tone_audio(cfg, seconds=30)):
        radio.feed(chunk)
    assert wait_for(lambda: worker.state == RadioState.RECEIVING, timeout=20)
    img = Image.new("RGB", (320, 256), (10, 20, 30))
    assert worker.request_tx(img, label="test") is True  # queued, not rejected
    time.sleep(1.0)
    assert radio.tx_log == []  # waits while the receiver is busy
    radio.feed_silence(8)  # signal ends -> squelch closes -> queued image transmits
    ok = wait_for(
        lambda: any(
            e.get("status") == "ok" for e in events_of_type(events, lock, "tx_result")
        ),
        timeout=180,
    )
    assert ok, "queued image was not transmitted after the receiver became free"
    assert len(radio.tx_log) == 1


def test_tx_when_listening_transmits_and_returns(make_cfg):
    cfg = make_cfg(sstv_mode="ROBOT_36")
    radio = FakeRadio(chunk_bytes=2 * cfg.chunk_iq)
    events = []
    lock = threading.Lock()

    def on_event(event):
        with lock:
            events.append(event)

    worker = RadioWorker(cfg, radio, on_event=on_event)
    worker.start()
    try:
        radio.feed_silence(2)
        assert wait_for(lambda: worker.state == RadioState.LISTENING, timeout=10)
        mode = get_mode("ROBOT_36")
        img = make_test_image(mode)
        assert worker.request_tx(img, label="tx-test", meta={"k": 1}) is True
        radio.feed_silence(1)  # wake the worker so it polls the TX queue
        ok = wait_for(
            lambda: any(
                e.get("status") == "ok" for e in events_of_type(events, lock, "tx_result")
            ),
            timeout=120,
        )
        assert ok, "no successful tx_result event"
        assert wait_for(lambda: worker.state == RadioState.LISTENING, timeout=10)
        assert len(radio.tx_log) == 1
        data = radio.tx_log[0]
        expected = 2 * len(encode_image(img, "ROBOT_36", cfg.audio_rate)) * cfg.decim
        assert len(data) == expected
        chain = RxChain(cfg)
        out = []
        for i in range(0, len(data), 2 * cfg.chunk_iq):
            chunk = data[i : i + 2 * cfg.chunk_iq]
            if len(chunk) < 2 * cfg.chunk_iq:
                break
            a, _ = chain.process(chunk)
            out.append(a)
        images = decode_audio(np.clip(np.concatenate(out), -1, 1), cfg.audio_rate)
        assert len(images) == 1
        a = np.asarray(fit_image(img, mode.image_width, mode.image_height), dtype=np.int16)
        b = np.asarray(images[0].convert("RGB"), dtype=np.int16)
        assert np.abs(a - b).mean() < 20.0
    finally:
        worker.stop()
        radio.stop()
        worker.join(timeout=10)


def test_rx_image_event_after_transmission(rig):
    cfg, radio, worker, events, lock = rig
    mode = get_mode("SCOTTIE_2")
    img = make_test_image(mode)
    audio = encode_image(img, "SCOTTIE_2", cfg.audio_rate)
    radio.feed_silence(4)
    for chunk in modulated_chunks(cfg, audio.astype(np.float32) / 32768.0):
        radio.feed(chunk)
    radio.feed_silence(6)
    ok = wait_for(lambda: len(events_of_type(events, lock, "rx_image")) >= 1, timeout=180)
    assert ok, "no rx_image event"
    event = events_of_type(events, lock, "rx_image")[0]
    assert event["mode"] == "Scottie 2"
    assert event["complete"] is True
    received = Image.open(io.BytesIO(event["png"]))
    a = np.asarray(fit_image(img, mode.image_width, mode.image_height), dtype=np.int16)
    b = np.asarray(received.convert("RGB"), dtype=np.int16)
    assert np.abs(a - b).mean() < 20.0
    assert wait_for(lambda: worker.state == RadioState.LISTENING, timeout=10)


def test_tx_queued_while_transmitting(rig):
    cfg, radio, worker, events, lock = rig
    radio.feed_silence(2)
    radio.tx_gate.clear()
    img = Image.new("RGB", (320, 256), (80, 80, 80))
    assert worker.request_tx(img, label="first") is True
    radio.feed_silence(1)
    assert wait_for(lambda: radio.tx_started.is_set(), timeout=60)
    assert worker.state == RadioState.TRANSMITTING
    assert worker.request_tx(img, label="second") is True  # queued, not rejected
    radio.tx_gate.set()
    ok = wait_for(
        lambda: len(
            [e for e in events_of_type(events, lock, "tx_result") if e.get("status") == "ok"]
        )
        >= 2,
        timeout=180,
    )
    assert ok
    assert len(radio.tx_log) == 2


def test_tx_queue_full_rejected(make_cfg):
    cfg = make_cfg(tx_queue_max=1)
    radio = FakeRadio(chunk_bytes=2 * cfg.chunk_iq)
    events = []
    lock = threading.Lock()

    def on_event(event):
        with lock:
            events.append(event)

    worker = RadioWorker(cfg, radio, on_event=on_event)
    worker.start()
    try:
        assert wait_for(lambda: radio.blocking.is_set(), timeout=10)
        img = Image.new("RGB", (320, 256), (1, 1, 1))
        assert worker.request_tx(img, label="first") is True
        assert worker.request_tx(img, label="second") is False  # queue full (max 1)
    finally:
        worker.stop()
        radio.stop()
        worker.join(timeout=10)


def test_undecodable_signal_capped_and_ignored(make_cfg):
    cfg = make_cfg(max_capture_s=3.0, min_capture_s=1.0, squelch_attack_chunks=1)
    radio = FakeRadio(chunk_bytes=2 * cfg.chunk_iq)
    events = []
    lock = threading.Lock()

    def on_event(event):
        with lock:
            events.append(event)

    worker = RadioWorker(cfg, radio, on_event=on_event)
    worker.start()
    try:
        for chunk in modulated_chunks(cfg, tone_audio(cfg, seconds=20)):
            radio.feed(chunk)
        radio.feed_silence(6)
        assert wait_for(lambda: worker.state == RadioState.RECEIVING, timeout=20)
        assert wait_for(lambda: worker.state == RadioState.LISTENING, timeout=60)
        assert events_of_type(events, lock, "rx_image") == []
        assert worker.is_alive()
    finally:
        worker.stop()
        radio.stop()
        worker.join(timeout=10)
