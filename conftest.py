import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sstv_bridge.config import Config


@pytest.fixture
def make_cfg():
    def _make(**overrides):
        base = dict(
            discord_token="test-token",
            frequency_hz=144_500_000,
            modulation="nfm",
            hackrf_rate=44_100 * 8,
            audio_rate=44_100,
            chunk_s=0.25,
            squelch_threshold=0.05,
            squelch_attack_chunks=2,
            squelch_hang_chunks=2,
            prebuffer_chunks=4,
            min_capture_s=1.0,
            max_capture_s=120.0,
            sstv_mode="SCOTTIE_2",
            fm_deviation_hz=5000.0,
        )
        base.update(overrides)
        cfg = Config(**base)
        cfg.validate(check_hardware=False)
        return cfg

    return _make
