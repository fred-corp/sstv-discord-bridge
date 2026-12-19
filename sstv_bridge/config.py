"""Configuration for the SSTV Discord bridge, loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

MODULATIONS = ("nfm", "usb", "lsb")


def _opt_int(env, name):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return None
    return int(raw)


def _int(env, name, default):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _float(env, name, default):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _bool(env, name, default):
    raw = env.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class Config:
    discord_token: str = ""
    tx_channel_id: int | None = None
    rx_channel_id: int | None = None
    tx_channel_name: str = "SSTV TX"
    rx_channel_name: str = "SSTV RX"
    guild_id: int | None = None
    frequency_hz: int = 144_500_000
    modulation: str = "nfm"
    hackrf_rate: int = 2_822_400
    audio_rate: int = 44_100
    tx_gain_db: int = 20
    rx_lna_db: int = 16
    rx_vga_db: int = 20
    rx_amp: bool = False
    fm_deviation_hz: float = 5000.0
    sstv_mode: str = "SCOTTIE_2"
    rx_mode: str = "auto"
    save_captures: bool = False
    capture_dir: str = "captures"
    squelch_threshold: float = 0.05
    squelch_attack_chunks: int = 2
    squelch_hang_chunks: int = 4
    prebuffer_chunks: int = 8
    min_capture_s: float = 3.0
    max_capture_s: float = 150.0
    chunk_s: float = 0.25
    tx_queue_max: int = 10
    log_level: str = "INFO"

    decim: int = field(init=False)
    chunk_iq: int = field(init=False)
    max_capture_samples: int = field(init=False)

    def __post_init__(self):
        self.rx_mode = self.rx_mode.strip().upper()
        self.decim = self.hackrf_rate // self.audio_rate
        grid = max(self.decim, 1)
        self.chunk_iq = (int(self.hackrf_rate * self.chunk_s) // grid) * grid
        self.max_capture_samples = int(self.max_capture_s * self.audio_rate)

    @classmethod
    def from_env(cls, env=None) -> "Config":
        env = os.environ if env is None else env
        return cls(
            discord_token=env.get("DISCORD_TOKEN", ""),
            tx_channel_id=_opt_int(env, "TX_CHANNEL_ID"),
            rx_channel_id=_opt_int(env, "RX_CHANNEL_ID"),
            tx_channel_name=env.get("TX_CHANNEL_NAME", "SSTV TX"),
            rx_channel_name=env.get("RX_CHANNEL_NAME", "SSTV RX"),
            guild_id=_opt_int(env, "GUILD_ID"),
            frequency_hz=_int(env, "HACKRF_FREQUENCY_HZ", 144_500_000),
            modulation=env.get("MODULATION", "nfm").strip().lower(),
            hackrf_rate=_int(env, "HACKRF_SAMPLE_RATE", 2_822_400),
            audio_rate=_int(env, "AUDIO_SAMPLE_RATE", 44_100),
            tx_gain_db=_int(env, "HACKRF_TX_GAIN_DB", 20),
            rx_lna_db=_int(env, "HACKRF_RX_LNA_DB", 16),
            rx_vga_db=_int(env, "HACKRF_RX_VGA_DB", 20),
            rx_amp=_bool(env, "HACKRF_RX_AMP", False),
            fm_deviation_hz=_float(env, "FM_DEVIATION_HZ", 5000.0),
            sstv_mode=env.get("SSTV_MODE", "SCOTTIE_2").strip().upper(),
            rx_mode=env.get("RX_MODE", "auto"),
            save_captures=_bool(env, "SAVE_CAPTURES", False),
            capture_dir=env.get("CAPTURE_DIR", "captures"),
            squelch_threshold=_float(env, "SQUELCH_THRESHOLD", 0.05),
            squelch_attack_chunks=_int(env, "SQUELCH_ATTACK_CHUNKS", 2),
            squelch_hang_chunks=_int(env, "SQUELCH_HANG_CHUNKS", 4),
            prebuffer_chunks=_int(env, "PREBUFFER_CHUNKS", 8),
            min_capture_s=_float(env, "MIN_CAPTURE_S", 3.0),
            max_capture_s=_float(env, "MAX_CAPTURE_S", 150.0),
            chunk_s=_float(env, "CHUNK_S", 0.25),
            tx_queue_max=_int(env, "TX_QUEUE_MAX", 10),
            log_level=env.get("LOG_LEVEL", "INFO").strip().upper(),
        )

    def validate(self, check_hardware: bool = True):
        from .codec import get_mode

        errors = []
        if not 1_000_000 <= self.frequency_hz <= 6_000_000_000:
            errors.append("HACKRF_FREQUENCY_HZ must be between 1 MHz and 6 GHz")
        if self.modulation not in MODULATIONS:
            errors.append(f"MODULATION must be one of {MODULATIONS}")
        if check_hardware and not 2_000_000 <= self.hackrf_rate <= 20_000_000:
            errors.append("HACKRF_SAMPLE_RATE must be between 2000000 and 20000000 Hz")
        if not 8_000 <= self.audio_rate <= 96_000:
            errors.append("AUDIO_SAMPLE_RATE must be between 8000 and 96000 Hz")
        if self.audio_rate > 0 and self.hackrf_rate % self.audio_rate != 0:
            errors.append("HACKRF_SAMPLE_RATE must be an integer multiple of AUDIO_SAMPLE_RATE")
        if self.decim < 1:
            errors.append("HACKRF_SAMPLE_RATE must be >= AUDIO_SAMPLE_RATE")
        if self.chunk_iq < 8192:
            errors.append("CHUNK_S is too small for the configured sample rates")
        if not 0 <= self.tx_gain_db <= 47:
            errors.append("HACKRF_TX_GAIN_DB must be between 0 and 47")
        if not 0 <= self.rx_lna_db <= 40:
            errors.append("HACKRF_RX_LNA_DB must be between 0 and 40")
        if not 0 <= self.rx_vga_db <= 62:
            errors.append("HACKRF_RX_VGA_DB must be between 0 and 62")
        if self.fm_deviation_hz <= 0:
            errors.append("FM_DEVIATION_HZ must be positive")
        if self.squelch_threshold < 0:
            errors.append("SQUELCH_THRESHOLD must be >= 0")
        if self.squelch_attack_chunks < 1 or self.squelch_hang_chunks < 1:
            errors.append("SQUELCH_ATTACK_CHUNKS and SQUELCH_HANG_CHUNKS must be >= 1")
        if self.prebuffer_chunks < 1:
            errors.append("PREBUFFER_CHUNKS must be >= 1")
        if self.min_capture_s <= 0 or self.max_capture_s <= self.min_capture_s:
            errors.append("require 0 < MIN_CAPTURE_S < MAX_CAPTURE_S")
        if self.tx_queue_max < 1:
            errors.append("TX_QUEUE_MAX must be >= 1")
        try:
            get_mode(self.sstv_mode)
        except ValueError as exc:
            errors.append(str(exc))
        if self.rx_mode != "AUTO":
            try:
                get_mode(self.rx_mode)
            except ValueError as exc:
                errors.append(f"RX_MODE: {exc}")
        if errors:
            raise ValueError("invalid configuration:\n - " + "\n - ".join(errors))
