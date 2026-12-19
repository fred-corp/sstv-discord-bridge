#!/usr/bin/env python3
"""Entry point for the Discord <-> HackRF SSTV bridge."""

from __future__ import annotations

import argparse
import logging
import shutil
import sys

from dotenv import load_dotenv

from sstv_bridge.bot import BridgeBot
from sstv_bridge.config import Config
from sstv_bridge.radio import HackRF
from sstv_bridge.worker import RadioWorker

log = logging.getLogger("main")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Discord <-> HackRF SSTV bridge")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the hardware-free DSP/SSTV loopback self-test and exit",
    )
    parser.add_argument("--log-level", default=None, help="override LOG_LEVEL")
    args = parser.parse_args(argv)

    load_dotenv()
    cfg = Config.from_env()
    if args.log_level:
        cfg.log_level = args.log_level.upper()
    logging.basicConfig(
        level=getattr(logging, cfg.log_level, logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        cfg.validate()
    except ValueError as exc:
        log.error("%s", exc)
        return 2

    if args.self_test:
        from sstv_bridge.selftest import run_self_test

        return run_self_test(cfg)

    if not cfg.discord_token:
        log.error("DISCORD_TOKEN is not set (see .env.example)")
        return 2
    if shutil.which("hackrf_transfer") is None:
        log.error(
            "hackrf_transfer not found on PATH - install the HackRF tools "
            "(e.g. 'sudo apt install hackrf') or run --self-test without hardware"
        )
        return 2

    radio = HackRF(cfg)
    worker = RadioWorker(cfg, radio)
    bot = BridgeBot(cfg, worker)
    worker.start()
    try:
        bot.run(cfg.discord_token, log_handler=None)
    finally:
        worker.stop()
        worker.join(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
