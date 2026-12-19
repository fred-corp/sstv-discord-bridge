"""HackRF radio driver built on the hackrf_transfer command line tool.

RX: `hackrf_transfer -r -` streams raw interleaved int8 IQ to stdout.
TX: `hackrf_transfer -t -` reads raw interleaved int8 IQ from stdin and
stops cleanly when stdin reaches EOF.
"""

from __future__ import annotations

import collections
import logging
import os
import select
import subprocess
import threading
import time

log = logging.getLogger(__name__)


class RadioError(Exception):
    pass


class HackRF:
    def __init__(self, cfg):
        self.cfg = cfg
        self.chunk_bytes = 2 * cfg.chunk_iq
        self._proc: subprocess.Popen | None = None
        self._pending = bytearray()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._stderr_thread: threading.Thread | None = None

    def _base_cmd(self) -> list[str]:
        return [
            "hackrf_transfer",
            "-f",
            str(self.cfg.frequency_hz),
            "-s",
            str(self.cfg.hackrf_rate),
        ]

    def _start_stderr_drain(self, proc: subprocess.Popen):
        def drain():
            try:
                for line in iter(proc.stderr.readline, b""):
                    self._stderr_tail.append(line.decode(errors="replace").rstrip())
            except Exception:
                pass

        self._stderr_thread = threading.Thread(target=drain, daemon=True)
        self._stderr_thread.start()

    def _stderr_text(self) -> str:
        return " | ".join(self._stderr_tail)[-800:]

    def start_rx(self):
        self.stop_rx()
        cmd = self._base_cmd() + [
            "-r",
            "-",
            "-l",
            str(self.cfg.rx_lna_db),
            "-g",
            str(self.cfg.rx_vga_db),
        ]
        if self.cfg.rx_amp:
            cmd += ["-a", "1"]
        log.info("starting RX: %s", " ".join(cmd))
        try:
            self._proc = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
            )
        except FileNotFoundError as exc:
            raise RadioError(f"hackrf_transfer not found: {exc}") from exc
        self._pending.clear()
        self._start_stderr_drain(self._proc)

    def read_chunk(self, timeout: float = 1.0) -> bytes | None:
        """Return exactly chunk_bytes of IQ, or None on timeout (keeps partial data)."""
        proc = self._proc
        if proc is None or proc.stdout is None:
            raise RadioError("RX not started")
        deadline = time.monotonic() + timeout
        while len(self._pending) < self.chunk_bytes:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            ready, _, _ = select.select([proc.stdout], [], [], remaining)
            if not ready:
                return None
            data = os.read(proc.stdout.fileno(), self.chunk_bytes - len(self._pending))
            if not data:
                rc = proc.poll()
                raise RadioError(
                    f"hackrf_transfer RX stopped (rc={rc}): {self._stderr_text()}"
                )
            self._pending += data
        out = bytes(self._pending[: self.chunk_bytes])
        del self._pending[: self.chunk_bytes]
        return out

    def stop_rx(self):
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def transmit(self, chunks, duration_s: float):
        """Transmit all IQ chunks, then close stdin so hackrf_transfer exits."""
        self.stop_rx()
        cmd = self._base_cmd() + ["-t", "-", "-x", str(self.cfg.tx_gain_db)]
        log.info("starting TX: %s", " ".join(cmd))
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
            )
        except FileNotFoundError as exc:
            raise RadioError(f"hackrf_transfer not found: {exc}") from exc
        self._start_stderr_drain(proc)
        try:
            for chunk in chunks:
                view = memoryview(chunk)
                while view:
                    n = proc.stdin.write(view)
                    if n is None:
                        break
                    view = view[n:]
            try:
                proc.stdin.close()
            except BrokenPipeError:
                pass
        except BrokenPipeError:
            log.warning("hackrf_transfer closed its stdin early: %s", self._stderr_text())
        try:
            rc = proc.wait(timeout=max(30.0, duration_s + 60.0))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise RadioError("hackrf_transfer TX timed out")
        if rc != 0:
            raise RadioError(f"hackrf_transfer TX failed (rc={rc}): {self._stderr_text()}")

    def drain(self):
        """Discard buffered RX bytes so stale samples are not processed after a pause."""
        self._pending.clear()
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while True:
                ready, _, _ = select.select([proc.stdout], [], [], 0)
                if not ready:
                    break
                data = os.read(proc.stdout.fileno(), 65536)
                if not data:
                    break
        except OSError:
            pass

    def stop(self):
        self.stop_rx()
