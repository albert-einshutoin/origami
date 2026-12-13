"""Same-tick peak RSS for the R08 extra-RAM passes (Q8 pre-registration, "Extra RAM").

One thread reads, on the same 10 ms tick, the client's own RSS and the ``llama-server`` RSS (psutil), adds
them and keeps the largest sum. A psutil error, a sampled process that has exited, an exception in the
thread or zero samples stops the run.
"""

from __future__ import annotations

import threading
import time

import psutil

from origami.q8 import Q8Stop

INTERVAL_S = 0.010


class SameTickSampler:
    """Use as a context manager around one pass; ``peak_sum`` is the pass's peak RSS."""

    def __init__(self, client: psutil.Process, server: psutil.Process, interval_s: float = INTERVAL_S):
        self.client, self.server, self.interval_s = client, server, interval_s
        self.peak_sum = self.peak_client = self.peak_server = 0
        self.samples = 0
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @classmethod
    def for_server(cls, server_pid: int) -> SameTickSampler:
        return cls(psutil.Process(), psutil.Process(server_pid))

    def _rss(self, proc: psutil.Process) -> int:
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            raise Q8Stop(f"memory sampling: process {proc.pid} has exited")
        return proc.memory_info().rss

    def tick(self) -> None:
        c, s = self._rss(self.client), self._rss(self.server)
        self.peak_sum = max(self.peak_sum, c + s)
        self.peak_client = max(self.peak_client, c)
        self.peak_server = max(self.peak_server, s)
        self.samples += 1

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                self.tick()
                time.sleep(self.interval_s)
        except Exception as e:  # psutil errors, exited processes, anything else: recorded, then stops the run
            self.error = f"{type(e).__name__}: {e}"

    def __enter__(self) -> SameTickSampler:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.check()

    def raise_if_failed(self) -> None:
        """Called between requests, so a sampler failure stops the run before the next request."""
        if self.error is not None:
            raise Q8Stop(f"memory sampling: {self.error}")

    def check(self) -> None:
        self.raise_if_failed()
        if self.samples == 0:
            raise Q8Stop("memory sampling: zero samples in a pass")

    def result(self) -> dict:
        return {"peak_rss_sum": self.peak_sum, "peak_rss_client": self.peak_client,
                "peak_rss_server": self.peak_server, "samples": self.samples}
