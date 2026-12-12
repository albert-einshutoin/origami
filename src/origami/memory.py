"""Process memory measurement on macOS.

Two views are reported, both for the current process only:

* RSS (resident set size) from psutil: pages of this process currently in RAM.
  On Apple silicon, Metal (MPS) buffers are not reliably counted in RSS.
* phys_footprint from libproc ``proc_pid_rusage(RUSAGE_INFO_V4)``: the kernel's
  per-process memory accounting that Activity Monitor shows as "Memory". It
  includes compressed/anonymous memory and GPU (IOKit/Metal) allocations owned
  by the process, so it is the fairer number for MPS. The kernel also tracks
  ``lifetime_max_phys_footprint`` (true peak, no sampling gap).

A background sampler polls RSS and phys_footprint to get peaks within a window.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import resource
import threading
import time
from dataclasses import dataclass

import psutil

_RUSAGE_INFO_V4 = 4
_SAMPLE_INTERVAL_S = 0.01


class _RUsageInfoV4(ctypes.Structure):
    _fields_ = [
        ("ri_uuid", ctypes.c_uint8 * 16),
        *[
            (name, ctypes.c_uint64)
            for name in (
                "ri_user_time", "ri_system_time", "ri_pkg_idle_wkups", "ri_interrupt_wkups",
                "ri_pageins", "ri_wired_size", "ri_resident_size", "ri_phys_footprint",
                "ri_proc_start_abstime", "ri_proc_exit_abstime", "ri_child_user_time",
                "ri_child_system_time", "ri_child_pkg_idle_wkups", "ri_child_interrupt_wkups",
                "ri_child_pageins", "ri_child_elapsed_abstime", "ri_diskio_bytesread",
                "ri_diskio_byteswritten", "ri_cpu_time_qos_default", "ri_cpu_time_qos_maintenance",
                "ri_cpu_time_qos_background", "ri_cpu_time_qos_utility", "ri_cpu_time_qos_legacy",
                "ri_cpu_time_qos_user_initiated", "ri_cpu_time_qos_user_interactive",
                "ri_billed_system_time", "ri_serviced_system_time", "ri_logical_writes",
                "ri_lifetime_max_phys_footprint", "ri_instructions", "ri_cycles",
                "ri_billed_energy", "ri_serviced_energy", "ri_interval_max_phys_footprint",
                "ri_runnable_time",
            )
        ],
    ]


_libproc = ctypes.CDLL(ctypes.util.find_library("proc"), use_errno=True)
_libproc.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RUsageInfoV4)]
_libproc.proc_pid_rusage.restype = ctypes.c_int
_PROCESS = psutil.Process(os.getpid())


def _rusage() -> _RUsageInfoV4:
    info = _RUsageInfoV4()
    if _libproc.proc_pid_rusage(os.getpid(), _RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return info


def rss_bytes() -> int:
    return _PROCESS.memory_info().rss


def footprint_bytes() -> int:
    return _rusage().ri_phys_footprint


def lifetime_peak_footprint_bytes() -> int:
    return _rusage().ri_lifetime_max_phys_footprint


def max_rss_bytes() -> int:
    """getrusage ru_maxrss (bytes on macOS): kernel-tracked peak RSS of this process."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@dataclass(frozen=True)
class MemorySnapshot:
    rss: int
    footprint: int

    @staticmethod
    def now() -> "MemorySnapshot":
        return MemorySnapshot(rss=rss_bytes(), footprint=footprint_bytes())


class PeakSampler:
    """Polls RSS and phys_footprint every 10 ms on a daemon thread; use as a context manager."""

    def __init__(self) -> None:
        self.peak_rss = 0
        self.peak_footprint = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        snap = MemorySnapshot.now()
        self.peak_rss = max(self.peak_rss, snap.rss)
        self.peak_footprint = max(self.peak_footprint, snap.footprint)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            time.sleep(_SAMPLE_INTERVAL_S)

    def __enter__(self) -> "PeakSampler":
        self._sample()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()
