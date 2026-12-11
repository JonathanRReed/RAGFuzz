"""VRAM monitoring and throttling for local providers."""

from __future__ import annotations

import asyncio
import logging
import platform
import subprocess
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("ragfuzz")


@dataclass
class VRAMInfo:
    """Information about GPU VRAM."""

    total_mb: int
    free_mb: int
    used_mb: int
    gpu_count: int


class VRAMMonitor:
    """Monitor GPU VRAM for NVIDIA and Apple Silicon."""

    def __init__(self, threshold_mb: int = 1024, cache_ttl_seconds: float = 1.0):
        """Initialize VRAM monitor.

        Args:
            threshold_mb: Minimum free VRAM threshold in MB.
            cache_ttl_seconds: Minimum interval between subprocess polls.
        """
        self.threshold_mb = threshold_mb
        self._cache_ttl = max(0.0, float(cache_ttl_seconds))
        self._platform = self._detect_platform()
        self._last_check: VRAMInfo | None = None
        self._last_check_time: float = 0.0
        self._last_check_platform: str | None = None

    def _detect_platform(self) -> str:
        """Detect current platform.

        Returns:
            Platform identifier: "nvidia", "mac", or "none".
        """
        try:
            result = subprocess.run(
                ["nvidia-smi", "--version"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return "nvidia"
        except (OSError, subprocess.SubprocessError):
            pass

        if platform.system() == "Darwin" and platform.machine().lower() in {"arm64", "aarch64"}:
            logger.warning(
                "VRAM monitoring on Apple Silicon is not fully supported. "
                "Only system RAM is measured. GPU memory monitoring requires Metal APIs."
            )
            return "mac"

        return "none"

    def get_vram_info(self, *, force_refresh: bool = False) -> VRAMInfo:
        """Get current VRAM information (cached for ``cache_ttl_seconds``).

        Args:
            force_refresh: Bypass the TTL reading cache.

        Returns:
            VRAMInfo object with current memory stats.
        """
        now = time.monotonic()
        if (
            not force_refresh
            and self._last_check is not None
            and self._last_check_platform == self._platform
            and (now - self._last_check_time) < self._cache_ttl
        ):
            return self._last_check

        if self._platform == "nvidia":
            info = self._get_nvidia_vram()
        elif self._platform == "mac":
            info = self._get_mac_vram()
        else:
            info = VRAMInfo(total_mb=0, free_mb=0, used_mb=0, gpu_count=0)

        self._last_check = info
        self._last_check_time = now
        self._last_check_platform = self._platform
        return info

    def _get_nvidia_vram(self) -> VRAMInfo:
        """Get VRAM info from nvidia-smi.

        Reports ``min(gpu_free_mb)`` across active GPUs so a nearly OOM GPU is
        never masked behind an idle sibling GPU.

        Returns:
            VRAMInfo object.
        """
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.total,memory.free,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                return VRAMInfo(total_mb=0, free_mb=0, used_mb=0, gpu_count=0)

            totals: list[int] = []
            frees: list[int] = []
            useds: list[int] = []

            for line in result.stdout.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split(",")
                if len(parts) >= 3:
                    totals.append(int(float(parts[0].strip())))
                    frees.append(int(float(parts[1].strip())))
                    useds.append(int(float(parts[2].strip())))

            if not frees:
                return VRAMInfo(total_mb=0, free_mb=0, used_mb=0, gpu_count=0)

            return VRAMInfo(
                total_mb=sum(totals),
                free_mb=min(frees),
                used_mb=sum(useds),
                gpu_count=len(frees),
            )

        except (OSError, subprocess.SubprocessError, ValueError):
            return VRAMInfo(total_mb=0, free_mb=0, used_mb=0, gpu_count=0)

    def _get_mac_vram(self) -> VRAMInfo:
        """Get unified memory info from vm_stat/sysctl (Apple Silicon).

        Note: On Apple Silicon, unified memory is measured. This is system RAM,
        not GPU-specific memory. GPU memory monitoring requires Metal APIs.

        Returns:
            VRAMInfo object with system memory stats.
        """
        try:
            result = subprocess.run(
                ["vm_stat"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                return VRAMInfo(total_mb=0, free_mb=0, used_mb=0, gpu_count=0)

            page_size = 4096
            free_pages = 0
            inactive_pages = 0

            for line in result.stdout.splitlines():
                if "page size of" in line:
                    # Apple Silicon reports 16384-byte pages in the header.
                    try:
                        page_size = int(line.split("page size of")[1].split("bytes")[0].strip())
                    except (IndexError, ValueError):
                        page_size = 4096
                elif "Pages free:" in line:
                    free_pages = int(line.split(":")[1].strip().strip("."))
                elif "Pages inactive:" in line:
                    inactive_pages = int(line.split(":")[1].strip().strip("."))

            free_mb = (free_pages + inactive_pages) * page_size // (1024 * 1024)

            result2 = subprocess.run(
                ["sysctl", "-n", "hw.memsize"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result2.returncode != 0 or not result2.stdout.strip():
                return VRAMInfo(total_mb=0, free_mb=0, used_mb=0, gpu_count=0)

            total_mb = int(result2.stdout.strip()) // (1024 * 1024)
            used_mb = max(0, total_mb - free_mb)

            return VRAMInfo(
                total_mb=total_mb,
                free_mb=free_mb,
                used_mb=used_mb,
                gpu_count=1,
            )

        except (OSError, subprocess.SubprocessError, ValueError):
            return VRAMInfo(total_mb=0, free_mb=0, used_mb=0, gpu_count=0)

    def _info_should_throttle(self, vram: VRAMInfo) -> bool:
        if vram.total_mb <= 0:
            # Memory could not be measured on this host. Never throttle on a
            # reading that does not exist.
            return False
        return vram.free_mb < self.threshold_mb

    def should_throttle(self) -> bool:
        """Check if we should throttle based on VRAM.

        Returns:
            True if VRAM is below threshold.
        """
        return self._info_should_throttle(self.get_vram_info())

    async def check_vram_async(self, *, force_refresh: bool = False) -> VRAMInfo:
        """Non-blocking VRAM check offloaded to a worker thread."""
        return await asyncio.to_thread(self.get_vram_info, force_refresh=force_refresh)

    async def should_throttle_async(self, *, force_refresh: bool = False) -> bool:
        """Non-blocking throttle check."""
        return self._info_should_throttle(
            await self.check_vram_async(force_refresh=force_refresh)
        )

    async def wait_for_vram_async(
        self,
        check_interval: float = 1.0,
        max_wait: float = 30.0,
        deadline: float | None = None,
    ) -> None:
        """Wait until sufficient VRAM is available without blocking the event loop.

        Args:
            check_interval: Time between checks in seconds.
            max_wait: Longest time to hold a case back. Memory that stays low
                slows a run down; it must not hang it.
            deadline: Optional monotonic timestamp after which waiting stops.
        """
        started = time.monotonic()
        while True:
            now = time.monotonic()
            if (now - started) >= max_wait:
                break
            if deadline is not None and now >= deadline:
                break
            if not await self.should_throttle_async(force_refresh=True):
                break

            remaining_wait = max_wait - (time.monotonic() - started)
            sleep_for = min(check_interval, remaining_wait)
            if deadline is not None:
                sleep_for = min(sleep_for, deadline - time.monotonic())
            if sleep_for <= 0:
                break
            await asyncio.sleep(sleep_for)

    async def wait_for_vram(
        self,
        check_interval: float = 1.0,
        max_wait: float = 30.0,
        deadline: float | None = None,
    ) -> None:
        """Wait until sufficient VRAM is available, up to ``max_wait`` seconds."""
        await self.wait_for_vram_async(
            check_interval=check_interval,
            max_wait=max_wait,
            deadline=deadline,
        )

    def get_stats(self) -> dict[str, Any]:
        """Get VRAM stats for reporting.

        Returns:
            Dictionary with VRAM statistics.
        """
        vram = self.get_vram_info()
        return {
            "platform": self._platform,
            "total_mb": vram.total_mb,
            "free_mb": vram.free_mb,
            "used_mb": vram.used_mb,
            "gpu_count": vram.gpu_count,
            "threshold_mb": self.threshold_mb,
            "should_throttle": self._info_should_throttle(vram),
        }
