import time
import psutil
import torch
from typing import Dict, Any, Optional


class ResourceMonitor:
    """
    Monitor CPU, GPU, and memory resources during execution.
    Tracks:
    - Wall-clock duration
    - Peak CPU RAM (RSS of current process)
    - Peak GPU VRAM allocated during the explanation pass (delta from start)
    - Throughput: examples/sec and tokens/sec (populated via get_stats())
    """

    def __init__(self):
        self.reset()
        self._gpu_available = torch.cuda.is_available()

    def reset(self) -> None:
        self.start_time: Optional[float] = None
        self.end_time: Optional[float] = None
        self.peak_cpu_ram: float = 0.0
        self.peak_gpu_ram: float = 0.0
        self.start_gpu_ram: float = 0.0
        self._is_running: bool = False

    def start(self) -> None:
        self.reset()
        self._is_running = True
        self.start_time = time.time()

        if self._gpu_available:
            # Reset peak stats so max_memory_allocated() reflects only this pass.
            torch.cuda.reset_peak_memory_stats()
            self.start_gpu_ram = torch.cuda.memory_allocated() / (1024 ** 3)

        self.peak_cpu_ram = self._get_cpu_memory()

    def update(self) -> None:
        if self._is_running:
            self.peak_cpu_ram = max(self.peak_cpu_ram, self._get_cpu_memory())

    def stop(self) -> None:
        self.end_time = time.time()
        self.update()                       # sample while still running: update() does nothing afterwards
        self._is_running = False

        if self._gpu_available:
            # max_memory_allocated() is the peak since the last reset_peak_memory_stats()
            # call in start(), so it correctly reflects only the explanation pass.
            self.peak_gpu_ram = torch.cuda.max_memory_allocated() / (1024 ** 3)

    def get_stats(
        self,
        n_examples: Optional[int] = None,
        n_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Return resource statistics.

        Args:
            n_examples: Number of examples processed (enables examples_per_sec).
            n_tokens:   Total tokens processed (enables tokens_per_sec).
                        For text: sum of sequence lengths across all examples.
                        For vision: n_examples * (H * W) pixels, or just n_examples.

        Returns dict with:
            duration_sec          — wall-clock seconds for the explanation pass
            peak_cpu_ram_gb       — peak RSS of this process during the pass (GB)
            peak_gpu_vram_gb      — peak VRAM allocated during the pass (GB, delta from start)
            examples_per_sec      — throughput in examples/sec (None if n_examples not given)
            tokens_per_sec        — throughput in tokens/sec (None if n_tokens not given)
            vram_note             — clarifies what peak_gpu_vram_gb measures
        """
        duration = 0.0
        if self.start_time:
            end = self.end_time or time.time()
            duration = end - self.start_time

        # VRAM delta: how much extra VRAM the explanation pass consumed.
        # This excludes model weights already loaded before start() was called.
        vram_delta = max(0.0, self.peak_gpu_ram - self.start_gpu_ram)

        stats: Dict[str, Any] = {
            "duration_sec": round(duration, 4),
            "peak_cpu_ram_gb": round(self.peak_cpu_ram, 4),
            # Use delta so the number reflects the explanation pass cost,
            # not the total VRAM including model weights.
            "peak_gpu_vram_gb": round(vram_delta, 4),
            "examples_per_sec": None,
            "tokens_per_sec": None,
            "vram_note": (
                "peak_gpu_vram_gb is the VRAM delta during the explanation pass "
                "(excludes model weights already loaded before the run)."
            ),
        }

        if n_examples is not None and duration > 0:
            stats["examples_per_sec"] = round(n_examples / duration, 4)

        if n_tokens is not None and duration > 0:
            stats["tokens_per_sec"] = round(n_tokens / duration, 4)

        return stats

    def _get_cpu_memory(self) -> float:
        try:
            return psutil.Process().memory_info().rss / (1024 ** 3)
        except Exception:
            return 0.0

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()
