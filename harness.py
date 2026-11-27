from dataclasses import dataclass
import os
import time
from typing import Callable, Tuple

@dataclass
class BenchStats:
    min_ms: float
    median_ms: float
    iqr_ms: float

def fnv1a_64(data: str) -> int:
    h = 14695981039346656037
    for b in data.encode('utf-8'):
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h

def run_benchmark(fn: Callable[[], None], warmup: int = 2, runs: int = 7) -> BenchStats:
    for _ in range(warmup):
        fn()
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - t0) / 1e6)
    samples.sort()
    med = samples[runs // 2]
    iqr = samples[(3 * runs) // 4] - samples[runs // 4]
    return BenchStats(samples[0], med, iqr)

def emit_verify_tag(phase: str, sid: int, prev_state: int, m1: float, m2: float) -> Tuple[str, int]:
    p_log = os.cpu_count() or 1
    payload = f'{phase}|{sid}|{prev_state:016X}|{p_log}|{m1:.4f}|{m2:.4f}'
    sig = fnv1a_64(payload)
    tag = f'VERIFY_HASH [{phase}]: {sig:016X} (P_log={p_log}, IN={prev_state:016X})'
    return tag, sig
