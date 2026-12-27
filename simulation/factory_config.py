"""工厂流水线的仿真参数。时间单位为秒，长度单位为米。"""

from dataclasses import dataclass
import math


BENCHMARK_BELT_SPEEDS = (0.02, 0.05, 0.10)


@dataclass(frozen=True)
class FactoryConfig:
    robot: str = "Panda"
    control_freq: float = 20
    belt_speed: float = 0.05
    feed_delay_seconds: float = 3.0
    # None preserves the original single-can and cyclic demo protocols.
    speed_profile: str | None = None
    disturbance: str = "D0"
    seed: int = 0
    load: float = 0.1
    load_end: float | None = None
    max_rate: float = 120.0
    pool_size: int = 12
    a_max: float = 0.5
    warmup: float = 0.0
    duration: float = 180.0
    drain: float = 90.0
    transport_timeout: float = 65.0

    def __post_init__(self):
        if not math.isfinite(self.control_freq) or self.control_freq <= 0:
            raise ValueError("control_freq must be finite and positive")
        if not math.isfinite(self.belt_speed) or self.belt_speed < 0:
            raise ValueError("belt_speed must be finite and nonnegative")
        if not math.isfinite(self.feed_delay_seconds) or self.feed_delay_seconds < 0:
            raise ValueError("feed_delay_seconds must be finite and nonnegative")
        if self.speed_profile is None:
            return
        if self.speed_profile not in ("V1", "V2", "V3", "V4", "V5", "V6", "V7"):
            raise ValueError("speed_profile must be V1 through V7")
        if self.disturbance not in ("D0", "D1", "D2", "D3"):
            raise ValueError("disturbance must be D0 through D3")
        if self.control_freq != 20:
            raise ValueError("the pipeline benchmark requires 20 Hz")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if type(self.pool_size) is not int or self.pool_size <= 0:
            raise ValueError("pool_size must be a positive integer per colour")
        if not 0 <= self.load <= 1 or (self.load_end is not None and not 0 <= self.load_end <= 1):
            raise ValueError("load and load_end must be in [0, 1]")
        for name in ("max_rate", "a_max", "warmup", "duration", "drain", "transport_timeout"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0 or (value == 0 and name != "warmup"):
                raise ValueError(f"invalid {name}: {value}")
            if name not in ("max_rate", "a_max"):
                steps = value * self.control_freq
                if not math.isclose(steps, round(steps), rel_tol=0, abs_tol=1e-9):
                    raise ValueError(f"{name} must be a multiple of 0.05 seconds")

    def planned_count(self, elapsed_s, *, warmup=False):
        """Integral of the requested rate over one phase, including its last tick."""
        if not math.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("elapsed_s must be finite and nonnegative")
        t = min(elapsed_s, self.warmup if warmup else self.duration)
        mean_load = self.load
        if not warmup and self.load_end is not None:
            mean_load += (self.load_end - self.load) * t / (2 * self.duration)
        return math.floor(self.max_rate * mean_load * t / 60 + 1e-10)
