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

    def __post_init__(self):
        if not math.isfinite(self.control_freq) or self.control_freq <= 0:
            raise ValueError("control_freq must be finite and positive")
        if not math.isfinite(self.belt_speed) or self.belt_speed < 0:
            raise ValueError("belt_speed must be finite and nonnegative")
        if not math.isfinite(self.feed_delay_seconds) or self.feed_delay_seconds < 0:
            raise ValueError("feed_delay_seconds must be finite and nonnegative")
