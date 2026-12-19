"""Fuzzy gain scheduler for the PID tracking layer.

经典模糊 PID 整定：以误差归一化值 ``|e|`` 与误差变化率归一化值 ``|ec|`` 为输入，
经 49 条模糊规则在线输出 Kp / Ki / Kd 的调整量，再由 ``PIDController.set_gains`` 生效。

语言变量集 {NB, NM, NS, ZO, PS, PM, PB}，隶属度用三角形，去模糊化用重心法。
整定原则：
    |e| 大 -> Kp 大、Ki 小、Kd 小（加快逼近，避免积分饱和与微分冲击）
    |e| 中 -> 三者取中，平稳过渡
    |e| 小 -> Kp 小、Ki 大、Kd 大（抑制超调、消除静差）

注意：输出会被钳位，Kd 不会变成负值。负的 Kd 会拖慢响应。
"""

from dataclasses import dataclass

import numpy as np

# 语言变量索引：0..6 对应 NB, NM, NS, ZO, PS, PM, PB
N_LABELS = 7
LABEL_CENTERS = np.array([-1.0, -2.0 / 3.0, -1.0 / 3.0, 0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])

# ---- 49 条规则表，行索引 = e 的语言值，列索引 = ec 的语言值 ----
# 每行 7 个数，值为输出语言变量索引（0=NB ... 6=PB）
RULE_KP = np.array([
    [6, 6, 5, 5, 4, 3, 3],   # e = NB
    [6, 6, 5, 4, 4, 3, 2],   # e = NM
    [5, 5, 5, 4, 3, 2, 2],   # e = NS
    [5, 5, 4, 3, 2, 1, 1],   # e = ZO
    [4, 4, 3, 2, 2, 1, 1],   # e = PS
    [4, 3, 2, 1, 1, 1, 0],   # e = PM
    [3, 3, 1, 1, 1, 0, 0],   # e = PB
], dtype=int)

RULE_KI = np.array([
    [0, 0, 1, 1, 2, 3, 3],
    [0, 0, 1, 2, 2, 3, 3],
    [0, 1, 2, 2, 3, 4, 4],
    [1, 1, 2, 3, 4, 5, 5],
    [1, 2, 3, 4, 4, 5, 6],
    [3, 3, 4, 4, 5, 6, 6],
    [3, 3, 4, 5, 5, 6, 6],
], dtype=int)

RULE_KD = np.array([
    [4, 1, 0, 0, 0, 2, 4],
    [4, 1, 0, 1, 1, 2, 3],
    [3, 1, 1, 1, 2, 2, 3],
    [3, 1, 1, 1, 1, 1, 3],
    [3, 3, 3, 3, 3, 3, 3],
    [6, 1, 4, 4, 4, 4, 6],
    [6, 5, 5, 5, 4, 4, 6],
], dtype=int)


@dataclass
class FuzzyScales:
    """各输出的调整幅度，以基准增益为参照。"""

    kp_span: float = 0.60   # Kp 最大调整 +-60% 基准值
    ki_span: float = 0.80   # Ki 最大调整 +-80% 基准值
    kd_span: float = 0.60   # Kd 最大调整 +-60% 基准值
    e_max: float = 0.40     # 误差归一化基准，单位 m；超过此值一律按 |e_n| = 1 处理
    ec_max: float = 1.50    # 误差变化率归一化基准，单位 m/s


def _membership(x: float) -> np.ndarray:
    """三角形隶属度，输入已归一化到 [-1, 1]，返回 7 个语言值的隶属度。"""
    mu = np.zeros(N_LABELS, dtype=float)
    x = float(np.clip(x, -1.0, 1.0))
    # 每个语言值以 LABEL_CENTERS[i] 为峰值，半宽 = 1/3
    for i, center in enumerate(LABEL_CENTERS):
        left = center - 1.0 / 3.0
        right = center + 1.0 / 3.0
        if left < x < right:
            peak = 1.0 - abs(x - center) / (1.0 / 3.0)
            mu[i] = max(peak, 0.0)
    # 端点处补足：x 恰在 -1 或 1 时只有最外侧语言值被激活
    if abs(x + 1.0) < 1e-9:
        mu[0] = 1.0
    elif abs(x - 1.0) < 1e-9:
        mu[-1] = 1.0
    elif mu.sum() <= 1e-12:
        # 落在两个三角形交界的中间点，取最近的两个语言值各 0.5
        idx = int(np.argmin(np.abs(np.abs(LABEL_CENTERS) - abs(x))))
        mu[idx] = 1.0
    return mu


def _defuzzify(activations: np.ndarray, rule_table: np.ndarray) -> float:
    """重心法（加权平均）去模糊化，返回 [-1, 1] 的归一化调整量。"""
    total_weight = 0.0
    weighted_sum = 0.0
    rows, cols = activations.shape
    for i in range(rows):
        for j in range(cols):
            w = activations[i, j]
            if w <= 0.0:
                continue
            out_center = LABEL_CENTERS[rule_table[i, j]]
            weighted_sum += w * out_center
            total_weight += w
    if total_weight <= 1e-12:
        return 0.0
    return weighted_sum / total_weight


class FuzzyTuner:
    """根据误差状态在线给出 PID 增益调整量。"""

    def __init__(self, scales: FuzzyScales | None = None):
        self.scales = scales or FuzzyScales()
        self.last_delta = np.zeros(3, dtype=float)   # [dKp_norm, dKi_norm, dKd_norm]
        self.last_inputs = (0.0, 0.0)                # (e_n, ec_n)，调试用

    def normalize(self, error_norm: float, error_rate_norm: float) -> tuple[float, float]:
        e_n = float(np.clip(error_norm / self.scales.e_max, -1.0, 1.0))
        ec_n = float(np.clip(error_rate_norm / self.scales.ec_max, -1.0, 1.0))
        return e_n, ec_n

    def infer(self, error_norm: float, error_rate_norm: float) -> tuple[float, float, float]:
        """返回 (kp, ki, kd) 的调整系数，形如 1.0 + delta。"""
        e_n, ec_n = self.normalize(error_norm, error_rate_norm)
        self.last_inputs = (e_n, ec_n)

        # 增益整定只关心误差幅值，不看符号：取 |e|、|ec| 后映射到语言值一侧。
        # _membership 的索引 3..6（ZO..PB）对应幅值 0..1；
        # 而 49 条规则表是按幅值从大到小的书写顺序排布（索引 0..3 为 NB..ZO），
        # 故用 [3::-1] 翻转视图查表，保持经典规则表的原始语义与条数不变。
        mu_e = _membership(abs(e_n))[3:]
        mu_ec = _membership(abs(ec_n))[3:]
        # 规则激活强度取 min（Mamdani 与运算）
        activations = np.minimum.outer(mu_e, mu_ec)

        view_kp = RULE_KP[3::-1, 3::-1]
        view_ki = RULE_KI[3::-1, 3::-1]
        view_kd = RULE_KD[3::-1, 3::-1]

        d_kp = _defuzzify(activations, view_kp)
        d_ki = _defuzzify(activations, view_ki)
        d_kd = _defuzzify(activations, view_kd)
        self.last_delta = np.array([d_kp, d_ki, d_kd])

        return (
            1.0 + self.scales.kp_span * d_kp,
            1.0 + self.scales.ki_span * d_ki,
            1.0 + self.scales.kd_span * d_kd,
        )

    def apply(self, base_kp: float, base_ki: float, base_kd: float,
              error_norm: float, error_rate_norm: float) -> tuple[float, float, float]:
        """把模糊调整量作用到基准增益上，并保证 Kd 非负。"""
        f_kp, f_ki, f_kd = self.infer(error_norm, error_rate_norm)
        kp = base_kp * f_kp
        ki = base_ki * f_ki
        kd = base_kd * f_kd
        # 硬性下限：Kd 为负会拖慢响应
        return max(kp, 1e-6), max(ki, 0.0), max(kd, 0.0)
