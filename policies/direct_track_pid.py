"""Backward-compatible alias: the direct-tracking gains now live on the base policy.

`DirectTrackPolicy` 在 PR 之后已经把“斜向接近锥 + 带速前馈 + 抓取点抬到罐肩 +
OSC 滞后补偿”收进基类，本文件只保留策略名和可调参数入口，避免两条策略走两套
实现。
"""

from policies.pickplace import DirectTrackPolicy

DIRECT_GAINS = {"kp": 40.0, "ki": 50.0, "kd": 0.12, "integral_gate": 0.05}
# 与基类保持一致：接近锥斜率 1.5 + 抬升上限 90 mm，消掉指体在罐肩侧撞导致的顶翻。
SLOPE_BY_BELT_SPEED = {0.02: 1.5, 0.05: 1.5, 0.10: 1.5}
CONE_SLOPE_DEFAULT = 1.5
CONE_LIFT_MAX = 0.09
GRASP_Z_OFFSET = 0.015
FEEDFORWARD_LEAD = 0.06
_CAN_VELOCITY_ALPHA = 0.4


class DirectTrackPIDPolicy(DirectTrackPolicy):
    """与 direct-track 同形态，保留独立策略名供对照实验。"""

    slope_by_belt_speed = SLOPE_BY_BELT_SPEED
    slope_default = CONE_SLOPE_DEFAULT
    cone_height_max = CONE_LIFT_MAX
    grasp_z_offset = GRASP_Z_OFFSET
    feedforward_lead = FEEDFORWARD_LEAD
    velocity_alpha = _CAN_VELOCITY_ALPHA
    pid_gains = DIRECT_GAINS
