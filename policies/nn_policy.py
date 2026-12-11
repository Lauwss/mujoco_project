# -*- coding: utf-8 -*-
"""行为克隆策略网络: 17 维状态 -> 7 维归一化动作。

数据接口约定 (与 controllers/arm_base.py:ArmBase.neural_observation 一致):

    状态 s (21):
        [0:3]   末端位置 (世界坐标, m)
        [3:7]   末端四元数 (x,y,z,w)
        [7:9]   夹爪两指开合量 (m)
        [9:12]  物品中心 - 末端        (m)
        [12:15] 目标盒中心 - 末端      (m)
        [15:18] 阶段目标点 - 末端      (m)   由"已归位/已夹住"推断
        [18]    本臂物品已归位 (0/1)
        [19]    本臂物品在视野内 (0/1)
        [20]    已夹住物品 (0/1)

    动作 a (7):
        [0:3]   归一化末端位移 (OSC_POSE, 每维 ±1 对应 ±5 cm)
        [3:6]   姿态增量 (本方案恒为 0)
        [6]     夹爪 (-1 张开 / +1 闭合)

网络输出直接就是 env.step 需要的 7 维, 不需要再做任何换算, 因此无人机
侧"直接控制"就是 `action = policy(state); env.step(action)`。
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn as nn

STATE_DIM = 21
ACTION_DIM = 7


class MLP(nn.Module):
    def __init__(self, state_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(x))


class BCPolicy:
    """加载好的策略: 输入 numpy 状态, 输出 numpy 动作。"""

    def __init__(self, model: MLP, state_mean, state_std, meta=None):
        self.model = model.eval()
        self.state_mean = np.asarray(state_mean, dtype=np.float32)
        self.state_std = np.asarray(state_std, dtype=np.float32)
        self.meta = meta or {}

    # ------------------------------------------------------------ 推理
    @torch.no_grad()
    def predict(self, state) -> np.ndarray:
        s = np.asarray(state, dtype=np.float32).reshape(-1)
        z = (s - self.state_mean) / self.state_std
        out = self.model(torch.from_numpy(z).unsqueeze(0))[0].numpy()
        return np.clip(out, -1.0, 1.0).astype(np.float32)

    def __call__(self, state) -> np.ndarray:
        return self.predict(state)

    # ------------------------------------------------------------ 存取
    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save({
            "state_dict": self.model.state_dict(),
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "meta": self.meta,
            "state_dim": STATE_DIM,
            "action_dim": ACTION_DIM,
        }, path)

    @classmethod
    def load(cls, path: str) -> "BCPolicy":
        blob = torch.load(path, map_location="cpu", weights_only=False)
        model = MLP(int(blob.get("state_dim", STATE_DIM)), int(blob.get("action_dim", ACTION_DIM)))
        model.load_state_dict(blob["state_dict"])
        return cls(model, blob["state_mean"], blob["state_std"], blob.get("meta"))


def save_dataset(path: str, states, actions, episodes=None, arms=None, meta=None) -> None:
    """保存采集数据 (npz, 同时写一份 csv 方便外部查看)。"""
    states = np.asarray(states, dtype=np.float32)
    actions = np.asarray(actions, dtype=np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.savez_compressed(
        path,
        states=states,
        actions=actions,
        episodes=np.asarray(episodes if episodes is not None else [], dtype=np.int32),
        arms=np.asarray(arms if arms is not None else [], dtype=np.int8),
        meta=np.array([json.dumps(meta or {}, ensure_ascii=False)]),
    )
    csv_path = os.path.splitext(path)[0] + ".csv"
    table = np.concatenate([states, actions], axis=1)
    header = ",".join(
        [f"s{i}" for i in range(states.shape[1])] + [f"a{i}" for i in range(actions.shape[1])]
    )
    np.savetxt(csv_path, table, delimiter=",", header=header, comments="", fmt="%.6f")


def load_dataset(path: str):
    blob = np.load(path, allow_pickle=True)
    meta = json.loads(str(blob["meta"][0])) if "meta" in blob else {}
    return blob["states"], blob["actions"], blob["episodes"], blob["arms"], meta
