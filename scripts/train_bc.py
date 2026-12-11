# -*- coding: utf-8 -*-
"""训练行为克隆策略 (17 维状态 -> 7 维动作)。

用法:
    python scripts/train_bc.py --data data/bc_dataset.npz --epochs 80
输出:
    data/bc_policy.pt
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from policies.nn_policy import BCPolicy, MLP, load_dataset  # noqa: E402

DATA_DIR = os.path.join(ROOT, "data")


def main():
    parser = argparse.ArgumentParser(description="训练 BC 策略")
    parser.add_argument("--data", default=os.path.join(DATA_DIR, "bc_dataset.npz"))
    parser.add_argument("--out", default=os.path.join(DATA_DIR, "bc_policy.pt"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val", type=float, default=0.1)
    parser.add_argument("--gripper-weight", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    states, actions, episodes, arms, meta = load_dataset(args.data)
    print(f"数据: {args.data}  states={states.shape} actions={actions.shape} "
          f"回合={int(episodes.max()) + 1 if episodes.size else 0}")

    # 按回合切分训练/验证, 避免同一轨迹的相邻帧同时出现在两侧造成虚高
    eps = np.unique(episodes) if episodes.size else np.array([0])
    rng = np.random.default_rng(args.seed)
    rng.shuffle(eps)
    n_val = max(1, int(round(len(eps) * args.val))) if len(eps) > 1 else 0
    val_eps = set(eps[:n_val].tolist())
    is_val = np.array([e in val_eps for e in episodes]) if episodes.size else np.zeros(len(states), bool)
    x_tr, y_tr = states[~is_val], actions[~is_val]
    x_va, y_va = (states[is_val], actions[is_val]) if is_val.any() else (states, actions)

    mean = x_tr.mean(axis=0)
    std = x_tr.std(axis=0) + 1e-6

    def tensor(x):
        return torch.from_numpy(((x - mean) / std).astype(np.float32))

    xt, yt = tensor(x_tr), torch.from_numpy(y_tr)
    xv, yv = tensor(x_va), torch.from_numpy(y_va)

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    # 夹爪开合时刻决定抓取成败，单独加权，避免被位置误差淹没
    w = torch.ones(7)
    w[6] = args.gripper_weight

    def mse(pred, target):
        return (((pred - target) ** 2) * w).mean()

    loss_fn = mse
    n = len(xt)
    best = float("inf")
    best_state = None
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n)
        model.train()
        total = 0.0
        for i in range(0, n, args.batch):
            idx = perm[i:i + args.batch]
            opt.zero_grad()
            loss = loss_fn(model(xt[idx]), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            val = float(loss_fn(model(xv), yv))
        if val < best:
            best = val
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:3d}  train_mse {total / n:.5f}  val_mse {val:.5f}  "
                  f"({time.time() - t0:.0f}s)")

    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        pred = model(xv).numpy()
    err_pos = float(np.abs(pred[:, :3] - y_va[:, :3]).mean())
    err_grip = float(np.abs(pred[:, 6] - y_va[:, 6]).mean())
    print(f"验证集: 位置动作 MAE {err_pos:.4f} (归一化单位, 1.0 = 5cm), "
          f"夹爪 MAE {err_grip:.4f}, 最佳 val_mse {best:.5f}")

    policy = BCPolicy(model, mean, std, meta={
        "trained_on": os.path.basename(args.data),
        "samples": int(len(states)),
        "val_mse": best,
        "source": meta,
    })
    policy.save(args.out)
    print(f"模型: {args.out}")


if __name__ == "__main__":
    main()
