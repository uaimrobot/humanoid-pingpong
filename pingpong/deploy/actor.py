"""The trained actor and its action -> joint target map.

Actor: rsl_rl's actor, (obs - mean) / (std + 0.01) -> MLP(512, 256, 128, ELU) -> 29 action means (scripts/main/eval_mujoco.py
Actor, the same arithmetic). It loads from a training checkpoint (torch) or from an .npz made with `export_npz` (numpy only,
for a computer without torch).

JointMap: q* = default + 0.25 x tau_max / kp x a per joint (pingpong/robot/actuators.py: the motor model every simulator here
uses), in the policy's joint order, with the reorder to and from the motor order (left leg, right leg, waist, left arm, right
arm = actuators.JOINTS = the G1's motor indices). The motors run tau = kp (q* - q) - kd dq, clipped to tau_max.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pingpong.robot import actuators as ha


class Actor:
    def __init__(self, path):
        path = Path(path)
        if path.suffix == ".npz":
            z = np.load(path)
            self.mean, self.std = z["mean"], z["std"]
            self.W = [(z[f"w{i}"], z[f"b{i}"]) for i in range(4)]
        else:
            import torch

            sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
            self.mean, self.std = sd["obs_normalizer._mean"][0].numpy(), sd["obs_normalizer._std"][0].numpy()
            self.W = [(sd[f"mlp.{i}.weight"].numpy(), sd[f"mlp.{i}.bias"].numpy()) for i in (0, 2, 4, 6)]
        self.obs_dim = int(self.mean.shape[0])

    def __call__(self, obs):
        x = (obs - self.mean) / (self.std + 0.01)
        for i, (W, b) in enumerate(self.W):
            x = W @ x + b
            if i < 3:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))  # ELU
        return x

    def export_npz(self, path):
        np.savez(path, mean=self.mean, std=self.std, **{f"w{i}": W for i, (W, _) in enumerate(self.W)},
                 **{f"b{i}": b for i, (_, b) in enumerate(self.W)})


class JointMap:
    def __init__(self, policy_joint_names):
        self.names = [str(x) for x in policy_joint_names]
        self.perm = np.array([ha.JOINTS.index(j) for j in self.names])  # policy index -> motor index
        self.default = ha.DEFAULT[self.perm]
        self.kp, self.kd, self.tau_max = ha.KP[self.perm], ha.KD[self.perm], ha.TORQUE_LIMIT[self.perm]
        self.scale = np.array([0.25 * ha.TORQUE_LIMIT[i] / ha.KP[i] for i in self.perm])

    def target(self, a):
        """Joint targets, policy order."""
        return self.default + self.scale * a

    def to_motor(self, x_policy):
        out = np.zeros(len(ha.JOINTS))
        out[self.perm] = x_policy
        return out

    def from_motor(self, x_motor):
        return np.asarray(x_motor)[self.perm]
