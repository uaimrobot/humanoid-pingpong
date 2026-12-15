"""The swing library (scripts/motions/make_swing_lib.py output) as the deployment needs it, computed as scripts/main/eval_mujoco.py
computes it: per swing its first frame, length and strike frame, its reference strike (face position relative to the swing's
station, velocity, hitting-face normal) and its ready pose (frame 0)."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def quat_mat(q):
    """Rotation matrix of a wxyz quaternion (eval_mujoco.quat_mat: the same arithmetic, so the same bits)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class SwingLibrary:
    def __init__(self, path):
        self.path = Path(path)
        lib = np.load(self.path)
        self.names = [str(x) for x in lib["seg_names"]]
        self.joint_names = [str(x) for x in lib["joint_names"]]  # the policy's joint order
        self.fps = float(np.asarray(lib["fps"]).reshape(-1)[0])
        bodies = [str(x) for x in lib["body_names"]]
        fi, pi = bodies.index("right_paddle_face"), bodies.index("pelvis")
        self.seg_start = lib["seg_start"].astype(int)
        self.seg_len = lib["seg_len"].astype(int)
        self.seg_end = self.seg_start + self.seg_len
        self.strike_idx = lib["strike_idx"].astype(int)
        k = self.seg_start + self.strike_idx
        st = lib["body_pos_w"][self.seg_start, pi].copy()
        st[:, 2] = 0.0
        sign = lib["swing_sign"].astype(float)
        self.sign = sign
        self.strike_pos = lib["body_pos_w"][k, fi] - st  # relative to the swing's station (its pelvis xy at frame 0)
        self.strike_vel = lib["body_lin_vel_w"][k, fi]
        self.strike_normal = np.stack([sign[c] * quat_mat(lib["body_quat_w"][k[c], fi])[:, 1] for c in range(len(k))])
        self.joint_pos = lib["joint_pos"]  # (frames, joints), policy order: the reference look-ahead's source
        self.ready_q = self.joint_pos[self.seg_start]  # (swings, joints)
        self.joint_vel = lib["joint_vel"]  # the `joint_vel` look-ahead's source
        self.pelvis_pos = lib["body_pos_w"][:, pi]  # (frames, 3): the `pelvis` look-ahead's source
        pq = lib["body_quat_w"][:, pi]  # wxyz
        self.pelvis_yaw = np.arctan2(2 * (pq[:, 0] * pq[:, 3] + pq[:, 1] * pq[:, 2]), 1 - 2 * (pq[:, 2] ** 2 + pq[:, 3] ** 2))
        self.ready_root_z = lib["body_pos_w"][self.seg_start, pi, 2]
        self.ready_root_quat = lib["body_quat_w"][self.seg_start, pi]

    def __len__(self):
        return len(self.names)
