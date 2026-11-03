"""The actor's observation (pingpong/envs/hitter_env_cfg.py PolicyCfg, in its order), rebuilt from robot signals:

    pelvis angular velocity (pelvis frame) 3 | joint angles - default 29 | joint velocities 29 | last action 29 |
    gravity direction (pelvis frame) 3 | pelvis forward (table xy) 2 | station - pelvis (table xy) 2 |
    racket target - pelvis (table) 3 | racket target velocity 3 | time to strike 1 | racket face normal 3   = 107

On the robot the first five come from the G1 (IMU, encoders, the policy itself) and the pelvis pose from OptiTrack, in the
table frame. The gravity direction and the forward direction are separate inputs because they have separate sources there
(IMU orientation: roll and pitch are right, its yaw drifts; OptiTrack: the heading); in a simulator both come from one pose.
"""

from __future__ import annotations

import numpy as np

OBS_DIM = 107
# the training's observation noise (uniform half widths), in this order; 0 = none
NOISE = [(3, 0.2), (29, 0.01), (29, 0.5), (29, 0.0), (3, 0.05), (2, 0.02), (2, 0.01), (3, 0.01), (3, 0.05), (1, 0.0), (3, 0.02)]
TERMS = ["base_ang_vel", "joint_pos", "joint_vel", "actions", "projected_gravity", "base_forward_xy", "base_target_delta_xy",
         "racket_target_rel_base", "racket_target_vel_w", "time_to_strike", "racket_target_normal"]


def gravity_in_pelvis(R):
    """Gravity's direction in the pelvis frame from the pelvis rotation (world <- pelvis)."""
    return R.T @ np.array([0.0, 0.0, -1.0])


def forward_xy(R):
    """The pelvis x axis in the table plane, normalized."""
    return R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-6)


def build_obs(ang_vel_b, q_rel, dq, last_action, gravity_b, fwd_xy, pelvis_pos, clock, with_normal=True):
    """The 107 (with_normal) or 104 values. q_rel / dq / last_action in the policy's joint order; pelvis_pos in the table frame."""
    o = np.concatenate([ang_vel_b, q_rel, dq, last_action, gravity_b, fwd_xy, clock.station - pelvis_pos[:2], clock.tp - pelvis_pos,
                        clock.tv, [clock.time_to_strike]])
    return np.concatenate([o, clock.tn]) if with_normal else o


def split(obs):
    """{term: values} of an observation (for logs and checks)."""
    out, i = {}, 0
    for name, (n, _) in zip(TERMS, NOISE):
        out[name] = obs[i:i + n]
        i += n
    return out
