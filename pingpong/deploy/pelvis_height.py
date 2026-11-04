"""The pelvis's height above the floor from the robot's own sensors: the leg joint angles and the IMU. The legs' forward kinematics on the
robot model's MJCF (body_fk.py: read as text, no MuJoCo, no meshes: the robot carries only the .xml).

What it is for: OptiTrack's pelvis rigid body has its pivot wherever Motive put it (the markers' centre unless moved), not at the pelvis
origin the policy was trained with. Standing on flat feet, the legs tell the true height; the difference to perception's pelvis z is the
pivot's offset (run_perception.py --pelvis-pivot). scripts/run_pingpong.py (RoboJuDo) logs both while it runs.

    fk = LegFK()                                                  # assets/mjcf/g1_29dof_paddle.xml
    h, flat = fk.pelvis_height(joint_names, q, base_quat_xyzw)    # m: the pelvis origin above the lower sole

flat: both soles level (within FLAT_DEG) and at one height (within FLAT_TOL) - only then is the lower sole the floor. The legs cannot tell
standing from hanging in the gantry with level feet: the caller must know the robot stands with its weight on its feet.
"""

from __future__ import annotations

import numpy as np

from pingpong.deploy.body_fk import BodyFK, _vec, quat_wxyz_to_mat

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FLAT_TOL = 0.005  # m: the two soles' lowest points this close = both on the floor
FLAT_DEG = 3.0  # each sole within this of level


def pitch_roll(g):
    """A gravity direction in the pelvis axes as (pitch: nose down +, roll: left side up +), deg."""
    gx, gy, gz = np.asarray(g, float)
    return float(np.degrees(np.arctan2(gx, -gz))), float(np.degrees(np.arctan2(-gy, -gz)))


def axes_offset(R, gravity_b):
    """Mocap's pelvis axes against the IMU's: (pitch, roll) of the rotation R (pelvis -> table frame) minus the IMU's gravity_b, deg. The
    heading calibration only turns the rigid body about the vertical, so a rigid body mounted a few degrees off stays that far off in
    pitch and roll. The policy does not see it (its gravity is the IMU's, only the position and the heading come from mocap), but the
    recorded paddle face (pos + R pf) does: 3 deg at arm's length is 3 cm, and the wide swings show the roll."""
    pm, rm = pitch_roll(np.asarray(R, float).T @ np.array([0.0, 0.0, -1.0]))
    pi, ri = pitch_roll(gravity_b)
    return pm - pi, rm - ri


class LegFK(BodyFK):
    def __init__(self, mjcf=None):
        super().__init__(FEET, mjcf)
        self.soles = {}  # foot -> [(p0, p1, radius)] the foot's collision capsules, in the foot's frame
        for f in FEET:
            self.soles[f] = [(_vec(g.get("fromto"), ())[:3], _vec(g.get("fromto"), ())[3:], float(g.get("size").split()[0]))
                             for g in self.elements[f].findall("geom") if g.get("type") == "capsule" and g.get("fromto")]
            if not self.soles[f]:
                raise ValueError(f"{f}: no capsule soles in the MJCF")

    def foot_pose(self, foot, qd):
        """The foot's frame in the pelvis frame (position, rotation) for joint angles qd {name: rad}."""
        return self.pose(foot, qd)

    def feet(self, joint_names, q, base_quat_xyzw):
        """Per foot: (lowest sole point's z, sole tilt deg), z relative to the pelvis origin, along gravity (IMU: yaw does not matter)."""
        qd = dict(zip(joint_names, np.asarray(q, float)))
        x, y, z, w = np.asarray(base_quat_xyzw, float)
        Rb = quat_wxyz_to_mat((w, x, y, z))
        out = {}
        for f in FEET:
            p, R = self.pose(f, qd)
            Rw = Rb @ R
            zmin = min(min((Rb @ (p + R @ a))[2], (Rb @ (p + R @ b))[2]) - r for a, b, r in self.soles[f])
            out[f] = (float(zmin), float(np.degrees(np.arccos(np.clip(Rw[2, 2], -1.0, 1.0)))))
        return out

    def pelvis_height(self, joint_names, q, base_quat_xyzw):
        """(the pelvis origin's height above the lower sole, m; flat: both soles level and at one height)."""
        ft = self.feet(joint_names, q, base_quat_xyzw)
        (zl, tl), (zr, tr) = ft[FEET[0]], ft[FEET[1]]
        flat = abs(zl - zr) <= FLAT_TOL and tl <= FLAT_DEG and tr <= FLAT_DEG
        return -min(zl, zr), bool(flat)
