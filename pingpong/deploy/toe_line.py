"""The pelvis pose of a robot that stands with its TOES ON A LINE in front of the table (2026-12-15): no pelvis stickers.

Why: the player needs torso_link's pose, Motive knows only the torso rigid body's, and the constant step between the two (the torso mount)
was measured against a pelvis rigid body. The robot can be its own reference instead. Both feet flat on the floor, the toe tips on a tape
line parallel to the table's near edge at a measured distance, the feet equally far left and right of the table's centre line: the leg
joint angles and the IMU's gravity then give the pelvis in the table frame, and from there scripts/deploy/torso_calibration.py --toes
goes on as it does with a measured pelvis.

    stand = ToeStand()
    s = stand.pelvis(legs, gravity_b, toes=0.40)     # legs {joint: rad}; toes: m from the table's edge to the line, on the floor
    s.pos, s.R                                       # the pelvis, table frame

height    the soles on the floor (z = 0)
tilt      the IMU's gravity
heading   the direction in which the two toe tips are equally far forward (the line is parallel to the table's edge)
x, y      the toe tips on the line, their middle `centre` m left of the table's centre line

What an error costs (tests/deploy/test_torso_toes.py): one toe 5 mm off the line turns the heading by 5 mm / the feet's distance (1.2 deg at
0.24 m); the line 5 mm off moves the robot 5 mm. A knee or hip pitch encoder 0.5 deg off on ONE leg does about as much (its toe goes ~3-6 mm).
Feet further apart make the heading better. Numpy only; the robot model's MJCF is read as text (body_fk.py).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from pingpong import config
from pingpong.deploy.pelvis_height import FEET, FLAT_DEG, LegFK

SOLES_TOL = 0.010  # m: the soles may differ this much in height. The real robot standing on both feet shows 4 mm (p95 7, its logs of
# 2026-11): its encoders, its IMU, the floor. A foot really 10 mm up costs 5 mm of height, and nothing in heading, forward or sideways


def leg_joints(fk):
    """The joints between the pelvis and the two feet."""
    return [j for f in FEET for j in fk.joints(f)]


def level(gravity_b):
    """The rotation from the pelvis axes to level axes with the pelvis's own heading, from the gravity direction in the pelvis axes."""
    u = -np.asarray(gravity_b, float)
    u /= np.linalg.norm(u)
    x = np.array([1.0, 0.0, 0.0]) - u[0] * u
    x /= np.linalg.norm(x)
    return np.array([x, np.cross(u, x), u])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class ToeStand:
    def __init__(self, mjcf=None):
        self.fk = LegFK(mjcf)
        self.legs = leg_joints(self.fk)
        T = config.table()["table"]
        self.near_edge_x = float(T["near_edge_x"])
        self.ends, self.radii, self.tip = {}, {}, {}  # per foot, in its own axes: the sole capsules' ends, their radii, the toe's middle
        for f in FEET:
            self.ends[f] = np.array([p for a, b, _ in self.fk.soles[f] for p in (a, b)])
            self.radii[f] = np.array([r for _, _, r in self.fk.soles[f] for _ in (0, 1)])
            self.tip[f] = self.ends[f][np.argmax(self.ends[f][:, 0])]

    def pelvis(self, legs, gravity_b, toes, centre=0.0):
        """The pelvis in the table frame from the leg angles {joint: rad} and the gravity direction in the pelvis axes. toes: m from the
        table's near edge back to the line the toe tips touch; centre: m, how far left of the table's centre line the feet's middle is.
        -> pos, R; flat: both soles level and at one height (else they are not both on the floor and the pose means nothing); tilt (the
        soles', deg), dz (m between the soles' heights), foot_turn (deg, the feet's mean direction left of the table's: 0 for straight
        feet), apart (m between the toes), rel (left foot seen from the right one: constant while neither foot moves)."""
        L = level(gravity_b)
        P, tip, yaw, tilt, low, pose = {}, {}, [], [], [], {}
        for f in FEET:
            p, R = self.fk.foot_pose(f, legs)
            p, R = L @ p, L @ R
            pose[f] = (p, R)
            P[f] = p + self.ends[f] @ R.T
            tip[f] = p + R @ self.tip[f]
            yaw.append(np.arctan2(R[1, 0], R[0, 0]))
            tilt.append(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))
            low.append((P[f][:, 2] - self.radii[f]).min())
        l, r = FEET

        def front(f, a):  # how far forward the foot reaches when the pelvis's heading is a, and the point that does
            d = P[f] @ np.array([np.cos(a), -np.sin(a), 0.0]) + self.radii[f]
            i = int(np.argmax(d))
            return d[i], P[f][i]

        # the heading at which both toes reach the line: Newton from "the feet point at the table"
        a = -float(np.mean(yaw))
        for _ in range(20):
            (sl, cl), (sr, cr) = front(l, a), front(r, a)
            D = cl - cr
            slope = -np.sin(a) * D[0] - np.cos(a) * D[1]
            if abs(slope) < 0.03:  # the feet one behind the other: no line across both toes tells a heading
                raise ValueError(f"the feet are only {abs(slope) * 100:.0f} cm apart sideways")
            step = float(np.clip((sl - sr) / slope, -0.3, 0.3))
            a -= step
            if abs(step) < 1e-10:
                break
        Rz = rot_z(a)
        R = Rz @ L
        mid = Rz @ (0.5 * (tip[l] + tip[r]))
        pos = np.array([self.near_edge_x - toes - front(l, a)[0], centre - mid[1], -float(np.mean(low))])
        rel = pose[r][1].T @ (pose[l][0] - pose[r][0])
        return SimpleNamespace(pos=pos, R=R, flat=bool(abs(low[0] - low[1]) <= SOLES_TOL and max(tilt) <= FLAT_DEG), tilt=tuple(map(float, tilt)),
                               dz=float(low[0] - low[1]), foot_turn=float(np.degrees(np.mean(yaw) + a)),
                               apart=float(abs((Rz @ (tip[l] - tip[r]))[1])), rel=rel)
