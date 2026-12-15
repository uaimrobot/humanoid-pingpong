"""OptiTrack's frame -> the table frame, and the pelvis rigid body -> the pelvis pose the policy reads.

The table frame (docs / configs/hardware/table.yaml): origin on the floor at HOME, on the table's centre line, `near_edge_x` (0.45 m)
behind the table's near edge; x along the table toward the opponent, y to the robot's left (as it faces the table), z up with
z = 0 the floor. The planner, the estimator and the policy all work in it.

From markers on the table top, in OptiTrack's own (z-up) coordinates, recorded once per session:
    near_left, near_right   the two corners of the near edge, as seen from the robot's side of the table (left / right of the robot)
    far_left / far_right    (optional) a far corner, on either side: checks the table's length and refines the direction of x
    The markers sit on the surface (or `marker_height` above it, the marker's own radius or its mount): the table-top height is
    the mean marker z minus `marker_height`.
OptiTrack's floor must be the plane z = 0 through its origin (Motive: set the ground plane with the calibration square; stream z-up). `up` can be given if it
is not (a measured floor normal), and then the heights are measured along it.

    frame = TableFrame.from_markers(near_left, near_right, far_left=None, near_edge_x=0.45, marker_height=0.0)
    frame.report(table_cfg)                 # how the measured table differs from configs/hardware/table.yaml
    p_table = frame.point(p_optitrack)      # a ball marker
    pos, R = frame.pose(p_rb, q_rb_xyzw, pivot_offset=..., body_rotation=...)   # the pelvis in the table frame
"""

from __future__ import annotations

import numpy as np


def quat_xyzw_to_mat(q):
    x, y, z, w = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat_xyzw(R):
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[i], q[j], q[k] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return np.array([q[0], q[1], q[2], (R[k, j] - R[j, k]) / s])


class TableFrame:
    def __init__(self, origin, R, table_height=None, width=None, length=None, ref_markers=None, pelvis_rotation=None, pelvis_pivot=None,
                 torso_rotation=None, torso_pivot=None):
        """origin: HOME in OptiTrack coordinates (on the floor). R: columns are the table axes (x, y, z) in OptiTrack coordinates.
        ref_markers: where the table's markers were at calibration, in the table frame (a table rigid body: perception watches them).
        pelvis_rotation: the pelvis rigid body's frame -> the pelvis frame (pose()'s body_rotation), measured by calibration with the
        robot facing the table (calibration.pelvis_heading); None: the rigid body's axes are the pelvis's.
        pelvis_pivot: the pelvis origin as seen from the rigid body's pivot, in the PELVIS axes (x forward, y left, z up), m - from the
        legs' forward kinematics (run_pingpong.py logs it; run_perception.py --pelvis-pivot); None: Motive's pivot is at the pelvis origin.
        torso_rotation, torso_pivot: the same for a TORSO rigid body (2026-12-11; its frame -> torso_link's, and torso_link's origin
        from the rigid body's pivot in torso_link's axes), from scripts/deploy/torso_calibration.py; None: identity / no offset."""
        self.origin = np.asarray(origin, float)
        self.R = np.asarray(R, float)  # table <- columns: p_opti = origin + R @ p_table
        self.table_height, self.width, self.length = table_height, width, length
        self.ref_markers = None if ref_markers is None else np.asarray(ref_markers, float).reshape(-1, 3)
        self.pelvis_rotation = None if pelvis_rotation is None else np.asarray(pelvis_rotation, float).reshape(3, 3)
        self.pelvis_pivot = None if pelvis_pivot is None else np.asarray(pelvis_pivot, float).reshape(3)
        self.torso_rotation = None if torso_rotation is None else np.asarray(torso_rotation, float).reshape(3, 3)
        self.torso_pivot = None if torso_pivot is None else np.asarray(torso_pivot, float).reshape(3)

    # ---- building it ------------------------------------------------------------------------------------------------------
    @classmethod
    def from_markers(cls, near_left, near_right, far_left=None, near_edge_x=0.45, marker_height=0.0, up=(0.0, 0.0, 1.0), far_right=None):
        nl, nr = np.asarray(near_left, float), np.asarray(near_right, float)
        up = np.asarray(up, float) / np.linalg.norm(up)
        y = nl - nr
        y = y - (y @ up) * up  # horizontal
        width = float(np.linalg.norm(y))
        y /= width
        x = np.cross(y, up)  # y x z = x for a right-handed frame
        length = None
        if far_left is not None or far_right is not None:  # refine: the long edge (near-left to far-left, or near-right to far-right) is x
            d = (np.asarray(far_left, float) - nl) if far_left is not None else (np.asarray(far_right, float) - nr)
            d = d - (d @ up) * up
            length = float(np.linalg.norm(d))
            x = d / length
            y = np.cross(up, x)  # keep it orthonormal: y = z x x
        mid = 0.5 * (nl + nr)
        height = float(0.5 * (nl + nr) @ up - marker_height)
        home = mid - near_edge_x * x
        home = home - (home @ up) * up  # on the floor: the up coordinate of OptiTrack's origin is the floor (z = 0)
        return cls(home, np.stack([x, y, up], 1), table_height=height, width=width, length=length)

    # ---- using it ---------------------------------------------------------------------------------------------------------
    def point(self, p_opti):
        """Points (3,) or (n, 3) in OptiTrack coordinates -> the table frame."""
        return (np.asarray(p_opti, float) - self.origin) @ self.R

    def vector(self, v_opti):
        return np.asarray(v_opti, float) @ self.R

    def pose(self, p_rb, q_rb_xyzw, pivot_offset=(0.0, 0.0, 0.0), body_rotation=None):
        """A rigid body's pose (position, quaternion x y z w, OptiTrack coordinates) -> (position, rotation matrix) in the table frame.
        pivot_offset: the pelvis origin in the rigid body's own frame (zero when Motive's pivot is set at it); body_rotation: the
        constant rotation from the rigid body's frame to the pelvis frame (identity when the body is created with the pelvis axes)."""
        Rrb = quat_xyzw_to_mat(q_rb_xyzw)
        pos = np.asarray(p_rb, float) + Rrb @ np.asarray(pivot_offset, float)
        Rp = Rrb if body_rotation is None else Rrb @ np.asarray(body_rotation, float)
        return self.point(pos), self.R.T @ Rp

    def pelvis_mount(self):
        """pose()'s pivot_offset and body_rotation for the pelvis rigid body, from the calibration ({} when there is none)."""
        m = {}
        if self.pelvis_rotation is not None:
            m["body_rotation"] = self.pelvis_rotation
        if self.pelvis_pivot is not None:  # pelvis axes -> the rigid body's: the pelvis frame is the rigid body's turned by body_rotation
            m["pivot_offset"] = (np.eye(3) if self.pelvis_rotation is None else self.pelvis_rotation) @ self.pelvis_pivot
        return m

    def torso_mount(self):
        """pose()'s pivot_offset and body_rotation for the torso rigid body (-> torso_link), from the calibration ({} when none)."""
        m = {}
        if self.torso_rotation is not None:
            m["body_rotation"] = self.torso_rotation
        if self.torso_pivot is not None:
            m["pivot_offset"] = (np.eye(3) if self.torso_rotation is None else self.torso_rotation) @ self.torso_pivot
        return m

    # ---- checking it ------------------------------------------------------------------------------------------------------
    def report(self, table_cfg):
        """The measured table against configs/hardware/table.yaml (config.table()["table"]): {name: (measured, configured)} and the
        list of what is off by more than its tolerance."""
        t = table_cfg
        rows = {"height": (self.table_height, t["height"]), "width": (self.width, t["width"])}
        tol = {"height": 0.01, "width": 0.01, "length": 0.01}
        if self.length is not None:
            rows["length"] = (self.length, t["length"])
        bad = [k for k, (m, c) in rows.items() if m is not None and abs(m - c) > tol[k]]
        return rows, bad

    def describe(self):
        x = self.R[:, 0]
        yaw = np.degrees(np.arctan2(x[1], x[0]))
        return (f"home at ({self.origin[0]:+.3f}, {self.origin[1]:+.3f}, {self.origin[2]:+.3f}) in OptiTrack, table x axis at "
                f"{yaw:+.2f} deg from OptiTrack's x, table top {self.table_height:.3f} m, width {self.width:.3f} m"
                + (f", length {self.length:.3f} m" if self.length else ""))

    def as_dict(self):
        d = dict(origin=self.origin.tolist(), R=self.R.tolist(), table_height=self.table_height, width=self.width, length=self.length)
        if self.ref_markers is not None:
            d["ref_markers"] = self.ref_markers.tolist()
        if self.pelvis_rotation is not None:
            d["pelvis_rotation"] = self.pelvis_rotation.tolist()
        if self.pelvis_pivot is not None:
            d["pelvis_pivot"] = self.pelvis_pivot.tolist()
        if self.torso_rotation is not None:
            d["torso_rotation"] = self.torso_rotation.tolist()
        if self.torso_pivot is not None:
            d["torso_pivot"] = self.torso_pivot.tolist()
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(d["origin"], d["R"], d.get("table_height"), d.get("width"), d.get("length"), d.get("ref_markers"),
                   d.get("pelvis_rotation"), d.get("pelvis_pivot"), d.get("torso_rotation"), d.get("torso_pivot"))

    def match_ref_markers(self, markers_opti, max_match=0.05):
        """The table's markers seen now, matched to their calibrated places: {reference index: position in the table frame} (each
        marker to the nearest reference within max_match m). Empty without references."""
        if self.ref_markers is None or markers_opti is None or len(markers_opti) == 0:
            return {}
        P = self.point(markers_opti).reshape(-1, 3)
        d = np.linalg.norm(P[:, None, :] - self.ref_markers[None, :, :], axis=2)
        return {int(d[i].argmin()): P[i] for i in range(len(P)) if d[i].min() < max_match}
