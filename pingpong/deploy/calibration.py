"""Finding the table in a recording of the mocap stream: the markers on the table's corners -> TableFrame.

Markers sit on (at least) the near-left corner, the near-right corner and one far corner of the table top (on the surface, or
`marker_height` above it), at one height; more markers (all four corners, the middle of each side on the side faces, ...) are fine: the corners are
found among them by the table's size (table.yaml); the robot stands at home behind the near edge; the stream is recorded for a few seconds. Two setups:
    table rigid body (recommended)  Motive tracks the table's markers as one rigid body; the relay sends them apart from the unlabeled
                                    markers, so they are never taken for the ball and may stay on during play (perception then watches
                                    the table: TableFrame.table_offset).
    plain markers                   the corner markers are unlabeled; calibration finds them as the markers that stay put at one height;
                                    take them off afterwards.
The two corner markers nearest to the pelvis are the near edge; which one is the left follows from the direction to the far corner.
"""

from __future__ import annotations

import numpy as np

from pingpong.deploy.table_frame import TableFrame


def find_static_markers(frames, min_share=0.8, cell=0.03, z_range=(0.4, 1.2), max_spread=0.004, source="markers"):
    """Markers present in at least `min_share` of the frames at (nearly) the same place: [(position, share, spread)]. Positions are
    grouped in `cell` m cells (neighbouring cells merged); spread = the largest standard deviation over axes [m]. source: "markers" (the
    unlabeled ones) or "table_markers" (the table rigid body's)."""
    pts = [m for f in frames for m in (getattr(f, source) if getattr(f, source) is not None else []) if z_range[0] <= m[2] <= z_range[1]]
    if not pts or not frames:
        return []
    pts = np.array(pts)
    keys = np.floor(pts / cell).astype(int)
    from collections import defaultdict

    groups = defaultdict(list)
    for p, k in zip(pts, map(tuple, keys)):
        groups[k].append(p)
    # merge neighbouring cells
    seen, clusters = set(), []
    for k in list(groups):
        if k in seen:
            continue
        stack, members = [k], []
        while stack:
            c = stack.pop()
            if c in seen or c not in groups:
                continue
            seen.add(c)
            members += groups[c]
            stack += [(c[0] + i, c[1] + j, c[2] + l) for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)]
        clusters.append(np.array(members))
    out = []
    for c in clusters:
        share = len(c) / len(frames)
        if share >= min_share and c.std(0).max() <= max_spread:
            out.append((c.mean(0), min(share, 1.0), float(c.std(0).max())))
    return out


def find_corners(P, length, width, up=(0.0, 0.0, 1.0), tol=0.04, tol_h=0.02):
    """The table top's corners among candidate markers P (n, 3), whatever else is there (markers in the middle of the edges or the top, a
    stand): the 4 at one height (tol_h) that form the table's rectangle (length x width: sides and diagonals within tol), else 3 that form
    two of its edges at a right angle. Returns the corners (k, 3), k = 4 or 3; raises ValueError when none fit."""
    from itertools import combinations

    P = np.asarray(P, float).reshape(-1, 3)
    up = np.asarray(up, float) / np.linalg.norm(up)
    H = lambda v: v - np.outer(v @ up, up) if np.ndim(v) == 2 else v - (v @ up) * up  # noqa: E731
    diag = float(np.hypot(length, width))
    best = None
    for idx in combinations(range(len(P)), 4):
        Q = P[list(idx)]
        h = Q @ up
        if h.max() - h.min() > tol_h:
            continue
        c = Q.mean(0)
        e1 = H(Q[0] - c)
        e1 /= max(np.linalg.norm(e1), 1e-9)
        e2 = np.cross(up, e1)
        D = H(Q - c)
        O = Q[np.argsort(np.arctan2(D @ e2, D @ e1))]  # around the centre
        sd = [np.linalg.norm(H(O[(i + 1) % 4] - O[i])) for i in range(4)]
        e = min(max(abs(sd[0] - length), abs(sd[2] - length), abs(sd[1] - width), abs(sd[3] - width)),
                max(abs(sd[0] - width), abs(sd[2] - width), abs(sd[1] - length), abs(sd[3] - length)))
        dg = [np.linalg.norm(H(O[2] - O[0])), np.linalg.norm(H(O[3] - O[1]))]
        score = max(e, abs(dg[0] - diag), abs(dg[1] - diag))
        if score < tol and (best is None or score < best[0]):
            best = (score, O)
    if best is not None:
        return best[1]
    for idx in combinations(range(len(P)), 3):
        Q = P[list(idx)]
        h = Q @ up
        if h.max() - h.min() > tol_h:
            continue
        for v in range(3):
            a, b = [Q[i] for i in range(3) if i != v]
            ea, eb = H(a - Q[v]), H(b - Q[v])
            la, lb = np.linalg.norm(ea), np.linalg.norm(eb)
            e = min(max(abs(la - length), abs(lb - width)), max(abs(la - width), abs(lb - length)))
            off = abs(ea @ eb) / max(la, lb)  # how far the shorter edge is from square, at the far end of the longer one [m]
            score = max(e, off)
            if score < tol and (best is None or score < best[0]):
                best = (score, Q)
    if best is not None:
        return best[1]
    raise ValueError(f"no {length:.3f} x {width:.3f} m rectangle (or two of its edges) at one height among the {len(P)} candidate markers: "
                     + "; ".join(f"({q[0]:+.2f}, {q[1]:+.2f}, {q[2]:.2f})" for q in P)
                     + " - are the corner markers on, and is table.yaml's table this table?")


def seen_markers(frames, source, table_height):
    """What the markers looked like, for a failed calibration: each one's mean position and spread, and what is likely wrong."""
    raw = [m for f in frames for m in (getattr(f, source) if getattr(f, source) is not None else [])]
    if raw and np.median(np.abs(np.asarray(raw, float))) > 50:
        q = np.median(np.asarray(raw, float), axis=0)
        return (f". The {source.replace('_', ' ')} are thousands of units away (median ({q[0]:.0f}, {q[1]:.0f}, {q[2]:.0f})): the stream is in "
                "millimetres - set Motive's streaming units to metres")
    groups = find_static_markers(frames, source=source, min_share=0.3, z_range=(-1e9, 1e9), max_spread=1e9, cell=0.05)
    if not groups:
        return f". No {source.replace('_', ' ')} at all in the {len(frames)} frames."
    P = np.array([g[0] for g in groups])
    sp = np.array([g[2] for g in groups])
    rows = "\n".join(f"    ({p[0]:+9.3f}, {p[1]:+9.3f}, {p[2]:+9.3f})  moves {s_ * 1000:6.1f} mm" for p, s_ in zip(P, sp))
    z = P[:, 2]
    if z.max() - z.min() > 0.3 and np.ptp(P[:, 1]) < 0.3:
        hint = ("their heights (z) differ by metres while one horizontal axis is flat: the up axis is wrong - Motive streams Z-up? "
                "run the relay with --up z (or set Motive's streaming Up Axis to Y)")
    elif np.all(np.abs(z - table_height) > 0.3) and z.max() - z.min() < 0.05:
        hint = (f"they are level but at {np.median(z):+.3f} m, not ~{table_height:.2f} m: the floor is not at height 0 - set the ground "
                "plane in Motive (calibration square on the floor)")
    elif sp.max() > 0.004:
        hint = "some move more than 4 mm: are they on the table, and is the table still?"
    else:
        hint = "check that they are the table's markers, at table height"
    return (f".\nThe {source.replace('_', ' ')} received ({len(P)}; x, y, z in metres as perception gets them, z up; the table top "
            f"should be at z ~ {table_height:.2f}):\n{rows}\n  likely: {hint}")


MAX_PELVIS_TILT = 20.0  # deg: a pelvis rigid body whose up axis is farther from vertical has axes a heading correction cannot fix


def _axis_turns():
    """The 24 rotations that map the axes onto each other (signed permutation matrices with determinant +1)."""
    from itertools import permutations, product

    out = []
    for perm in permutations(range(3)):
        for signs in product((1.0, -1.0), repeat=3):
            P = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                P[j, i] = sg
            if np.linalg.det(P) > 0:
                out.append(P)
    return out


def pelvis_heading(frames, frame):
    """The correction for the pelvis rigid body's axes, measured while the robot stands at home FACING THE TABLE, upright:
    (rotation (3, 3) for TableFrame.pelvis_rotation, heading deg, spread deg, tilt deg, axis turn deg). Motive gives a new rigid body
    its world's axes, whichever way the robot faced, and an edited one may come out with its axes swapped or upside down: first the
    whole-axis turn (a multiple of 90 deg) that brings the rigid body's up axis nearest to vertical, then the turn about that axis that
    makes the heading 0. The robot's own tilt is kept. A rigid body still more than 20 deg from vertical after the axis turn is refused
    (ValueError: the robot is not upright, or the rigid body is not fixed to the pelvis)."""
    from pingpong.deploy.table_frame import quat_xyzw_to_mat

    Rs = [frame.R.T @ quat_xyzw_to_mat(f.pelvis_quat) for f in frames if f.pelvis_quat is not None]
    if not Rs:
        raise ValueError("no pelvis rotation in the recording")
    U, _, Vt = np.linalg.svd(np.mean(Rs, axis=0))  # the mean rotation
    Rm = U @ np.diag([1.0, 1.0, np.linalg.det(U @ Vt)]) @ Vt
    raw_tilt = float(np.degrees(np.arccos(np.clip(Rm[2, 2], -1.0, 1.0))))
    P = max(_axis_turns(), key=lambda P: (Rm @ P)[2, 2])  # the axis turn that puts the rigid body's up axis nearest to vertical
    turn = float(np.degrees(np.arccos(np.clip((np.trace(P) - 1.0) / 2.0, -1.0, 1.0))))
    tilt = float(np.degrees(np.arccos(np.clip((Rm @ P)[2, 2], -1.0, 1.0))))
    if tilt > MAX_PELVIS_TILT:
        raise ValueError(f"the pelvis rigid body's up axis is {raw_tilt:.0f} deg from vertical, and still {tilt:.0f} deg after the "
                         "nearest whole-axis turn: is the robot standing upright, and the rigid body fixed to the pelvis? (or set its "
                         "orientation in Motive)")
    psi = np.array([np.arctan2((R @ P)[1, 0], (R @ P)[0, 0]) for R in Rs])
    mean = float(np.arctan2(np.sin(psi).mean(), np.cos(psi).mean()))
    spread = float(np.degrees(np.std(np.angle(np.exp(1j * (psi - mean))))))
    c, s_ = np.cos(-mean), np.sin(-mean)
    return P @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]]), float(np.degrees(mean)), spread, tilt, turn



MAX_LIVE_TURN = 15.0  # deg: the largest heading correction applied while the robot is under the policy (larger: recalibrate standing still)
MAX_LIVE_SPREAD = 1.0  # deg: the robot's heading may not wander more than this during a live measurement


def heading_correction(frames, frame, max_deg=MAX_LIVE_TURN):
    """A live re-measurement of the pelvis heading, the robot standing at home FACING THE TABLE (under the policy): the turn delta (deg)
    about the pelvis's up axis that takes the current correction (frame.pelvis_rotation, None = Motive's axes) to the measured one:
    new = current @ Rz(delta). Returns (new rotation, delta deg, spread deg). ValueError when the robot moved during the measurement,
    when the rigid body's axes changed by more than a turn about its up axis (recalibrate), or when |delta| > max_deg."""
    B_new, _, spread, _, _ = pelvis_heading(frames, frame)
    if spread > MAX_LIVE_SPREAD:
        raise ValueError(f"the robot's heading wandered {spread:.1f} deg during the measurement: let it stand still and try again")
    B_old = np.eye(3) if frame.pelvis_rotation is None else frame.pelvis_rotation
    M = B_old.T @ B_new
    if M[2, 2] < np.cos(np.radians(2.0)):
        raise ValueError("the rigid body's axes changed by more than a heading turn (edited in Motive?): stop and run `calibrate "
                         "--recalibrate-pelvis` with the robot standing still")
    delta = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    if abs(delta) > max_deg:
        raise ValueError(f"the correction would turn the heading the policy sees by {delta:+.1f} deg, more than {max_deg:.0f} deg at once: is "
                         "the robot facing the table squarely? (a larger correction: stop and run `calibrate --recalibrate-pelvis`)")
    return B_new, delta, spread


def turned(B, deg):
    """The heading correction B turned by deg about the pelvis's up axis (B @ Rz(deg)): a live correction applied gradually."""
    c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return (np.eye(3) if B is None else B) @ np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


BESIDE = 0.2  # m: a robot this far in front of the table's end line stands beside the table, not behind it


def robots_end(P, robot, length, width, up):
    """The corners P (3 or 4) of the robot's own SHORT side, and the others. Never a long side: a robot standing beside the table is
    refused (the two corners nearest to it would be a long side's, and the whole table would be turned by 90 deg: the lab, 2026-12-15)."""
    flat = lambda v: v - np.multiply.outer(v @ up, up)  # noqa: E731
    P = np.asarray(P, float)
    if len(P) == 3:  # the corner opposite to the one with the right angle is missing: complete the rectangle
        v = int(np.argmin([abs(flat(P[(i + 1) % 3] - P[i]) @ flat(P[(i + 2) % 3] - P[i])) for i in range(3)]))
        P = np.vstack([P, P[(v + 1) % 3] + P[(v + 2) % 3] - P[v]])
    # its short sides: the corner one table width away from the first one, and the two others
    d = np.linalg.norm(flat(P[1:] - P[0]), axis=1)
    k = 1 + int(np.argmin(np.abs(d - width)))
    A, B = P[[0, k]], P[[i for i in (1, 2, 3) if i != k]]
    if np.linalg.norm(flat(A.mean(0) - robot)) > np.linalg.norm(flat(B.mean(0) - robot)):
        A, B = B, A
    along = flat(A.mean(0) - B.mean(0))
    along /= np.linalg.norm(along)
    behind = float((robot - A.mean(0)) @ along)  # m behind the end line (> 0: where it plays)
    if behind < -BESIDE:
        raise ValueError(f"the robot stands BESIDE the table's long side, {-behind:.2f} m in front of the nearer end line: put it behind a SHORT side "
                         f"(the {width:g} m one), about 0.45 m back from the middle, facing the table")
    return A, B


def calibrate(frames, marker_height=0.0, near_edge_x=0.45, up=(0.0, 0.0, 1.0), table=None, pelvis_heading_zero=False):
    """TableFrame from recorded MocapFrames (with the pelvis visible): from the table rigid body's markers when the frames carry them,
    else from the static unlabeled markers. The corners are found among them by the table's size (table: config.table()["table"]);
    extra markers (on the edges, in the middle) are fine and, with a rigid body, all are watched during play. Raises ValueError."""
    from pingpong import config

    T = table or config.table()["table"]
    rigid = sum(f.table_markers is not None and len(f.table_markers) >= 3 for f in frames) >= 0.5 * max(len(frames), 1)
    stat = find_static_markers(frames, source="table_markers" if rigid else "markers", min_share=0.5 if rigid else 0.8)
    pel = [f.pelvis_pos for f in frames if f.pelvis_pos is not None]
    if len(pel) < 0.5 * len(frames):
        raise ValueError("the pelvis rigid body is missing in most frames: the robot must stand at home, tracked, to tell the near edge from the far")
    if len(stat) < 3:
        raise ValueError(f"found {len(stat)} {'table rigid body' if rigid else 'static'} markers at table height; the corners need 3 or 4"
                         + ("" if rigid else " (or make the table's markers a rigid body named 'table' in Motive)")
                         + seen_markers(frames, "table_markers" if rigid else "markers", T["height"]))
    allP = np.array([q[0] for q in stat])
    P = find_corners(allP, T["length"], T["width"], up=up)
    pelvis = np.mean(pel, axis=0)
    up = np.asarray(up, float) / np.linalg.norm(up)
    horiz = lambda v: v - (v @ up) * up  # noqa: E731
    near, far = robots_end(P, pelvis, T["length"], T["width"], up)
    edge = horiz(near[1] - near[0])
    edge /= np.linalg.norm(edge)
    mid = near.mean(0)
    xdir = horiz(far[0] - mid)
    xdir -= (xdir @ edge) * edge  # perpendicular to the near edge, pointing at the table
    xdir /= np.linalg.norm(xdir)
    left = np.cross(up, xdir)
    nl, nr = (near[0], near[1]) if (near[0] - near[1]) @ left > 0 else (near[1], near[0])
    far_left = next((f for f in far if (f - mid) @ left > 0), None)
    far_right = next((f for f in far if (f - mid) @ left <= 0), None)
    frame = TableFrame.from_markers(nl, nr, far_left=far_left, near_edge_x=near_edge_x, marker_height=marker_height, up=up,
                                    far_right=None if far_left is not None else far_right)
    if rigid:  # remember where ALL the table's markers were: perception compares every frame against them
        frame.ref_markers = frame.point(allP)
    if pelvis_heading_zero:  # the robot faces the table: its heading is 0 by definition
        (frame.pelvis_rotation, frame.pelvis_heading_deg, frame.pelvis_heading_spread, frame.pelvis_tilt,
         frame.pelvis_axis_turn) = pelvis_heading(frames, frame)
    return frame
