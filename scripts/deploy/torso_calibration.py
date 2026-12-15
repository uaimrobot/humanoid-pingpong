"""The torso rigid body's mount (Motive's rigid body -> torso_link), from a pose record taken with BOTH rigid bodies tracked (2026-12-11).

Why: a torso / head rigid body is seen far more often than the pelvis's (the table hides the pelvis), and the player turns it into the
pelvis pose with the waist angles (pingpong/deploy/torso_pose.py). For that the torso pose must be torso_link's, but Motive's rigid
body has its own axes and pivot. While the pelvis rigid body is still on the robot, every frame that sees both gives the mount directly:

    torso_link = pelvis (measured, its calibrated mount) @ F(waist angles at that instant)      (the model's waist kinematics)
    X          = sent torso pose^-1 @ torso_link                                                (constant: the mount still missing)

X is averaged over the frames where the waist is slow (its angles' timing does not matter there); the new mount is the old one with X
added. Then every frame is checked: the pelvis made from the torso with the new mount against the measured pelvis, by waist speed. A
heading error that grows with the waist's yaw rate is a timing offset between the mocap's capture stamps and the joint angles: it is
fitted (ms) and the RuntimeConfig.torso_q_age that removes it is given.

Record (on the robot): run the player with the pelvis as its pose (pose_body pelvis, as today) and pose_record = <file>, perception
streaming BOTH rigid bodies (natnet_relay.py --torso <name>), the robot where the pelvis markers are seen (away from the table): some
seconds still in the ready pose, then shadow swings (script_plans) - the waist must turn for the timing check. Then:

    $PY scripts/deploy/torso_calibration.py <record>.json [...] --frame calibration/table_frame.json            # report only
    $PY scripts/deploy/torso_calibration.py <record>.json --frame calibration/table_frame.json --write          # + save the mount

The pelvis rigid body's own calibration errors (its heading measured facing the table, its pivot) pass into the torso mount: the torso
is exactly as good as the pelvis it was calibrated against. Simulation check: scripts/deploy/sim_runtime.py --stream both --pose_record.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists())
sys.path.insert(0, str(ROOT))
from pingpong.deploy.table_frame import quat_xyzw_to_mat  # noqa: E402
from pingpong.deploy.torso_pose import TORSO_BODY  # noqa: E402
from pingpong.deploy.body_fk import BodyFK  # noqa: E402

SPEED_BINS = (0.0, 0.3, 1.0, 3.0, np.inf)  # rad/s of the waist (its fastest joint)


def yaw_of(R):
    return np.arctan2(R[..., 1, 0], R[..., 0, 0])


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_angle(R):
    return np.degrees(np.arccos(np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)))


def mean_rotation(Rs):
    """The rotation nearest (chordal) to the mean of the matrices."""
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


def load(paths_):
    rows, waist, q_age = [], None, set()
    for p in paths_:
        d = json.load(open(p))
        if waist is None:
            waist = d["waist"]
        elif d["waist"] != waist:
            raise ValueError(f"{p}: waist joints {d['waist']} vs {waist}")
        q_age.add(float(d.get("torso_q_age", 0.0)))
        rs = [r for r in d["rows"] if r[11] is not None]  # with the pelvis
        rows.append(np.array(rs, float).reshape(-1, 18) if rs else np.zeros((0, 18)))
        print(f"{p}: {len(d['rows'])} torso frames, {len(rs)} with the pelvis too (pose_body {d.get('pose_body')}, torso_q_age "
              f"{1000 * float(d.get('torso_q_age', 0.0)):g} ms)")
    if len(q_age) > 1:
        raise ValueError(f"the records were taken with different torso_q_age {sorted(q_age)}: calibrate them apart")
    return rows, waist, q_age.pop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", help="the player's pose records (RuntimeConfig.pose_record)")
    ap.add_argument("--frame", default=None, help="the calibration file perception used (its torso mount, if any, is the old mount); "
                    "without it the old mount is none (the rigid body's own axes and pivot)")
    ap.add_argument("--write", action="store_true", help="save the new mount (torso_rotation, torso_pivot) into --frame")
    ap.add_argument("--mount_out", default=None, help="also write the new mount alone to this json (sim_runtime.py --torso_mount)")
    ap.add_argument("--slow", type=float, default=0.3, help="rad/s: frames with every waist joint slower than this fit the mount")
    ap.add_argument("--min_frames", type=int, default=50)
    a = ap.parse_args()
    if a.write and not a.frame:
        ap.error("--write needs --frame")

    rows, waist, q_age = load(a.records)
    fk = BodyFK([TORSO_BODY])
    if fk.joints(TORSO_BODY) != list(waist):
        raise ValueError(f"the record's waist joints {waist} are not the model's {fk.joints(TORSO_BODY)}")
    # per record: time order, waist speed by difference (gaps > 0.1 s: no speed)
    T, W, Wd, Ps, Rs, Pp, Rp = [], [], [], [], [], [], []
    for r in rows:
        if not len(r):
            continue
        r = r[np.argsort(r[:, 0])]
        t, w = r[:, 0], r[:, 1:4]
        dt = np.diff(t)
        wd = np.full_like(w, np.nan)
        ok = (dt > 1e-4) & (dt < 0.1)
        g = np.zeros_like(w)
        g[1:][ok] = (w[1:][ok] - w[:-1][ok]) / dt[ok][:, None]
        wd[1:][ok] = g[1:][ok]
        wd[0] = wd[1] if len(wd) > 1 else np.nan
        T.append(t), W.append(w), Wd.append(wd)
        Ps.append(r[:, 4:7]), Rs.append(np.array([quat_xyzw_to_mat(q) for q in r[:, 7:11]]))
        Pp.append(r[:, 11:14]), Rp.append(np.array([quat_xyzw_to_mat(q) for q in r[:, 14:18]]))
    if not T:
        sys.exit("no frame has both rigid bodies: was the pelvis tracked (natnet_relay.py --pelvis) while recording?")
    t, w, wd = np.concatenate(T), np.concatenate(W), np.concatenate(Wd)
    ps, Rs_, pp, Rp_ = np.concatenate(Ps), np.concatenate(Rs), np.concatenate(Pp), np.concatenate(Rp)
    n = len(t)
    F = [fk.pose(TORSO_BODY, dict(zip(waist, wi))) for wi in w]
    pf, Rf = np.array([f[0] for f in F]), np.array([f[1] for f in F])
    # torso_link from the pelvis, and X = sent^-1 @ torso_link per frame
    Rtl = Rp_ @ Rf
    ptl = pp + np.einsum("nij,nj->ni", Rp_, pf)
    RX = np.einsum("nji,njk->nik", Rs_, Rtl)
    pX = np.einsum("nji,nj->ni", Rs_, ptl - ps)
    speed = np.nanmax(np.abs(wd), axis=1)
    slow = np.isfinite(speed) & (speed < a.slow)
    print(f"\n{n} frames with both rigid bodies; waist speed (fastest joint) p50 / p90 / max {np.nanpercentile(speed, 50):.2f} / "
          f"{np.nanpercentile(speed, 90):.2f} / {np.nanmax(speed):.2f} rad/s; {slow.sum()} slow (< {a.slow:g} rad/s) fit the mount")
    if slow.sum() < a.min_frames:
        sys.exit(f"too few slow frames ({slow.sum()} < {a.min_frames}): record a few seconds with the robot still")
    # robust mean over the slow frames: a first mean, then the frames within 3 robust sd (and 1 deg / 5 mm at least) of it
    sel = slow.copy()
    for _ in range(2):
        R0, p0 = mean_rotation(RX[sel]), np.median(pX[sel], axis=0)
        ang = rot_angle(np.einsum("ji,njk->nik", R0, RX))
        dist = np.linalg.norm(pX - p0, axis=1)
        mad_a = 1.4826 * np.median(ang[slow]) + 1e-9
        mad_d = 1.4826 * np.median(dist[slow]) + 1e-9
        sel = slow & (ang < max(3 * mad_a, 1.0)) & (dist < max(3 * mad_d, 0.005))
    RX0, pX0 = mean_rotation(RX[sel]), pX[sel].mean(axis=0)
    print(f"  the frames' own mounts around their mean: rotation p50 / p95 {np.percentile(ang[sel], 50):.2f} / "
          f"{np.percentile(ang[sel], 95):.2f} deg, offset p50 / p95 {1000 * np.percentile(dist[sel], 50):.1f} / "
          f"{1000 * np.percentile(dist[sel], 95):.1f} mm ({sel.sum()} kept of {slow.sum()} slow)")

    # the old mount (what perception applied: rotation B, pivot offset o in the rigid body's axes) and the new one
    fr = json.load(open(a.frame)) if a.frame else {}
    B = np.eye(3) if fr.get("torso_rotation") is None else np.asarray(fr["torso_rotation"], float)
    o = np.zeros(3) if fr.get("torso_pivot") is None else B @ np.asarray(fr["torso_pivot"], float)
    B_new = B @ RX0
    o_new = o + B @ pX0
    pivot_new = B_new.T @ o_new  # in torso_link's axes, as TableFrame keeps it
    print(f"\nmount: the sent torso pose was off torso_link by {rot_angle(RX0):.2f} deg and {1000 * np.linalg.norm(pX0):.1f} mm"
          + (" (on top of the mount in --frame)" if a.frame and fr.get("torso_rotation") is not None else ""))
    print(f"  torso_rotation (rigid body -> torso_link): {np.round(B_new, 6).tolist()}")
    print(f"  torso_pivot (torso_link's origin from Motive's pivot, torso_link axes): {np.round(pivot_new, 4).tolist()} m")

    # check: the pelvis from the torso (new mount, the record's angles) vs the measured pelvis, by waist speed
    Rtl_hat = np.einsum("nij,jk->nik", Rs_, RX0)
    ptl_hat = ps + np.einsum("nij,j->ni", Rs_, pX0)
    Rp_hat = np.einsum("nij,nkj->nik", Rtl_hat, Rf)
    pp_hat = ptl_hat - np.einsum("nij,nj->ni", Rp_hat, pf)
    dyaw = np.degrees(wrap(yaw_of(Rp_hat) - yaw_of(Rp_)))
    dpos = 1000 * np.linalg.norm(pp_hat - pp, axis=1)
    dtilt = np.degrees(np.arccos(np.clip(np.einsum("ni,ni->n", Rp_hat[:, :, 2], Rp_[:, :, 2]), -1, 1)))
    print("\ncheck: the pelvis made from the torso vs the measured pelvis, by waist speed (fastest joint)")
    print("  rad/s        frames  heading p50 / p95 / max deg   tilt p95 deg   position p50 / p95 mm")
    for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        m = np.isfinite(speed) & (speed >= lo) & (speed < hi)
        if not m.any():
            continue
        h = np.abs(dyaw[m])
        print(f"  {lo:4.1f}-{hi:<5.1f} {m.sum():9d}  {np.percentile(h, 50):6.2f} / {np.percentile(h, 95):5.2f} / {h.max():5.2f}"
              f"        {np.percentile(dtilt[m], 95):5.2f}       {np.percentile(dpos[m], 50):5.1f} / {np.percentile(dpos[m], 95):5.1f}")
    # timing: heading error ~ -(waist yaw rate) x delta, delta = the angles' instant minus the capture's
    wy = wd[:, list(waist).index("waist_yaw_joint")] if "waist_yaw_joint" in waist else wd[:, 0]
    m = np.isfinite(wy) & (np.abs(wy) > 0.5)
    timing = None
    if m.sum() >= a.min_frames:
        delta = -np.sum(np.radians(dyaw[m]) * wy[m]) / np.sum(wy[m] ** 2)
        resid = np.degrees(np.radians(dyaw[m]) + wy[m] * delta)
        timing = dict(delta_ms=1000 * delta, frames=int(m.sum()), torso_q_age_now=q_age, torso_q_age_new=q_age - delta)
        print(f"\ntiming: from {m.sum()} frames with the waist turning > 0.5 rad/s, the joint angles used are {1000 * delta:+.1f} ms from the "
              f"capture instant ({'later' if delta > 0 else 'earlier'}); heading p95 {np.percentile(np.abs(dyaw[m]), 95):.2f} -> "
              f"{np.percentile(np.abs(resid), 95):.2f} deg once removed. RuntimeConfig.torso_q_age: {1000 * q_age:g} -> "
              f"{1000 * (q_age - delta):.1f} ms" + ("  (|offset| < 2 ms: leave it)" if abs(delta) < 0.002 else ""))
    else:
        print(f"\ntiming: not measured - only {m.sum()} frames with the waist turning > 0.5 rad/s (record shadow swings)")

    out = dict(torso_rotation=B_new.tolist(), torso_pivot=pivot_new.tolist(), frames=int(n), fit_frames=int(sel.sum()), timing=timing,
               records=[str(p) for p in a.records])
    if a.mount_out:
        json.dump(out, open(a.mount_out, "w"), indent=1)
        print(f"-> {a.mount_out}")
    if a.write:
        fr["torso_rotation"], fr["torso_pivot"] = B_new.tolist(), pivot_new.tolist()
        fr["torso_calibration"] = dict(records=[str(p) for p in a.records], frames=int(n), fit_frames=int(sel.sum()), timing=timing)
        json.dump(fr, open(a.frame, "w"), indent=1)
        print(f"-> {a.frame}: torso_rotation, torso_pivot saved (perception uses them at its next start)")


if __name__ == "__main__":
    main()
