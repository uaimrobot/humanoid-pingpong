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

WITHOUT a pelvis rigid body (2026-12-15): the robot is its own reference, standing with its TOES ON A LINE (pingpong/deploy/toe_line.py).
Tape a straight line on the floor, PARALLEL to the table's near edge, about --toes metres from it. The robot stands anywhere along it,
facing the table, both feet flat, the toe tips on the line. It may hang in the gantry with limp legs as long as both soles lie flat. How far
it is from the table, and how far left or right, is found by itself (find_stands): after ~10 s of standing still the torso is turned by hand
about 30 deg to each side, the stickers go round the waist, and the middle of that arc is the robot. The direction and the height come from
the part before a foot moves; limp feet that slide a centimetre or two while the torso is turned (every real record of 2026-12-16) only
blur where the middle is, by millimetres. Record ~30 s with perception streaming (the mount in --frame may be the rough `calibrate` makes):

    python scripts/run_pingpong.py -c g1_pingpong_real --dry-run --pose-body torso --pose-record toes_1.json --max-seconds 30   # robot
    $PY scripts/deploy/torso_calibration.py toes_1.json [toes_2.json ...] --toes 0.40 --frame calibration/table_frame.json --write

Several records = the robot placed on the line anew each time: their mean is better than one, and their spread shows how well the toes
were placed. Turning the torso left and right by hand during a record (the feet staying where they are) also measures the timing.

The pelvis rigid body's own calibration errors (its heading measured facing the table, its pivot) pass into the torso mount: the torso
is exactly as good as the pelvis it was calibrated against. Simulation check: scripts/deploy/sim_runtime.py --stream both --pose_record.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists())
sys.path.insert(0, str(ROOT))
from pingpong.deploy.table_frame import mat_to_quat_xyzw, quat_xyzw_to_mat  # noqa: E402
from pingpong.deploy.torso_pose import TORSO_BODY  # noqa: E402
from pingpong.deploy.body_fk import BodyFK  # noqa: E402
from pingpong.deploy.pelvis_height import FEET, FLAT_DEG  # noqa: E402
from pingpong.deploy.toe_line import SOLES_TOL, ToeStand  # noqa: E402

SPEED_BINS = (0.0, 0.3, 1.0, 3.0, np.inf)  # rad/s of the waist (its fastest joint)
FEET_STILL = 0.004  # m: --toes: the feet this far from where they were put, relative to each other: one has moved, the toe line is over
SETTLE = 2.0  # s: --toes: the feet stand where they were put once they have been still this long
MAX_SLIDE = 0.05  # m: --toes: feet sliding further than this while the torso is turned: said
MAX_PLACE = 0.015  # m: --toes: the waist found from one record alone and from all of them differ by more than this: said
MAX_SIDE = 0.15  # m: --toes: torso_link's origin is at most this far sideways from the middle of stickers on the torso
MIN_TURN = 8.0  # deg (rms): --toes: the torso turned by less than this during the records: too little to see where the waist's axis is
MAX_DISTANCE = 0.025, 0.15  # m: --toes: the distance to the table found and --toes differ by more than this: said, not written
MAX_STANDS = (3.0, 0.02)  # deg, m: --toes: two records whose mounts differ by more than this: one was not placed well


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


def placed(t, rel, flat):
    """The frames in which the feet stand as they were put on the line: from the first SETTLE s without a movement until a foot moves (the
    torso is turned by hand then, and limp feet slide along). rel: the left foot seen from the right one. None: never still that long."""
    for t0 in np.arange(t[0], t[-1] - SETTLE, 0.25):
        i = np.flatnonzero((t >= t0) & (t < t0 + SETTLE) & flat)
        if len(i) < 20 * SETTLE:
            continue
        ref = np.median(rel[i], axis=0)
        dev = np.linalg.norm(rel - ref, axis=1)
        if np.percentile(dev[i], 95) > FEET_STILL / 2:
            continue
        off = np.convolve(dev > FEET_STILL, np.ones(5), "valid") == 5  # (5 frames in a row: not a single bad reading)
        gone = np.flatnonzero(off & (t[:len(off)] > t0))
        end = t[gone[0]] - 0.3 if len(gone) else np.inf  # (a movement starts before it is FEET_STILL large)
        return (t >= t0) & (t < end) & (dev < FEET_STILL) & flat, dev
    return None, None


def feet_rows(d, path, toes, centre):
    """The record's rows with the pelvis as the toes on the line give it, in place of a measured one (toe_line.py), while the feet stand where
    they were put; and for every frame (t, waist angles, sent torso pose, both feet in the pelvis axes), for find_stands."""
    legs = d.get("legs")
    if not legs:
        raise ValueError(f"{path}: no leg angles in it (recorded by an older version of this folder on the robot): --toes needs them. "
                         "Update the robot's copy and record again")
    stand = ToeStand()
    if list(stand.legs) != list(legs):
        raise ValueError(f"{path}: leg joints {legs} are not the model's {stand.legs}")
    got = sorted((r for r in d["rows"] if len(r) >= 18 + len(legs) + 3 and r[18] is not None), key=lambda r: r[0])
    if not got:
        raise ValueError(f"{path}: no frame with leg angles in it: record again")
    qs = [dict(zip(legs, r[18:18 + len(legs)])) for r in got]
    info = [stand.pelvis(q, r[18 + len(legs):21 + len(legs)], toes, centre) for q, r in zip(qs, got)]
    flat, t = np.array([s.flat for s in info]), np.array([r[0] for r in got])
    keep, dev = placed(t, np.array([s.rel for s in info]), flat)
    if keep is None and flat.mean() < 0.5:
        (tl, tr), dz = np.median([s.tilt for s in info], axis=0), np.median([s.dz for s in info])
        raise ValueError(f"{path}: both feet flat on the floor in only {flat.sum()} of {len(got)} frames. Median: left sole {tl:.1f} deg and right sole "
                         f"{tr:.1f} deg from level ({FLAT_DEG:g} allowed), the {'left' if dz > 0 else 'right'} one {1000 * abs(dz):.0f} mm higher "
                         f"({1000 * SOLES_TOL:.0f} allowed). Put both soles flat on the floor and record again")
    if keep is None:
        raise ValueError(f"{path}: the feet never stood still for {SETTLE:g} s: first ~10 s without touching the robot, then turn the torso")
    k = np.flatnonzero(keep)
    turn, apart = np.median([info[i].foot_turn for i in k]), np.median([info[i].apart for i in k])
    print(f"  feet: still on the line for {t[k[-1]] - t[k[0]]:.0f} s, {apart * 100:.0f} cm apart, pointing {turn:+.1f} deg "
          f"({'left' if turn > 0 else 'right'}) of the table's direction when the toes are on the line")
    after, slid = t > t[k[-1]], 0.0
    if after.any() and (dev[after] > FEET_STILL).mean() > 0.1:
        slid = float(np.percentile(dev[after], 95))
        print(f"  then a foot moved, by up to {1000 * slid:.0f} mm: the {after.sum()} frames after that only help to find the waist"
              + ("\n  <-- that is a lot: record again, someone holding the hips while the torso is turned" if slid > MAX_SLIDE else ""))
    if abs(turn) > 5.0:
        print("  <-- that is a lot: are both toe tips really on the line, and the feet about straight?")
    if apart < 0.18:
        print("  <-- the feet are close together, which makes the heading less exact: 20 cm apart or more")
    rows = [list(got[i][:11]) + list(info[i].pos) + list(mat_to_quat_xyzw(info[i].R)) for i in k]
    track = [list(r[:11]) + [x for f in FEET for x in stand.fk.foot_pose(f, q)[0]] for r, q in zip(got, qs)]
    return rows, np.array(track, float)


def load(paths_, toes=None, centre=0.0):
    rows, waist, q_age, tracks = [], None, set(), []
    for p in paths_:
        d = json.load(open(p))
        if waist is None:
            waist = d["waist"]
        elif d["waist"] != waist:
            raise ValueError(f"{p}: waist joints {d['waist']} vs {waist}")
        q_age.add(float(d.get("torso_q_age", 0.0)))
        if toes is not None:
            print(f"{p}: {len(d['rows'])} torso frames (pose_body {d.get('pose_body')}, torso_q_age {1000 * float(d.get('torso_q_age', 0.0)):g} ms)")
            r, track = feet_rows(d, p, toes, centre)
            rows.append(np.array(r, float).reshape(-1, 18))
            tracks.append(track)
            continue
        rs = [r[:18] for r in d["rows"] if r[11] is not None]  # with the pelvis
        rows.append(np.array(rs, float).reshape(-1, 18) if rs else np.zeros((0, 18)))
        print(f"{p}: {len(d['rows'])} torso frames, {len(rs)} with the pelvis too (pose_body {d.get('pose_body')}, torso_q_age "
              f"{1000 * float(d.get('torso_q_age', 0.0)):g} ms)")
    if len(q_age) > 1:
        raise ValueError(f"the records were taken with different torso_q_age {sorted(q_age)}: calibrate them apart")
    return rows, waist, q_age.pop(), tracks


def mount_before(fr, ids, names):
    """The calibration file `fr` as it was when these records were made. The same records once more, after a --write: the mount from before
    that write, or the correction would be added twice. Some of them used and some new: refused, they were not made with the same mount."""
    last = fr.get("torso_calibration") or {}
    used = [i in (last.get("record_ids") or []) for i in ids]
    if not any(used) or "before" not in last:
        return fr
    if not all(used):
        new = ", ".join(Path(n).name for n, u in zip(names, used) if not u)
        raise ValueError(f"{', '.join(Path(n).name for n, u in zip(names, used) if u)}: already used for the saved mount, {new} not. If {new} was "
                         "recorded after that, calibrate with the new recordings only; if before, `calibrate --recalibrate-torso` and record all again")
    print("these recordings are the ones the saved mount was made from: calibrated again from the mount before it")
    return {**fr, **last["before"]}


def waist_centre(tracks, RX, z):
    """Where torso_link's origin is from the sent point (in the sent torso's axes): the place from which both feet, seen through the waist's
    and the legs' angles, stay where they are on the floor while the torso turns. tracks: per record the sent positions and rotations and
    both feet from torso_link's origin, in its axes; RX: the mount's rotation; z: the offset along the torso's axis, which the turning cannot
    show. Least squares, the same offset in every record, every 5 deg of torso heading counting the same (it stands still most of the time);
    frames with a slid foot or a wrong solve of Motive's weigh less. -> offset [m]."""
    n = 3 + 4 * len(tracks)
    A, y, w0 = [], [], []
    for k, (ps, Rs, v) in enumerate(tracks):
        b = np.floor(np.degrees(np.unwrap(yaw_of(Rs))) / 5.0).astype(int)
        _, inv, cnt = np.unique(b, return_inverse=True, return_counts=True)
        w = 1.0 / np.maximum(cnt, 20)[inv]
        for f in range(2):
            p = ps + np.einsum("nij,jk,nk->ni", Rs, RX, v[:, f])
            M = np.zeros((len(ps), 2, n))
            M[:, :, :3] = Rs[:, :2]
            M[:, 0, 3 + 4 * k + 2 * f] = M[:, 1, 4 + 4 * k + 2 * f] = -1.0
            A.append(M), y.append(-p[:, :2]), w0.append(w)
    A, y, w0 = np.concatenate(A), np.concatenate(y), np.concatenate(w0)
    w, tie = w0, np.eye(n)[2:3] * 100.0 * np.sqrt(w0.sum())
    for _ in range(15):
        q = np.sqrt(w)
        x = np.linalg.lstsq(np.concatenate([(A * q[:, None, None]).reshape(-1, n), tie]), np.concatenate([(y * q[:, None]).ravel(), tie[0, 2:3] * z]),
                            rcond=None)[0]
        e = np.linalg.norm(A @ x - y, axis=1)
        w = w0 / (1.0 + (e / 0.005) ** 2)
    return x[:3]


def find_stands(ps, Rs, Rtl, ptl, rec, names, toes, tracks, fk, waist):
    """--toes without --centre: where the robot stood in each record, ptl being made with the feet's middle on the table's centre line and
    the line at `toes`. -> {record: (x, y) to add [m]}, found (bool). Found from the turned torso (waist_centre): neither the distance nor
    the middle has to be measured, only the line has to be parallel to the table's edge. When the torso was hardly turned: the distance is
    --toes, and left / right comes from the calibration in use: torso_link sideways where it says, which for the rough one `calibrate`
    makes is Motive's own centre point. A record without turning takes the place of the waist from the others."""
    ks = [int(k) for k in np.unique(rec)]
    T = []
    for k in ks:
        tr = tracks[k]
        F = [fk.pose(TORSO_BODY, dict(zip(waist, w))) for w in tr[:, 1:4]]
        v = np.array([[R.T @ (foot - p) for foot in x.reshape(2, 3)] for (p, R), x in zip(F, tr[:, 11:17])])
        T.append((tr[:, 4:7], np.array([quat_xyzw_to_mat(q) for q in tr[:, 7:11]]), v))

    def turned(R):
        yaw = wrap(yaw_of(R @ mean_rotation(R).T))
        return float(np.degrees(np.sqrt(np.mean(wrap(yaw - yaw.mean()) ** 2))))

    turns = [turned(R) for _, R, _ in T]
    found = bool(max(turns) >= MIN_TURN)
    if found:
        RX = mean_rotation(np.array([mean_rotation(np.einsum("nji,njk->nik", Rs[rec == k], Rtl[rec == k])) for k in ks]))
        z = float(np.median(np.einsum("nji,nj->ni", Rs, ptl - ps)[:, 2]))
        pX = waist_centre(T, RX, z)
        off = {k: np.median((ps + Rs @ pX - ptl)[rec == k], axis=0)[:2] for k in ks}
        alone = [np.linalg.norm((waist_centre([x], RX, z) - pX)[:2]) for x, turn in zip(T, turns) if turn >= MIN_TURN]
        print("\nwhere the robot stood, found from its torso turning about the waist"
              + (f" (each recording alone gives the waist within {1000 * max(alone):.0f} mm of all together):" if len(alone) > 1 else ":"))
        if max(alone) > MAX_PLACE:
            print("  <-- the recordings do not agree on the waist: did the feet slide far? Record again, someone holding the hips")
    else:
        lat = Rtl[:, :, 1]
        side = np.einsum("ni,ni->n", ps - ptl, lat) / lat[:, 1]
        off = {k: np.array([0.0, np.median(side[rec == k])]) for k in ks}
        print(f"\nwhere the robot stood: the torso was turned too little to find it ({max(turns):.0f} deg rms, {MIN_TURN:g} needed). The distance is taken from "
              f"--toes,\n  left / right from the centre point the rigid body has in Motive: as good as that point is in the middle of the robot.\n"
              "  <-- better: record again and turn the torso about 30 deg to each side")
    for k, (x, y) in off.items():
        print(f"  {Path(names[k]).name}: toes {toes - x:.3f} m from the table's edge, the middle between the feet {abs(y) * 100:.1f} cm "
              f"{'left' if y >= 0 else 'right'} of the table's centre line")
    return off, found


def fit_mount(RX, pX, slow):
    """Robust mean of the frames' own mounts over the slow frames: a first mean, then the frames within 3 robust sd (and 1 deg / 5 mm at
    least) of it. -> rotation, offset, the frames kept, every frame's distance from the mean (deg, m)."""
    sel = slow.copy()
    for _ in range(2):
        R0, p0 = mean_rotation(RX[sel]), np.median(pX[sel], axis=0)
        ang = rot_angle(np.einsum("ji,njk->nik", R0, RX))
        dist = np.linalg.norm(pX - p0, axis=1)
        mad_a = 1.4826 * np.median(ang[slow]) + 1e-9
        mad_d = 1.4826 * np.median(dist[slow]) + 1e-9
        sel = slow & (ang < max(3 * mad_a, 1.0)) & (dist < max(3 * mad_d, 0.005))
    return mean_rotation(RX[sel]), pX[sel].mean(axis=0), sel, ang, dist


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+", help="the player's pose records (RuntimeConfig.pose_record)")
    ap.add_argument("--frame", default=None, help="the calibration file perception used (its torso mount, if any, is the old mount); "
                    "without it the old mount is none (the rigid body's own axes and pivot)")
    ap.add_argument("--write", action="store_true", help="save the new mount (torso_rotation, torso_pivot) into --frame")
    ap.add_argument("--mount_out", default=None, help="also write the new mount alone to this json (sim_runtime.py --torso_mount)")
    ap.add_argument("--slow", type=float, default=0.3, help="rad/s: frames with every waist joint slower than this fit the mount")
    ap.add_argument("--min_frames", type=int, default=50)
    ap.add_argument("--toes", type=float, default=None, metavar="M", help="no pelvis rigid body: the robot stood with its toe tips on a line "
                    "this far (m) from the table's near edge, measured on the floor (see above)")
    ap.add_argument("--centre", type=float, default=None, metavar="M", help="with --toes: where the robot stood, measured by hand: the middle "
                    "between the feet this far left of the table's centre line (right: negative) and the toes exactly --toes from its edge, in "
                    "every record. Default: both found from the torso turning, for each record")
    a = ap.parse_args()
    if a.write and not a.frame:
        ap.error("--write needs --frame")
    if a.toes is not None and not 0.0 <= a.toes <= 1.5:
        ap.error(f"--toes {a.toes:g}: metres from the table's edge to the line (0.40 = 40 cm)")

    try:
        now = json.load(open(a.frame)) if a.frame else {}
        ids = [hashlib.sha1(Path(p).read_bytes()).hexdigest()[:16] for p in a.records]
        fr = mount_before(now, ids, a.records)
        rows, waist, q_age, tracks = load(a.records, a.toes, a.centre or 0.0)
    except (ValueError, OSError) as e:
        sys.exit(f"torso_calibration: {e}")
    ref = "measured pelvis" if a.toes is None else "pelvis from the feet"
    fk = BodyFK([TORSO_BODY])
    if fk.joints(TORSO_BODY) != list(waist):
        raise ValueError(f"the record's waist joints {waist} are not the model's {fk.joints(TORSO_BODY)}")
    # per record: time order, waist speed by difference (gaps > 0.1 s: no speed)
    T, W, Wd, Ps, Rs, Pp, Rp, K = [], [], [], [], [], [], [], []
    for k, r in enumerate(rows):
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
        K.append(np.full(len(r), k))
    if not T:
        sys.exit("no frame has both rigid bodies: was the pelvis tracked (natnet_relay.py --pelvis) while recording?")
    t, w, wd = np.concatenate(T), np.concatenate(W), np.concatenate(Wd)
    ps, Rs_, pp, Rp_ = np.concatenate(Ps), np.concatenate(Rs), np.concatenate(Pp), np.concatenate(Rp)
    n, rec = len(t), np.concatenate(K)
    F = [fk.pose(TORSO_BODY, dict(zip(waist, wi))) for wi in w]
    pf, Rf = np.array([f[0] for f in F]), np.array([f[1] for f in F])
    # torso_link from the pelvis, and X = sent^-1 @ torso_link per frame
    Rtl = Rp_ @ Rf
    ptl = pp + np.einsum("nij,nj->ni", Rp_, pf)
    stands, far = None, 0.0
    if a.toes is not None and a.centre is None:
        stands, _ = find_stands(ps, Rs_, Rtl, ptl, rec, a.records, a.toes, tracks, fk, waist)
        shift = np.array([[*stands[k], 0.0] for k in rec])
        pp, ptl = pp + shift, ptl + shift
        far = max(abs(float(v[0])) for v in stands.values())
        if far > MAX_DISTANCE[0]:
            print(f"  <-- {far * 100:.0f} cm from the {a.toes:g} m of --toes (the distance found is used): "
                  + ("measure it again if it was meant to be exact" if far <= MAX_DISTANCE[1] else
                     "one of the two is wrong. Is --toes in METRES from the table's edge to the line, and was the robot at this calibration's end of "
                     "the table, the table where it was calibrated?"))
            if far > MAX_DISTANCE[1] and a.write:
                sys.exit("nothing written")
    RX = np.einsum("nji,njk->nik", Rs_, Rtl)
    pX = np.einsum("nji,nj->ni", Rs_, ptl - ps)
    # the rate at which the angles' timing turns the pelvis made from them: the waist's yaw; from the feet also the legs', which turn the
    # pelvis on them (a measured pelvis carries the camera's own time)
    wy = wd[:, list(waist).index("waist_yaw_joint")] if "waist_yaw_joint" in waist else wd[:, 0]
    speed = np.nanmax(np.abs(wd), axis=1)
    if a.toes is not None:
        py = np.full(n, np.nan)
        for k in np.unique(rec):
            i = np.flatnonzero(rec == k)
            dt = np.diff(t[i])
            with np.errstate(divide="ignore", invalid="ignore"):
                d = np.where((dt > 1e-4) & (dt < 0.1), wrap(np.diff(yaw_of(Rp_[i]))) / dt, 0.0)
            py[i[1:]] = d
            py[i[0]] = d[0] if len(d) else np.nan
        wy, speed = wy + py, np.fmax(speed, np.abs(py))
    slow = np.isfinite(speed) & (speed < a.slow)
    print(f"\n{n} frames with {'both rigid bodies' if a.toes is None else 'the torso and the feet on the line'}; waist speed (fastest joint) "
          f"p50 / p90 / max {np.nanpercentile(speed, 50):.2f} / {np.nanpercentile(speed, 90):.2f} / {np.nanmax(speed):.2f} rad/s; "
          f"{slow.sum()} slow (< {a.slow:g} rad/s) fit the mount")
    if slow.sum() < a.min_frames:
        sys.exit(f"too few slow frames ({slow.sum()} < {a.min_frames}): record a few seconds with the robot still")
    if a.toes is None or len(np.unique(rec[slow])) < 2:
        RX0, pX0, sel, ang, dist = fit_mount(RX, pX, slow)
    else:  # one mount per stand, every stand counts the same
        fits = {k: fit_mount(RX[rec == k], pX[rec == k], slow[rec == k]) for k in np.unique(rec) if slow[rec == k].sum() >= a.min_frames}
        if not fits:
            sys.exit(f"no record has {a.min_frames} slow frames: record a few seconds with the robot still")
        RX0, pX0 = mean_rotation(np.array([f[0] for f in fits.values()])), np.mean([f[1] for f in fits.values()], axis=0)
        sel, ang, dist = np.zeros(n, bool), np.zeros(n), np.zeros(n)
        print("  each stand's mount against their mean:")
        for k, f in fits.items():
            sel[rec == k], ang[rec == k], dist[rec == k] = f[2], f[3], f[4]
            off = (float(rot_angle(RX0.T @ f[0])), float(np.linalg.norm(f[1] - pX0)))
            print(f"    {Path(a.records[k]).name}: {off[0]:.1f} deg (direction {np.degrees(yaw_of(f[0] @ RX0.T)):+.1f}), {1000 * off[1]:.0f} mm")
        F_ = list(fits.values())
        pairs = [(float(rot_angle(g[0].T @ f[0])), float(np.linalg.norm(g[1] - f[1]))) for i, f in enumerate(F_) for g in F_[:i]] or [(0.0, 0.0)]
        worst = max(p[0] for p in pairs), max(p[1] for p in pairs)
        print(f"    two stands differ by at most {worst[0]:.1f} deg, {1000 * worst[1]:.0f} mm")
        if worst[0] > MAX_STANDS[0] or worst[1] > MAX_STANDS[1]:
            print("    <-- the stands do not agree: were both toes on the line every time, and the feet still? Record the odd one again")
    print(f"  the frames' own mounts around their mean: rotation p50 / p95 {np.percentile(ang[sel], 50):.2f} / "
          f"{np.percentile(ang[sel], 95):.2f} deg, offset p50 / p95 {1000 * np.percentile(dist[sel], 50):.1f} / "
          f"{1000 * np.percentile(dist[sel], 95):.1f} mm ({sel.sum()} kept of {slow.sum()} slow)")

    # the old mount (what perception applied: rotation B, pivot offset o in the rigid body's axes) and the new one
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
    if a.toes is not None:
        side = float(np.linalg.norm(pivot_new[:2]))
        if side > MAX_SIDE:
            print(f"  <-- torso_link's origin would be {side * 100:.0f} cm sideways from the stickers' middle, which cannot be on a torso: is --toes "
                  f"{a.toes:g} the distance in METRES from the table's edge to the line, and was the robot at this calibration's end of the table?")
            if a.write:
                sys.exit("nothing written")
    print(f"\ncheck: the pelvis made from the torso vs the {ref}, by waist speed (fastest joint)")
    print("  rad/s        frames  heading p50 / p95 / max deg   tilt p95 deg   position p50 / p95 mm")
    for lo, hi in zip(SPEED_BINS[:-1], SPEED_BINS[1:]):
        m = np.isfinite(speed) & (speed >= lo) & (speed < hi)
        if not m.any():
            continue
        h = np.abs(dyaw[m])
        print(f"  {lo:4.1f}-{hi:<5.1f} {m.sum():9d}  {np.percentile(h, 50):6.2f} / {np.percentile(h, 95):5.2f} / {h.max():5.2f}"
              f"        {np.percentile(dtilt[m], 95):5.2f}       {np.percentile(dpos[m], 50):5.1f} / {np.percentile(dpos[m], 95):5.1f}")
    # timing: heading error ~ -(waist yaw rate) x delta, delta = the angles' instant minus the capture's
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
        how = "record shadow swings" if a.toes is None else "turn the torso left and right by hand, the feet staying where they are"
        print(f"\ntiming: not measured - only {m.sum()} frames with the waist turning > 0.5 rad/s ({how})")

    out = dict(torso_rotation=B_new.tolist(), torso_pivot=pivot_new.tolist(), frames=int(n), fit_frames=int(sel.sum()), timing=timing,
               records=[str(p) for p in a.records], toes=a.toes)
    if a.mount_out:
        json.dump(out, open(a.mount_out, "w"), indent=1)
        print(f"-> {a.mount_out}")
    if a.write:
        before = {k: fr.get(k) for k in ("torso_rotation", "torso_pivot")}
        fr["torso_rotation"], fr["torso_pivot"] = B_new.tolist(), pivot_new.tolist()
        fr["torso_calibration"] = dict(records=[str(p) for p in a.records], frames=int(n), fit_frames=int(sel.sum()), timing=timing,
                                       reference="pelvis rigid body" if a.toes is None else "toes on a line", toes=a.toes, centre=a.centre,
                                       stands=None if stands is None else [[round(a.toes - float(x), 4), round(float(y), 4)] for x, y in stands.values()],
                                       record_ids=ids, before=before)
        fr.pop("torso_rough", None)  # (the rough mount `calibrate` starts with is replaced)
        json.dump(fr, open(a.frame, "w"), indent=1)
        print(f"-> {a.frame}: torso_rotation, torso_pivot saved (perception uses them at its next start)")


if __name__ == "__main__":
    main()
