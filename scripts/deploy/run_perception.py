"""The PERCEPTION program: OptiTrack's raw frames in, the table-tennis player's input out (table frame). The same program, the same command
in simulation and on the real robot; only its input differs:

    real        Motive -> scripts/deploy/natnet_relay.py (on the Motive computer) -> UDP 7770 -> this
    simulation  the simulated world's cameras (RoboJuDo: run_pingpong.py -c g1_pingpong)  -> UDP 7770 -> this
    out         -> UDP 7780 -> the player (RoboJuDo: run_pingpong.py), which never sees OptiTrack's coordinates

What it does: the table frame (calibrated from the table-corner markers, or loaded), the pelvis rigid body -> the pelvis pose in the table
frame, the unlabeled markers -> the incoming ball and its shots (pingpong/deploy/shot_detector.py). One message per raw frame
(pingpong/deploy/perception.py). Timestamps need no synchronized clocks (real) and follow the world clock (simulation): see mocap.py.

    # table markers on the near-left, near-right and a far corner (best as a Motive rigid body "table": they then never pass for the
    # ball, may stay on, and the status line says if the table moves), robot at home behind the near edge:
    python scripts/deploy/run_perception.py calibrate                        # -> calibration/table_frame.json; then take the markers off
    python scripts/deploy/run_perception.py run                              # with calibration/table_frame.json, to 127.0.0.1:7780
    python scripts/deploy/run_perception.py run --calibrate-first            # both in one: calibrate on the first frames, then run

Options: --listen (raw port, 7770), --send host:port (the player, 127.0.0.1:7780), --table-frame / --out (the calibration file),
--noise (the cameras' noise, m: the shot detector's straight-line check; 0.001 for OptiTrack), --marker-height (m above the table top),
--ball stickers (default: a ball with dot stickers, several unlabeled markers per frame, one ball sample from 3 or more) | covered (a
ball covered in reflective material: one marker) - pingpong/deploy/ball_markers.py.

The pelvis HEADING (Motive's rigid body axes vs the robot's front) is measured once, with the robot facing the table squarely, and kept
by later calibrations like the pivot: a calibration redoes the table only (the robot's placement that day does not leak into the
heading). `calibrate --recalibrate-pelvis` measures it again (robot standing still at home, facing the table); a calibration file
without one measures it. While `run` is running, `h` + Enter re-measures it LIVE over 2 s, with the robot standing under the player
at home facing the table squarely (a line on the floor helps): perception keeps sending throughout, the correction is turned in over
1 s, refused above 15 deg or if the robot moves, and saved to the calibration file. Use it BEFORE THE FIRST BALL: after a few balls the
robot has turned (in simulation ~13 deg, as on the robot), and measuring then makes that turn the policy's "facing the table" (in
simulation 98 % -> 62 % returned). So after balls `h` is refused (`h!` forces it), and so is any `h` while a ball is on.

--pelvis-pivot X Y Z: where the pelvis origin (the policy's) is, seen from the pelvis rigid body's pivot in Motive, in the pelvis's axes
(x forward, y left, z up), m. The player (RoboJuDo run_pingpong.py) measures it with the legs while the robot stands on flat feet and
prints the value to give here, e.g. --pelvis-pivot 0 0 0.10 when Motive's pivot sits 10 cm below the pelvis origin. Saved with the
calibration and kept by later calibrations (until given again; --pelvis-pivot 0 0 0 clears it). Only z is measured by the legs.
A status line every 2 s: frames per second, pelvis seen, the pelvis in the table frame, shots started and how they ended, and for a
stickered ball how many markers made each ball sample.

--publish-data: also publish the pelvis, the ball, the table and the markers to ROS 2 topics, for rviz2 (pingpong/deploy/ros_viz.py;
`rviz2 -d scripts/deploy/pingpong.rviz`). Needs ROS 2 (Foxy: source /opt/ros/foxy/setup.bash, run with the system python3).
"""

import argparse
import dataclasses
import json
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists()), None)
if ROOT is None:
    sys.exit(f"{Path(__file__).name}: no pingpong/ package folder above {Path(__file__).resolve().parent} - copy pingpong/, "
             "configs/hardware/ and calibration/ next to scripts/ (the folder layout of this repository)")
sys.path.insert(0, str(ROOT))
from pingpong import config  # noqa: E402
from pingpong.deploy.ball_markers import DETECTOR, BallMarkers  # noqa: E402
from pingpong.deploy.calibration import calibrate, heading_correction, turned  # noqa: E402
from pingpong.deploy.mocap import MocapReceiver  # noqa: E402
from pingpong.deploy.perception import Perception, PerceptionSender  # noqa: E402
from pingpong.deploy.shot_detector import ShotDetector  # noqa: E402
from pingpong.deploy.table_frame import TableFrame  # noqa: E402

DEFAULT_FRAME = ROOT / "calibration" / "table_frame.json"


def record(rx, n, timeout):
    """n raw frames (or what came within timeout s)."""
    frames, t0, last = [], time.perf_counter(), 0.0
    while len(frames) < n and time.perf_counter() - t0 < timeout:
        frames += rx.poll()
        if time.perf_counter() - last > 1.0:
            last = time.perf_counter()
            print(f"  recording: {len(frames)} / {n} frames", flush=True)
        time.sleep(0.002)
    return frames


def previous_calibration(path):
    """The calibration file's contents ({} when there is none or it cannot be read)."""
    if path is None or not Path(path).exists():
        return {}
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return {}


TORSO_LINK_Z = 0.83  # m: torso_link's origin above the floor, the robot standing at home (pelvis 0.79 + 0.04)
ROUGH_TORSO = ("torso: ROUGH mount (taken as if the robot stood perfectly straight and square): do NOT play with it. Next: the toes on the line, "
               "scripts/deploy/torso_calibration.py --toes")


def pelvis_pivot_from(a, previous=None):
    """The pelvis pivot to use: --pelvis-pivot, else the one of the previous calibration file (a Motive rigid body keeps its pivot)."""
    if a.pelvis_pivot is not None:
        return np.array(a.pelvis_pivot, float), "--pelvis-pivot"
    pv = previous_calibration(previous).get("pelvis_pivot")
    if pv is not None:
        return np.array(pv, float), f"kept from the previous calibration {previous}"
    return None, ""


def pelvis_heading_from(a, previous=None):
    """How to get the pelvis heading: ("measure", None) | ("keep", rotation) from the previous calibration | ("none", None) with
    --keep-pelvis-axes. Measured when asked (--recalibrate-pelvis) or when the previous file has none."""
    if a.keep_pelvis_axes:
        return "none", None
    B = previous_calibration(previous).get("pelvis_rotation")
    if getattr(a, "recalibrate_pelvis", False) or B is None:
        return "measure", None
    return "keep", np.array(B, float)


def save_heading(path, B, delta):
    """A live heading correction into the calibration file in use (its other contents kept)."""
    d = previous_calibration(path)
    if not d:
        return False
    d["pelvis_rotation"] = B.tolist()
    d["pelvis_heading_live"] = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), turned_deg=round(delta, 3))
    json.dump(d, open(path, "w"), indent=1)
    return True


class LiveHeading:
    """`h` + Enter while running: record the pelvis for `seconds`, measure the heading (calibration.heading_correction), turn the
    correction in over `ramp` s (the policy sees its heading change gradually), save it. Perception keeps sending throughout.
    keys: a queue that gets the typed commands (run_motive_pc.py: one keyboard for two robots); None: read them from stdin here."""

    def __init__(self, frame, perc, path, seconds=2.0, ramp=1.0, keys=None, tag="[perception]"):
        self.frame, self.perc, self.path, self.seconds, self.ramp, self.tag = frame, perc, path, seconds, ramp, tag
        self.keys = queue.Queue() if keys is None else keys
        self.rec = None  # frames being recorded, and when the recording ends
        self.turn = None  # (start rotation, delta deg, start time) while turning the correction in
        if keys is None:
            threading.Thread(target=self._read_keys, daemon=True).start()

    def _read_keys(self):
        for line in sys.stdin:
            self.keys.put(line.strip().lower())

    def _apply(self, B):
        self.frame.pelvis_rotation = B
        self.perc.pelvis_mount.update(self.frame.pelvis_mount())  # the pivot is in the pelvis axes: it turns with the heading

    def _ball_on(self):
        return self.perc.n_starts > sum(self.perc.ends.values())

    def update(self, frames, now):
        while not self.keys.empty():
            k = self.keys.get()
            if k not in ("h", "h!") or self.rec is not None or self.turn is not None:
                continue
            if self._ball_on():
                print(f"{self.tag} heading NOT re-measured: a ball is on (wait until it is over)", flush=True)
            elif self.perc.n_starts and k != "h!":
                print(f"{self.tag} heading NOT re-measured: {self.perc.n_starts} balls have been played, and the robot has probably turned "
                      "since it stood up (in simulation ~13 deg after a few balls); measuring now would make that turn its 'facing the table'. "
                      "Re-measure before the first ball, or type h! if the robot faces the table squarely now", flush=True)
            else:
                self.rec = ([], now + self.seconds, self.perc.n_starts)
                print(f"{self.tag} re-measuring the pelvis heading for {self.seconds:g} s: the robot standing still at home, facing the "
                      "table squarely", flush=True)
        if self.rec is not None:
            if self.perc.n_starts != self.rec[2]:
                self.rec = None
                print(f"{self.tag} heading NOT changed: a ball came during the measurement", flush=True)
                return
            self.rec[0].extend(f for f in frames if f.pelvis_quat is not None)
            if now >= self.rec[1]:
                got, self.rec = self.rec[0], None
                if not got and any(getattr(f, "torso_pos", None) is not None for f in frames):
                    print(f"{self.tag} heading NOT changed: `h` measures the PELVIS rigid body, and only the torso is streamed. A torso "
                          "rigid body's heading comes from its calibration (scripts/deploy/torso_calibration.py)", flush=True)
                    return
                try:
                    B_new, delta, spread = heading_correction(got, self.frame)
                except ValueError as e:
                    print(f"{self.tag} heading NOT changed: {e}", flush=True)
                    return
                print(f"{self.tag} heading correction {delta:+.2f} deg (spread {spread:.2f} deg, {len(got)} frames): turning it in over "
                      f"{self.ramp:g} s", flush=True)
                self.turn = (self.frame.pelvis_rotation, delta, now)
        if self.turn is not None:
            B0, delta, t0 = self.turn
            u = min((now - t0) / self.ramp, 1.0) if self.ramp > 0 else 1.0
            self._apply(turned(B0, u * delta))
            if u >= 1.0:
                self.turn = None
                ok = save_heading(self.path, self.frame.pelvis_rotation, delta)
                print(f"{self.tag} heading corrected by {delta:+.2f} deg" + (f", saved to {self.path}" if ok else
                      f" (NOT saved: no calibration file at {self.path})"), flush=True)


def keep_torso_mount(frame, previous):
    """A table calibration keeps the torso rigid body's mount (torso_calibration.py) of the previous calibration file: it is the
    rigid body's place on the robot, not the table's."""
    d = previous_calibration(previous)
    if d.get("torso_rotation") is not None and not d.get("torso_rough"):
        frame.torso_rotation = np.asarray(d["torso_rotation"], float)
        frame.torso_pivot = None if d.get("torso_pivot") is None else np.asarray(d["torso_pivot"], float)
        return True
    return False


def tracked_share(frames, what):
    """The share of the frames in which a rigid body (what: pelvis | torso) was tracked."""
    return sum(getattr(f, f"{what}_pos", None) is not None for f in frames) / max(len(frames), 1)


def rough_torso_mount(frame, frames):
    """A first torso mount without any pelvis stickers: the robot stands at home upright, its waist straight, facing the table, so torso_link
    has the table's axes and its usual height. Good to a few degrees and centimetres: enough to record the robot with its toes on a line
    (torso_calibration.py --toes, which replaces it), not to play."""
    P, Q = zip(*[frame.pose(f.torso_pos, f.torso_quat) for f in frames if f.torso_pos is not None])
    U, _, Vt = np.linalg.svd(np.sum(Q, axis=0))
    R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    frame.torso_rotation = R.T
    frame.torso_pivot = np.array([0.0, 0.0, TORSO_LINK_Z - float(np.median(np.array(P)[:, 2]))])


def describe_torso(frame, source, say=print):
    if frame.torso_rotation is None:
        say("torso: no torso rigid body mount (a torso rigid body would be taken with Motive's own axes and pivot: run "
            "scripts/deploy/torso_calibration.py before playing with --pose-body torso)", flush=True)
    else:
        B = frame.torso_rotation
        ang = np.degrees(np.arccos(np.clip((np.trace(B) - 1.0) / 2.0, -1.0, 1.0)))
        p = frame.torso_pivot if frame.torso_pivot is not None else np.zeros(3)
        say(f"torso: rigid body mount from {source} ({ang:.1f} deg from Motive's axes, torso_link's origin {np.linalg.norm(p) * 100:.1f} cm "
            "from its pivot)", flush=True)


def describe_pivot(frame, source, say=print):
    if frame.pelvis_pivot is None or not np.any(frame.pelvis_pivot):
        say("pelvis: no pivot offset (Motive's pivot taken as the pelvis origin; the player logs the legs' check)", flush=True)
    else:
        x, y, z = frame.pelvis_pivot
        say(f"pelvis: pivot offset ({x:+.3f}, {y:+.3f}, {z:+.3f}) m in the pelvis axes ({source}): the pelvis origin is that far from "
            "Motive's pivot (--pelvis-pivot 0 0 0 clears it)", flush=True)


def calibrate_frames(frames, a, how, B_kept, say=print):
    """The calibration from recorded frames: the table frame, the pelvis heading (`how`, B_kept: pelvis_heading_from) and what the previous
    file a.out keeps (pivot, torso mount), described and written to a.out. ValueError when the recording does not allow one.
    Without a pelvis rigid body (no pelvis stickers) the torso tells the near edge from the far one, and the torso mount is the previous
    file's or, without one (or with a.recalibrate_torso), a rough one to record torso_calibration.py --toes with."""
    if tracked_share(frames, "pelvis") < 0.5 <= tracked_share(frames, "torso"):
        return calibrate_torso_only(frames, a, B_kept, say)
    if not any(tracked_share(frames, k) >= 0.5 for k in ("pelvis", "torso")):
        raise ValueError(f"the robot is not tracked (pelvis in {tracked_share(frames, 'pelvis'):.0%}, torso in {tracked_share(frames, 'torso'):.0%} "
                         "of the frames): it must stand at home, seen by the cameras, to tell the near edge from the far one")
    frame = calibrate(frames, marker_height=a.marker_height, near_edge_x=config.table()["table"]["near_edge_x"],
                      pelvis_heading_zero=how == "measure")
    frame.pelvis_pivot, source = pelvis_pivot_from(a, previous=a.out)
    rows, bad = frame.report(config.table()["table"])
    say(f"table frame: {frame.describe()}")
    if how == "keep":
        frame.pelvis_rotation = B_kept
        say(f"pelvis: heading correction {np.degrees(np.arctan2(B_kept[1, 0], B_kept[0, 0])):+.1f} deg kept from the previous calibration "
            f"{a.out} (--recalibrate-pelvis to measure it again; or `h` + Enter while running)", flush=True)
    elif frame.pelvis_rotation is not None:
        if frame.pelvis_axis_turn > 1.0:
            say(f"pelvis: the rigid body's axes were turned {frame.pelvis_axis_turn:.0f} deg from the pelvis's (swapped or upside down "
                "in Motive): turned back", flush=True)
        say(f"pelvis: the rigid body's x axis was at {frame.pelvis_heading_deg:+.1f} deg from the table's x axis (spread "
            f"{frame.pelvis_heading_spread:.2f} deg, tilt {frame.pelvis_tilt:.1f} deg); corrected so that the robot as it stands now "
            "faces the table (heading 0)" + ("   <-- the robot moved during the recording: calibrate again"
                                             if frame.pelvis_heading_spread > 1.0 else ""), flush=True)
    describe_pivot(frame, source, say)
    if keep_torso_mount(frame, a.out):
        describe_torso(frame, f"the previous calibration {a.out} (kept)", say)
    return save_calibration(frame, frames, a.out, rows, bad, say)


def calibrate_torso_only(frames, a, B_kept, say=print):
    """calibrate_frames() without a pelvis rigid body."""
    frame = calibrate([dataclasses.replace(f, pelvis_pos=f.torso_pos, pelvis_quat=f.torso_quat) for f in frames], marker_height=a.marker_height,
                      near_edge_x=config.table()["table"]["near_edge_x"])
    frame.pelvis_rotation, frame.pelvis_pivot = B_kept, pelvis_pivot_from(a, previous=a.out)[0]  # (unused without pelvis stickers; kept)
    rows, bad = frame.report(config.table()["table"])
    say(f"table frame: {frame.describe()}; the robot's end of the table told by its torso (no pelvis rigid body)")
    rough = getattr(a, "recalibrate_torso", False) or not keep_torso_mount(frame, a.out)
    if rough:
        rough_torso_mount(frame, frames)
        say(ROUGH_TORSO, flush=True)
    else:
        describe_torso(frame, f"the previous calibration {a.out} (kept; --recalibrate-torso if its stickers or its rigid body in Motive "
                       "changed)", say)
    return save_calibration(frame, frames, a.out, rows, bad, say, **({"torso_rough": True} if rough else {}))


def save_calibration(frame, frames, out, rows, bad, say=print, **more):
    for k, (m, c) in rows.items():
        say(f"  {k:7s} measured {m:.3f} m, table.yaml {c:.3f} m" + ("   <-- OFF by more than 1 cm: check table.yaml" if k in bad else ""))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump({**frame.as_dict(), "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), "n_frames": len(frames), **more}, f, indent=1)
    say(f"-> {out}", flush=True)
    return frame


def do_calibrate(rx, a):
    how, B_kept = pelvis_heading_from(a, previous=a.out)
    print(f"calibration: recording {a.frames} frames on UDP {a.listen} (table markers on, robot at home"
          + (": STANDING STILL, FACING THE TABLE SQUARELY - its pelvis heading is measured" if how == "measure" else
             "; the pelvis heading is kept from the previous calibration" if how == "keep" else "") + ") ...", flush=True)
    frames = record(rx, a.frames, a.timeout)
    if not frames:
        sys.exit(f"no frames on UDP {a.listen}: is the relay (or the simulation) sending?")
    try:
        return calibrate_frames(frames, a, how, B_kept)
    except ValueError as e:
        sys.exit(f"calibration failed: {e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["calibrate", "run"])
    ap.add_argument("--listen", type=int, default=7770, help="UDP port of the raw frames (the relay / the simulation sends there)")
    ap.add_argument("--send", default="127.0.0.1:7780", help="host:port of the player")
    ap.add_argument("--table-frame", default=str(DEFAULT_FRAME), help="run: the calibration file to use")
    ap.add_argument("--out", default=str(DEFAULT_FRAME), help="calibrate: where to write the calibration")
    ap.add_argument("--calibrate-first", action="store_true", help="run: calibrate on the first frames (writes --out), then run")
    ap.add_argument("--frames", type=int, default=720, help="calibrate: frames to record (720 = 3 s at 240 Hz)")
    ap.add_argument("--timeout", type=float, default=60.0, help="calibrate: give up after this long")
    ap.add_argument("--marker-height", type=float, default=0.0)
    ap.add_argument("--keep-pelvis-axes", action="store_true", help="calibrate: take the pelvis rigid body's axes as Motive has them "
                    "(default: the heading correction of the previous calibration, measured once with the robot facing the table)")
    ap.add_argument("--recalibrate-pelvis", action="store_true", help="calibrate: measure the pelvis heading again (robot standing still "
                    "at home, facing the table squarely) instead of keeping the previous calibration's")
    ap.add_argument("--recalibrate-torso", action="store_true", help="calibrate, no pelvis rigid body: forget the previous file's torso mount (the "
                    "stickers or the rigid body in Motive changed) and start from a rough one; then torso_calibration.py --toes")
    ap.add_argument("--pelvis-pivot", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                    help="the pelvis origin seen from Motive's pivot of the pelvis rigid body, pelvis axes, m (run_pingpong.py prints it); "
                    "saved with the calibration and kept by later ones; 0 0 0 clears it")
    ap.add_argument("--noise", type=float, default=0.001, help="m per axis of the cameras (the shot detector's straight-line check)")
    ap.add_argument("--ball", choices=["stickers", "covered"], default="stickers",
                    help="stickers: dot stickers, several markers per ball (a sample needs 3+); covered: one marker at the centre")
    ap.add_argument("--track-weak", action="store_true",
                    help="stickers: let groups of 1-2 stickers (centre 1-2 cm off) help start and follow a shot; they are never sent as ball "
                    "samples (the estimator sees 3+ only)")
    ap.add_argument("--ball-prior", choices=["off", "assist", "feed"], default="off",
                    help="stickers: during a shot, predict the ball's centre from the earlier frames (pingpong/deploy/ball_tracker.py) "
                    "and use it to pick and fit the stickers (implies --track-weak). assist: the samples sent are still stickers-only fits "
                    "of 3+ well-spread stickers; feed: every prediction-assisted centre is sent (comparison only)")
    ap.add_argument("--marker-sigma", type=float, default=0.0085, help="--ball-prior: m per axis of one sticker marker (the lab's ball samples "
                    "scatter ~9 mm per axis at 240 Hz; too small a value throws good stickers away: 3 mm cost 7 points of returns in simulation)")
    ap.add_argument("--clock", choices=["arrival", "motive"], default="arrival",
                    help="capture times of the relay's frames: arrival (arrival minus the relay's age, the default) or motive (Motive's frame "
                    "times + the median offset: no arrival jitter; 2026-11-02 on the robot it put the frames 42 ms late - under study, "
                    "scripts/deploy/clock_probe.py)")
    ap.add_argument("--status-every", type=float, default=2.0)
    ap.add_argument("--publish-data", action="store_true", help="run: also publish to ROS 2 topics /pingpong/* and TF, for rviz2")
    ap.add_argument("--publish-hz", type=float, default=60.0, help="--publish-data: at most this many times a second")
    ap.add_argument("--publish-raw-markers", action="store_true", help="--publish-data: also every unlabeled marker (each sticker, "
                    "stray reflections) as small white dots; default: only the ball's centre")
    a = ap.parse_args()

    rx = MocapReceiver(port=a.listen, map_clock=a.clock == "motive")
    print(f"perception: raw frames on UDP {a.listen}", flush=True)
    if a.mode == "calibrate":
        do_calibrate(rx, a)
        return
    if a.calibrate_first:
        frame = do_calibrate(rx, a)
    else:
        if not Path(a.table_frame).exists():
            sys.exit(f"no table frame at {a.table_frame}: run `calibrate` first (or `run --calibrate-first`)")
        frame = TableFrame.from_dict(json.load(open(a.table_frame)))
        print("table frame:", frame.describe(), f"({a.table_frame})", flush=True)
        if frame.pelvis_rotation is not None:
            B = frame.pelvis_rotation
            print(f"pelvis: heading corrected by {np.degrees(np.arctan2(B[1, 0], B[0, 0])):+.1f} deg (calibrated with the robot facing "
                  "the table)", flush=True)
        else:
            print("pelvis: the rigid body's axes as Motive has them (no heading calibration in this file)", flush=True)
        if a.pelvis_pivot is not None:
            frame.pelvis_pivot = np.array(a.pelvis_pivot, float)
        describe_pivot(frame, "--pelvis-pivot" if a.pelvis_pivot is not None else a.table_frame)
        describe_torso(frame, a.table_frame)
        if previous_calibration(a.table_frame).get("torso_rough"):
            print(ROUGH_TORSO, flush=True)
    det = dict(DETECTOR[a.ball])
    det["line_tol"] = max(det["line_tol"], 4.0 * a.noise)
    if a.ball_prior != "off" and a.ball != "stickers":
        sys.exit("--ball-prior needs --ball stickers")
    perc = Perception(frame, ShotDetector(**det), ball=BallMarkers(a.ball), track_weak=a.track_weak, ball_prior=a.ball_prior,
                      tracker_kw=dict(sigma=a.marker_sigma))
    if a.ball_prior != "off":
        print(f"perception: ball prior {a.ball_prior}: the centre predicted from the earlier frames picks and fits the stickers "
              f"(marker sd {a.marker_sigma * 1000:.1f} mm)", flush=True)
    live = LiveHeading(frame, perc, a.out if a.calibrate_first else a.table_frame)
    print("perception: `h` + Enter re-measures the pelvis heading live (robot standing at home, facing the table squarely)", flush=True)
    print(f"perception: ball {a.ball}: " + ("its markers within one ball diameter are one ball, a sample needs 3 or more "
          "(--ball covered for a ball that is one marker)" if a.ball == "stickers" else "one marker per ball (--ball stickers for dot "
          "stickers)"), flush=True)
    pub = None
    if a.publish_data:
        from pingpong.deploy.ros_viz import RosPublisher

        try:
            pub = RosPublisher(frame, hz=a.publish_hz, raw_markers=a.publish_raw_markers)
        except RuntimeError as e:
            sys.exit(str(e))
        print(f"perception: publishing to ROS 2 at {a.publish_hz:g} Hz: /pingpong/pelvis, /ball, /ball_centre, /table, /markers"
              + (" (+ raw markers)" if a.publish_raw_markers else "") + "; TF optitrack -> "
              "pp_table -> pp_pelvis (rviz2 -d scripts/deploy/pingpong.rviz)", flush=True)
    host, port = a.send.rsplit(":", 1)
    tx = PerceptionSender(host, int(port))
    print(f"perception: sending table-frame messages to {host}:{port}", flush=True)
    t_status, n_last, n_ball, n_pel_last, pel = time.perf_counter(), 0, 0, 0, None
    n_flip_last = n_mirror_last = n_tor_last = 0
    flip_last = {}
    ages = []  # real time: each pelvis message's age when sent (camera capture -> sent by perception) [s]
    world = None
    try:
        while True:
            fr = rx.poll()
            live.update(fr, time.perf_counter())
            for f in fr:
                world = f.world_clock
                ms = perc.process(f)
                if pub is not None:
                    pub.update(f, ms, perc.last_candidates)
                for m in ms:
                    tx.send(m)
                    if m.pelvis_pos is not None and not m.world_clock:
                        ages.append(time.perf_counter() - m.t)
                    n_ball += m.ball is not None
                    if m.pelvis_pos is not None:
                        pel = (m.pelvis_pos, np.degrees(np.arctan2(m.pelvis_R[1, 0], m.pelvis_R[0, 0])))
            if pub is not None:
                pub.publish(time.perf_counter())
            if not fr:
                time.sleep(0.0005)
            now = time.perf_counter()
            if now - t_status >= a.status_every:
                dt = now - t_status
                nf, npel, ntor = perc.n_frames - n_last, perc.n_pelvis - n_pel_last, perc.n_torso - n_tor_last
                flips = {k: v - flip_last.get(k, 0) for k, v in perc.flipped.items() if v > flip_last.get(k, 0)}
                p = f"pelvis ({pel[0][0]:+.2f}, {pel[0][1]:+.2f}, {pel[0][2]:.2f}) m, heading {pel[1]:+.0f} deg" if pel else "no pelvis yet"
                nk = sum(perc.ball_k.values())
                bk = ("" if a.ball != "stickers" or not nk else "; markers per ball sample " + " ".join(
                    f"{k}:{v / nk:.0%}" for k, v in sorted(perc.ball_k.items())))
                tb = ("" if perc.table_offset is None else
                      f"; table {'MOVED ' + format(perc.table_offset * 1000, '.0f') + ' mm: STOP and recalibrate' if perc.table_moved else 'steady (' + format(perc.table_offset * 1000, '.1f') + ' mm)'}")
                print(f"[perception] {nf / dt:5.0f} frames/s ({'simulation world clock' if world else 'real time'}), pelvis seen "
                      f"{npel / max(nf, 1):4.0%}" + (f", torso seen {ntor / max(nf, 1):4.0%}" if perc.n_torso else "") + f"; {p}; shots {perc.n_starts}, ends {perc.ends or '-'}; ball samples sent {n_ball}; "
                      f"raw gaps {rx.n_gap}{bk}{tb}"
                      + (f"; pelvis age at send p50 {np.median(ages) * 1000:.0f} / max {np.max(ages) * 1000:.0f} ms" if ages else "")
                      + (f"; arrival jitter removed p95 {np.percentile(rx.jitter, 95) * 1000:.1f} ms" if rx.jitter and not world else "")
                      + "".join(f"; {k.upper()} UPSIDE DOWN in Motive {v} frames (turned back; fix the rigid body: its z axis must point up)"
                                for k, v in flips.items())
                      + (f"; table reflections dropped {perc.n_mirror - n_mirror_last}" if perc.n_mirror > n_mirror_last else "")
                      + (f"; ball followed through 1-2 stickers {perc.n_weak} frames" if perc.track_weak else "")
                      + (f"; tracker frames {perc.tracker.n_status or '-'}" if perc.tracker is not None else "")
                      + ("" if pub is None else f"; ROS published {pub.n_published}"
                                                         + (f" ({pub.n_errors} errors)" if pub.n_errors else "")), flush=True)
                t_status, n_last, n_pel_last = now, perc.n_frames, perc.n_pelvis
                n_flip_last, n_mirror_last, n_tor_last, flip_last = perc.n_flipped, perc.n_mirror, perc.n_torso, dict(perc.flipped)
                ages = []
                rx.jitter.clear()
    except KeyboardInterrupt:
        pass
    finally:
        rx.close()
        tx.close()
        if pub is not None:
            pub.close()


if __name__ == "__main__":
    main()
