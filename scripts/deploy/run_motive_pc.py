"""Two robots, one program on the MOTIVE PC (Windows or Linux): Motive's stream in, each robot's own clean table-frame stream out.

    Motive -> this -> UDP 7780 -> robot 1's player (RoboJuDo run_pingpong.py: planner + policy)
                   -> UDP 7780 -> robot 2's player

It is natnet_relay.py and run_perception.py in one process, once per robot, with the same code: one connection to Motive, and for each
robot its own table frame (origin at that robot's end, x toward the opponent), pelvis / torso pose, ball and shots. A ball robot 1 hits
leaves robot 1 in its frame and comes at robot 2 in the other, so each player only sees the balls it has to return. What stays on the
robots: the ball estimator, the planner, the policy, and the torso -> pelvis conversion (it needs the robot's own waist angles at the
frame's capture time).

    python scripts/deploy/run_motive_pc.py check                     # what Motive streams: frame rate, rigid bodies by name; sends nothing
    python scripts/deploy/run_motive_pc.py calibrate                 # both robots at home, standing still, facing the table
    python scripts/deploy/run_motive_pc.py calibrate --robot robot_1 # one robot only
    python scripts/deploy/run_motive_pc.py run                       # play (--robot robot_1: one robot only)

The set-up (rigid body names, addresses, calibration files) is configs/hardware/two_robots.yaml (--config).

No pelvis stickers are needed (2026-12-15). `calibrate` gives each robot a ROUGH torso mount at first (the robot taken as standing perfectly
straight and square). It is replaced once per robot by a recording with the robot's TOES ON A LINE: scripts/deploy/torso_calibration.py
<record from the robot> --toes 0.40 --frame calibration/robot_1.json --write, on this PC. Later `calibrate`s keep it; after the stickers or the
rigid body in Motive changed, `calibrate --recalibrate-torso` starts again. With a pelvis rigid body in the set-up (`pelvis: pelvis_1`),
`calibrate` measures its heading, and `h 1` / `h 2` + Enter during `run` measures it again (before the first ball).

`run` refuses to start when the two calibrations do not describe the same table (one is older than the table's last move, or both robots
were calibrated at the same end). A robot that cannot be reached does not stop the other one's stream. Status every 2 s, a line per robot.
`run --view` also sends a copy to scripts/deploy/mujoco_viewer.py (a 3D window on this PC: the table, each robot, the ball); the robots'
streams never wait for it.
`run --record` saves every run in one file, recordings/run_<date>_<time>.ppr: Motive's packets, what each robot was sent, its joint angles and
planned hits and, after the robot has stopped, its own log (pingpong/deploy/recording.py; scripts/deploy/session.py reads it).
Needs Python 3.8+, numpy and PyYAML."""

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists()), None)
if ROOT is None:
    sys.exit(f"{Path(__file__).name}: no pingpong/ package folder above {Path(__file__).resolve().parent} - copy pingpong/, "
             "configs/hardware/ and calibration/ next to scripts/ (the folder layout of this repository)")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from natnet_client import DEFAULT_COMMAND_PORT, NatNetClient  # noqa: E402
from natnet_relay import AXES, ClockCheck, Relay  # noqa: E402
from run_perception import (ROUGH_TORSO, LiveHeading, calibrate_frames, describe_pivot, describe_torso, pelvis_heading_from,  # noqa: E402
                            tracked_share)

from pingpong import config  # noqa: E402
from pingpong.deploy.ball_markers import DETECTOR, KINDS, BallMarkers  # noqa: E402
from pingpong.deploy.ball_picture import BallPicture  # noqa: E402
from pingpong.deploy.mocap import MocapFrame  # noqa: E402
from pingpong.deploy.perception import JOINTS_MAGIC, Perception, PerceptionSender  # noqa: E402
from pingpong.deploy.recording import OFFER_MAGIC, LogFetcher, Recorder, TerminalLines, code_version  # noqa: E402
from pingpong.deploy.shot_detector import ShotDetector  # noqa: E402
from pingpong.deploy.table_frame import TableFrame  # noqa: E402
from pingpong.deploy.view_link import PORT as VIEW_PORT  # noqa: E402
from pingpong.deploy.view_link import ViewSender  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "hardware" / "two_robots.yaml"
MOTIVE_KEYS = dict(server="127.0.0.1", client="127.0.0.1", command_port=DEFAULT_COMMAND_PORT, up="y", table="table", latency=0.012)
TOP_KEYS = dict(ball="stickers", ball_min_stickers=2, marker_height=0.0, noise=0.001)
# ball_min_stickers (ball: stickers): how many stickers of the ball a frame must show. 2 since 2026-12-16 (3 before): over 200 simulated flights the same
# predicted arrival when the ball is seen well; when it blinks (45 % of the stickers lost) it is found 1.5-2 x sooner and 2 balls missed, not 26. One
# sticker alone is up to 2 cm off the centre and any stray reflection looks like it
ROBOT_KEYS = dict(torso="", pelvis="", player=None, source="", calibration=None)
MAX_FRAME_MISMATCH = 0.02  # m: the two robots' calibrations may place the table this far apart


class SetupError(ValueError):
    """Something in the set-up (the file, the calibrations, the addresses) is wrong: said in one line, without a traceback."""


def filled(given, defaults, where):
    """The defaults with what the file gives; an unknown key is an error (a misspelt one would otherwise do nothing, silently)."""
    given = dict(given or {})
    unknown = sorted(set(given) - set(defaults))
    if unknown:
        raise SetupError(f"{where}: unknown {', '.join(unknown)} (known: {', '.join(defaults)})")
    return {**defaults, **given}


def load_config(path):
    """two_robots.yaml -> (motive, top, {name: robot}); SetupError with what is wrong."""
    d = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    motive, robots = filled(d.pop("motive", None), MOTIVE_KEYS, "motive"), d.pop("robots", None) or {}
    top = filled(d, TOP_KEYS, "the top level")
    if motive["up"] not in AXES:
        raise SetupError(f"motive: up {motive['up']!r} is not {' or '.join(AXES)}")
    if top["ball"] not in KINDS:
        raise SetupError(f"ball {top['ball']!r} is not {' or '.join(KINDS)}")
    if top["ball_min_stickers"] not in (2, 3, 4):
        raise SetupError(f"ball_min_stickers {top['ball_min_stickers']!r} is not 2, 3 or 4")
    if not robots:
        raise SetupError("no robots")
    out, used = {}, {}
    for name, r in robots.items():
        r = filled(r, ROBOT_KEYS, f"robots: {name}")
        if not r["torso"] and not r["pelvis"]:
            raise SetupError(f"{name}: no torso and no pelvis rigid body")
        if not r["calibration"]:
            raise SetupError(f"{name}: no calibration file")
        host, _, port = str(r["player"] or "").rpartition(":")
        if not host or not port.isdigit():
            raise SetupError(f"{name}: player {r['player']!r} is not host:port")
        r["address"] = (host, int(port))
        r["calibration"] = str(p if (p := Path(r["calibration"])).is_absolute() else ROOT / p)
        # two robots sharing a rigid body, a calibration file or an address: one would play with the other's data
        for what, v in (("torso", r["torso"]), ("pelvis", r["pelvis"]), ("calibration", r["calibration"]), ("player", (r["address"], r["source"]))):
            if v and used.setdefault((what, v), name) != name:
                raise SetupError(f"{used[(what, v)]} and {name} have the same {what}: {v if what != 'player' else r['player']}")
        out[name] = r
    return motive, top, out


class Robot:
    """One robot's share of a Motive frame: its rigid bodies, its table frame, its ball and shots, its player's address."""

    def __init__(self, name, number, r, motive, top):
        self.name, self.number, self.r, self.top = name, number, r, top  # number: its place in the set-up (`h 1`, `h 2`)
        self.relay = Relay(r["pelvis"], motive["table"], motive["up"], motive["latency"], torso_name=r["torso"])
        self.perc = self.live = self.tx = None
        self.rough = False  # its torso mount is the rough first one: the toes have not been on the line yet
        self.keys = queue.Queue()
        self.n_send_errors, self.send_error = 0, ""
        self.ages, self.pose, self.n_ball, self._last = [], None, 0, {}

    def say(self, text, flush=True):
        print(f"[{self.name}] {text}", flush=flush)

    def raw(self, fr, t_rx):
        """The frame as run_perception.py would get it from the relay, without the UDP hop between them."""
        t_motive, pos, quat, table, markers, lat = self.relay.convert(fr)
        return MocapFrame(t=t_rx - lat, pelvis_pos=pos, pelvis_quat=quat, markers=markers, seq=fr.number, t_arrival=t_rx, table_markers=table,
                          t_src=t_motive, torso_pos=self.relay.torso[0], torso_quat=self.relay.torso[1])

    # ---- playing ----------------------------------------------------------------------------------------------------------
    def start(self):
        """Load the calibration, start the perception and the sender."""
        self.load()
        host, port = self.r["address"]
        try:
            self.tx = PerceptionSender(host, port, source=self.r["source"])
        except OSError as e:
            raise SetupError(f"{self.name}: cannot send from {self.r['source']} ({e}): is `source` this PC's address on the cable to that robot?")
        self.say(f"sending to {host}:{port}" + (f" from {self.r['source']}" if self.r["source"] else ""))

    def load(self):
        """The calibration and the perception only: nothing can be sent (session.py --play)."""
        path = self.r["calibration"]
        if not Path(path).exists():
            raise SetupError(f"{self.name}: no calibration at {path}: run `calibrate` first")
        d = json.loads(Path(path).read_text())
        frame = TableFrame.from_dict(d)
        self.say(f"table frame: {frame.describe()} ({path})")
        T = config.table()["table"]
        if frame.width is not None and abs(frame.width - T["width"]) > 0.2:  # (made before calibrate() refused a robot beside the table)
            raise SetupError(f"{self.name}: its calibration has the table turned by 90 deg ({frame.width:.2f} m wide): the robot stood beside the long "
                             f"side. Stand it behind a short side and run `calibrate --robot {self.name}` again")
        if self.r["pelvis"]:
            describe_pivot(frame, path, self.say)
        self.rough = bool(self.r["torso"] and (d.get("torso_rough") or frame.torso_rotation is None))
        if self.rough:
            self.say(ROUGH_TORSO)
        elif self.r["torso"]:
            describe_torso(frame, path, self.say)
        det = dict(DETECTOR[self.top["ball"]])
        det["line_tol"] = max(det["line_tol"], 4.0 * self.top["noise"])
        self.perc = Perception(frame, ShotDetector(**det), ball=BallMarkers(self.top["ball_min_stickers"] if self.top["ball"] == "stickers" else self.top["ball"]))
        self.live = LiveHeading(frame, self.perc, path, keys=self.keys, tag=f"[{self.name}]")

    def play(self, fr, t_rx, view=None):
        """One frame to this robot's player (view: (ViewSender, this robot's index)). Returns the raw frame."""
        f = self.raw(fr, t_rx)
        self.live.update([f], t_rx)
        for m in self.perc.process(f):
            try:
                self.tx.send(m)
            except OSError as e:  # its cable is out, its computer is off: the other robot's stream goes on
                self.n_send_errors, self.send_error = self.n_send_errors + 1, str(e)
            self.n_ball += m.ball is not None
            if view is not None:
                view[0].message(view[1], m)
            body = "torso" if m.torso_pos is not None else "pelvis"
            p, R = (m.torso_pos, m.torso_R) if body == "torso" else (m.pelvis_pos, m.pelvis_R)
            if p is not None:
                self.pose = (body, p, np.degrees(np.arctan2(R[1, 0], R[0, 0])))
                self.ages.append(time.perf_counter() - m.t)
        return f

    def note(self):
        """What the viewer writes next to the robot's name when something is wrong."""
        T = config.table()["table"]
        if self.perc.table_moved:
            return "TABLE MOVED"
        if self.rough:
            return "ROUGH torso mount"
        return "ON THE OTHER SIDE" if self.pose is not None and self.pose[1][0] > T["near_edge_x"] + T["length"] / 2 else ""

    def status(self):
        """One line on the time since the last call."""
        p, now = self.perc, {}
        for k, v in (("frames", p.n_frames), ("pelvis", p.n_pelvis), ("torso", p.n_torso), ("flips", p.n_flipped), ("errors", self.n_send_errors)):
            now[k], self._last[k] = v - self._last.get(k, 0), v
        n = max(now["frames"], 1)
        s = []
        if self.r["torso"]:
            s.append(f"torso seen {now['torso'] / n:.0%}")
        if self.r["pelvis"] and (now["pelvis"] or not self.r["torso"]):
            s.append(f"pelvis seen {now['pelvis'] / n:.0%}")
        if self.pose is None:
            s.append("NO POSE YET: its rigid body is not tracked")
        else:
            body, q, h = self.pose
            T = config.table()["table"]
            s.append(f"{body} at ({q[0]:+.2f}, {q[1]:+.2f}, {q[2]:.2f}) m, heading {h:+.0f} deg"
                     + (" (ROUGH torso mount: do not play yet)" if self.rough and body == "torso" else ""))
            if q[0] > T["near_edge_x"] + T["length"] / 2:
                s.append("ON THE OTHER SIDE OF THE TABLE: are the two robots' rigid body names swapped?")
        s.append(f"balls coming {p.n_starts}, ended {' '.join(f'{k}:{v}' for k, v in p.ends.items()) or '-'}, samples {self.n_ball}")
        if p.ball_k and self.top["ball"] == "stickers":
            s.append(f"stickers per sample {sum(k * v for k, v in p.ball_k.items()) / max(sum(p.ball_k.values()), 1):.1f}")
        if p.table_offset is not None:
            s.append(f"table {'MOVED ' if p.table_moved else 'steady '}{p.table_offset * 1000:.1f} mm" + (": STOP and calibrate" if p.table_moved else ""))
        if self.ages:
            s.append(f"age when sent p50 {np.median(self.ages) * 1000:.1f} / max {np.max(self.ages) * 1000:.1f} ms")
            self.ages = []
        if now["flips"]:
            s.append(f"upside down in Motive {now['flips']} times (turned back)")
        if now["errors"]:
            s.append(f"NOT REACHING THE ROBOT: {now['errors']} messages not sent ({self.send_error})")
        self.say("; ".join(s))


def frames_mismatch(F1, F2):
    """How far apart two robots' table frames place the same points of the table [m] (largest): 0 when they are the same table seen from its
    two ends. Robot 2's frame is robot 1's turned by 180 deg about the table's middle."""
    T = config.table()["table"]
    x0, L, hw, h = T["near_edge_x"], T["length"], T["width"] / 2, T["height"]
    P = np.array([[x0 + a * L, b * hw, h] for a in (0.0, 1.0) for b in (-1.0, 1.0)])
    Q = np.array([[2 * x0 + L - x, -y, z] for x, y, z in P])
    world = lambda F, X: F.origin + X @ F.R.T  # noqa: E731
    return float(np.linalg.norm(world(F1, P) - world(F2, Q), axis=1).max())


def compare_frames(robots):
    """With two robots: (metres, sentence). None with one."""
    if len(robots) != 2:
        return None
    a, b = robots
    e = frames_mismatch(a.perc.frame, b.perc.frame)
    return e, f"{a.name} and {b.name} " + (f"agree on the table (within {e * 1000:.1f} mm)" if e <= MAX_FRAME_MISMATCH else
                                          f"do NOT agree on the table: {e:.3f} m apart. Calibrate both again, each robot at its own end "
                                          "(the table moved between the calibrations, or both were calibrated at the same end)")


class Keys:
    """`h 1` / `h! 2` / `h robot_1` typed in this terminal -> that robot's LiveHeading."""

    def __init__(self, robots, typed=None):
        self.robots, self.typed = robots, typed  # typed: also handed every line typed (the recording's terminal lines)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            if self.typed is not None and line.strip():
                self.typed(line)
            self.route(line)

    def route(self, line):
        w = line.strip().lower().split()
        if not w:
            return
        who = [r for r in self.robots if len(w) > 1 and w[1] in (str(r.number), r.name.lower())]
        if len(w) == 1 and len(self.robots) == 1:
            who = self.robots
        if w[0] not in ("h", "h!") or len(w) > 2 or not who:
            print("commands: " + ", ".join(f"`h {r.number}` re-measures {r.name}'s pelvis heading" for r in self.robots), flush=True)
            return
        who[0].keys.put(w[0])


class Stream:
    """The one connection to Motive: frames with their arrival time, the clock check, and which rigid bodies Motive has."""

    def __init__(self, motive):
        self.nn = NatNetClient(motive["server"], motive["client"], int(motive["command_port"]))
        self.clock, self.n = ClockCheck(), 0
        self.where = f"{motive['server']}:{motive['command_port']}"

    def __enter__(self):
        try:
            self.nn.open()
        except OSError as e:
            sys.exit(f"cannot open a socket on {self.nn.client_ip or 'any address'} ({e}): motive.client must be this PC's own address "
                     "(127.0.0.1 with Motive's Local Interface on loopback)")
        return self

    def __exit__(self, *exc):
        self.nn.close()

    def frames(self):
        raw = (lambda: time.clock_gettime(time.CLOCK_MONOTONIC_RAW)) if hasattr(time, "CLOCK_MONOTONIC_RAW") else (lambda: None)
        for fr in self.nn.frames():
            t = time.perf_counter()
            self.n += 1
            said = self.clock.add(fr.timestamp, t, raw())
            if said:
                print(said.replace("natnet_relay: ", "", 1), flush=True)
            yield fr, t

    def names(self):
        return sorted(self.nn.rigid_body_names.values())

    def version(self):
        return f"{self.nn.server_name or 'Motive'} (NatNet {self.nn.natnet_version[0]}.{self.nn.natnet_version[1]})" if self.nn.version_known else "Motive"


def missing_bodies(names, table, robots, kinds):
    """The configured rigid bodies Motive does not have."""
    want = [("table", table)] + [(f"{r.name}'s {k}", r.r[k]) for r in robots for k in kinds]
    return [f"{what} {n!r}" for what, n in want if n and n not in names]


def check(stream, motive, robots, seconds):
    seen, unl, t0, n0, t_last = {}, 0, None, 0, 0.0
    print(f"check: listening to Motive at {stream.where} for {seconds:g} s; nothing is sent to the robots", flush=True)
    for fr, t in stream.frames():
        t0 = t if t0 is None else t0
        for rb in fr.rigid_bodies:
            seen[rb.name or f"id {rb.id}"] = seen.get(rb.name or f"id {rb.id}", 0) + bool(rb.tracking_valid)
        unl += sum((m.unlabeled or m.model_id == 0) and not m.occluded for m in fr.markers)
        n0, t_last = n0 + 1, t
        if t - t0 >= seconds:
            break
    rate = (n0 - 1) / max(t_last - t0, 1e-9)
    print(f"{stream.version()}: {rate:.0f} frames/s, {stream.nn.bad_packets} packets not understood, {unl / n0:.1f} unlabeled markers per frame")
    for k in sorted(seen):
        print(f"  {k:16s} tracked in {seen[k] / n0:.0%} of the frames")
    gone = missing_bodies(stream.names(), motive["table"], robots, ("torso", "pelvis"))
    print("every rigid body of the set-up is there" if not gone else "NOT in Motive: " + ", ".join(gone)
          + " (a pelvis rigid body is optional: `pelvis: \"\"` in the set-up if there are no pelvis stickers)", flush=True)
    return 0 if not gone else 1


def calibrate(stream, motive, top, robots, a):
    todo = []
    for r in robots:
        ns = SimpleNamespace(out=r.r["calibration"], marker_height=top["marker_height"], pelvis_pivot=a.pelvis_pivot, keep_pelvis_axes=False,
                             recalibrate_pelvis=a.recalibrate_pelvis, recalibrate_torso=a.recalibrate_torso)
        how, kept = pelvis_heading_from(ns, previous=ns.out)
        r.say("calibrating: stand it at home" + (
            ", still, upright, facing the table" if not r.r["pelvis"] else
            ", STANDING STILL, FACING THE TABLE SQUARELY - its pelvis heading is measured" if how == "measure" else
            "; its pelvis heading is kept from the previous calibration"))
        todo.append((r, ns, how, kept, []))
    t_say = time.perf_counter()
    for fr, t in stream.frames():
        for r, _, _, _, got in todo:
            got.append(r.raw(fr, t))
        n = len(todo[0][4])
        if t - t_say > 1.0:
            t_say = t
            print(f"  recording: {n} / {a.frames} frames", flush=True)
        if n >= a.frames:
            break
    gone = missing_bodies(stream.names(), motive["table"], [r for r, _, _, _, got in todo if tracked_share(got, "torso") < 0.5], ("torso", "pelvis"))
    if gone:
        print("NOT in Motive: " + ", ".join(gone) + f" (it has: {', '.join(stream.names()) or 'no rigid body'})", flush=True)
    failed = []
    for r, ns, how, kept, got in todo:
        try:
            r.perc = SimpleNamespace(frame=calibrate_frames(got, ns, how, kept, r.say))
        except ValueError as e:
            failed.append(r.name)
            r.say(f"calibration FAILED, its file is unchanged: {e}")
    same = None if failed else compare_frames(robots)
    if same:
        print(same[1], flush=True)
        if same[0] > MAX_FRAME_MISMATCH:
            return 1
    return 1 if failed else 0


def recorder(robots, a, terminal=None):
    """--record: the Recorder, with every robot's link tied to it; terminal: this program's TerminalLines (they go into the files)."""
    version = code_version(ROOT)

    def meta():  # (read when a file begins: the calibration may have been corrected meanwhile)
        return dict(setup=Path(a.config).read_text(encoding="utf-8"), calibration={r.name: json.loads(Path(r.r["calibration"]).read_text()) for r in robots},
                    numbers=[r.number for r in robots], args=sys.argv[1:], version=version)

    rec = Recorder(a.record, [r.name for r in robots], meta, say=lambda s: print(s, flush=True), terminal=terminal)
    for i, r in enumerate(robots):
        fetch = LogFetcher(rec, i, r.r["address"][0], r.r["source"])

        def on_reply(b, i=i, fetch=fetch):
            if b[:4] == JOINTS_MAGIC:
                rec.answer(i, b)
            elif b[:4] == OFFER_MAGIC:
                fetch.offered(b)

        r.tx.on_sent, r.tx.on_reply, r.tx.want_log = (lambda b, i=i: rec.sent(i, b)), on_reply, True
    print(f"recording: one file per run in {rec.folder}, from the moment a robot's player starts (start it with --log)", flush=True)
    return rec


def run(stream, motive, robots, a, terminal=None):
    for r in robots:
        r.start()
    same = compare_frames(robots)
    if same:
        if same[0] > MAX_FRAME_MISMATCH:
            raise SetupError(same[1])
        print(same[1], flush=True)
    if len(robots) < 2:
        print(f"{robots[0].name} only (--robot)", flush=True)
    Keys(robots, terminal.typed if terminal is not None else None)
    if any(r.r["pelvis"] for r in robots):
        print("type " + " / ".join(f"`h {r.number}`" for r in robots if r.r["pelvis"]) + " + Enter to re-measure a robot's pelvis heading (at "
              "home, facing the table squarely, before the first ball)", flush=True)
    view = None
    if a.view:
        host, _, port = a.view.rpartition(":")
        view = ViewSender(host or "127.0.0.1", int(port), [r.perc.frame for r in robots], [r.name for r in robots])
        picture = BallPicture([r.perc for r in robots])
        print(f"a copy for the viewer goes to {a.view} whenever scripts/deploy/mujoco_viewer.py is running", flush=True)
    rec = recorder(robots, a, terminal) if a.record else None
    try:
        play(stream, motive, robots, a, view, picture if view else None, rec)
    finally:
        if rec:
            rec.close()


def play(stream, motive, robots, a, view, picture, rec):
    t_status, n_last, busy, told = time.perf_counter(), 0, [], False
    for fr, t in stream.frames():
        raw = [r.play(fr, t, (view, i) if view else None) for i, r in enumerate(robots)]
        # (after both robots' messages are out)
        want = bool(rec or (view and view.connected))
        for i, r in enumerate(robots):
            r.tx.want_joints = want
            j = r.tx.replies() if want else None
            if j is not None and view:
                view.joints(i, j, t)
        if rec:
            rec.frame(t, fr.packet, stream.nn.natnet_version, stream.nn.rigid_body_names)
        if view:
            view.frame(raw[0], picture.step(raw[0].t) if view.connected else None, t)
        now = time.perf_counter()
        busy.append(now - t)
        if now - t_status >= a.status_every:
            gone = missing_bodies(stream.names(), motive["table"], robots, ("torso",)) if stream.names() else []
            if gone and not told:
                print("NOT in Motive: " + ", ".join(gone) + f" (it has: {', '.join(stream.names())})", flush=True)
            told = bool(gone)
            c = stream.clock.rate
            print(f"[motive] {(stream.n - n_last) / (now - t_status):.0f} frames/s from {stream.version()}"
                  + (f"; clock {c:+.1%}" if c is not None else "") + f"; work per frame p50 {np.median(busy) * 1000:.1f} / max "
                  f"{np.max(busy) * 1000:.1f} ms; packets not understood {stream.nn.bad_packets}", flush=True)
            for i, r in enumerate(robots):
                r.status()
                if view:
                    view.notes[i] = r.note()
            t_status, n_last, busy = now, stream.n, []


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["check", "calibrate", "run"])
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="the set-up (default: configs/hardware/two_robots.yaml)")
    ap.add_argument("--robot", action="append", default=None, help="only this robot (its name in the set-up)")
    ap.add_argument("--frames", type=int, default=720, help="calibrate: frames to record")
    ap.add_argument("--recalibrate-pelvis", action="store_true", help="calibrate: measure the pelvis heading again instead of keeping the "
                    "previous calibration's (robot standing still at home, facing the table squarely)")
    ap.add_argument("--recalibrate-torso", action="store_true", help="calibrate: forget the torso mount (the torso's stickers or its rigid "
                    "body in Motive changed) and start from a rough one; then the toes on the line again")
    ap.add_argument("--pelvis-pivot", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"), help="calibrate, one --robot: the pelvis "
                    "origin seen from Motive's pivot (as in run_perception.py); kept by later calibrations")
    ap.add_argument("--seconds", type=float, default=5.0, help="check: how long to listen")
    ap.add_argument("--status-every", type=float, default=2.0)
    ap.add_argument("--view", nargs="?", const=f"127.0.0.1:{VIEW_PORT}", default=None, metavar="HOST:PORT", help="run: also send a copy to "
                    "scripts/deploy/mujoco_viewer.py (default %(const)s, this PC)")
    ap.add_argument("--record", nargs="?", const=str(ROOT / "recordings"), default=None, metavar="FOLDER", help="run: save every run in one file in "
                    "this folder (default: recordings/ next to scripts/), the robot's own log included (its player needs --log), and this terminal's lines")
    a = ap.parse_args(argv)
    terminal = TerminalLines().install() if a.mode == "run" and a.record else None  # first: the start's lines go into the recording too
    robots = []
    try:
        motive, top, conf = load_config(a.config)
        for n in a.robot or []:
            if n not in conf:
                raise SetupError(f"--robot {n}: the set-up has {', '.join(conf)}")
        robots = [Robot(n, i + 1, r, motive, top) for i, (n, r) in enumerate(conf.items()) if not a.robot or n in a.robot]
        if a.pelvis_pivot is not None and len(robots) != 1:
            raise SetupError("--pelvis-pivot belongs to one robot: give --robot too")
        with Stream(motive) as stream:
            if a.mode == "check":
                return check(stream, motive, robots, a.seconds)
            if a.mode == "calibrate":
                return calibrate(stream, motive, top, robots, a)
            run(stream, motive, robots, a, terminal)
    except KeyboardInterrupt:
        return 0
    except (SetupError, FileNotFoundError, yaml.YAMLError) as e:
        sys.exit(f"run_motive_pc: {e}")
    finally:
        for r in robots:
            if r.tx is not None:
                r.tx.close()
        if terminal is not None:
            terminal.uninstall()
    return 0


if __name__ == "__main__":
    sys.exit(main())
