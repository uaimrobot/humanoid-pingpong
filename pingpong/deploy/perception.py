"""Perception: OptiTrack's raw frames -> what the table-tennis player needs, in the TABLE frame. The player never sees OptiTrack.

    perc = Perception(table_frame)                      # TableFrame: from calibration (calibration.py / scripts/deploy/run_perception.py)
    for f in raw_frames:                                # MocapFrame (mocap.py): pelvis rigid body + unlabeled markers, OptiTrack frame
        for m in perc.process(f):                       # PerceptionMsg: one per raw frame (+ the buffered samples when a shot starts)
            send(m) / runtime.on_perception(m)

A PerceptionMsg holds, all in the table frame and stamped with the capture time:
    pelvis      position and rotation of the pelvis (None when the rigid body is not seen in that frame)
    torso       (2026-12-11) position and rotation of torso_link from a torso rigid body (None when there is none / it is not seen):
                the player turns it into the pelvis's with the waist angles (torso_pose.py, RuntimeConfig.pose_body = "torso")
    ball        a sample of the INCOMING ball (None otherwise): the centre of the markers the shot detector follows, from the shot's
                start (a stickered ball's several markers are one ball: ball_markers.py)
    shot_id     which shot; event START (the shot's first sample: its time is the shot's origin) / END (with the reason: turned = our
                hit, lost, floor, behind, timeout, stalled)
    src_seq     the raw frame it came from (a simulation runs perception and the player in lockstep on it)

The wire format (PPTF, little endian), one datagram per message:
    header  magic "PPTF" | seq u32 | src_seq u32 | t_src f64 | age f32 | flags u8 (bit 0 pelvis, 1 ball, 2 start, 3 end, 4 world clock)
            | end reason u8 | shot_id u32 (flags bit 5: torso)
    pelvis  position 3 x f64, quaternion x y z w 4 x f64 (table frame)       ball  position 3 x f64 (table frame)
    torso   (last) position 3 x f64, quaternion x y z w 4 x f64 (table frame): a receiver older than it sees no torso
Timestamps as in mocap.py: on the real robot `age` (capture to send, on the perception computer's clock) and the receiver's arrival
time; in a simulation `t_src` on the world clock.
"""

from __future__ import annotations

import json
import select
import socket
import struct
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from pingpong.deploy.ball_markers import BallMarkers
from pingpong.deploy.mocap import MocapReceiver
from pingpong.deploy.shot_detector import ShotDetector
from pingpong.deploy.table_frame import mat_to_quat_xyzw, quat_xyzw_to_mat

START, END = 1, 2
MIRROR_MARGIN = 0.015  # m below the table top: a real sticker at the bounce sits AT the top (+-5.5 mm of noise), a mirror image of one
# higher up does not
TABLE_MOVED = 0.005  # m: a table rigid body this far from its calibrated place has moved (recalibrate)
END_REASONS = ("", "turned", "lost", "floor", "behind", "timeout", "stalled")
MAGIC = b"PPTF"
HEADER = struct.Struct("<4sIIdfBBI")


@dataclass
class PerceptionMsg:
    t: float  # capture time (the receiver's clock on a robot; the world clock in a simulation)
    pelvis_pos: np.ndarray | None = None  # table frame
    pelvis_R: np.ndarray | None = None  # table frame <- pelvis
    ball: np.ndarray | None = None  # table frame
    shot_id: int = 0
    event: int = 0  # START, END or 0
    end_reason: str = ""
    src_seq: int = 0
    t_arrival: float = 0.0  # when it reached the player (same clock as t)
    seq: int = 0
    world_clock: bool = False
    t_src: float = 0.0  # the sender's capture time on its own clock (MocapReceiver's ClockMap puts it on this one without jitter)
    torso_pos: np.ndarray | None = None  # table frame: torso_link
    torso_R: np.ndarray | None = None  # table frame <- torso_link
    want_joints: bool = False  # the sender has a viewer open and would like the robot's joint angles back (encode_joints)
    want_log: bool = False  # the sender is recording and would like the player's log when it ends (recording.offer_log)
    reply: tuple | None = None  # (socket, address) to send them to: the way the message came


class Perception:
    def __init__(self, frame, detector=None, pelvis_mount=None, ball=None, track_weak=False, ball_prior="off", tracker_kw=None,
                 torso_mount=None):
        """frame: TableFrame; detector: a ShotDetector (default settings otherwise); pelvis_mount: TableFrame.pose()'s pivot_offset /
        body_rotation for a pelvis rigid body whose pivot is not at the pelvis origin; ball: which markers are one ball, and its
        centre: a BallMarkers, or the kind of ball ("covered": one marker, the default; "stickers": dot stickers). track_weak: a
        stickered ball seen with fewer stickers than a sample needs (its centre 1-2 cm off) still helps the shot detector start and
        follow the ball - bridging thin camera coverage - but is never sent as a ball sample (the estimator sees only good ones).
        ball_prior (stickered ball; implies track_weak): during a shot a BallTracker (ball_tracker.py, tracker_kw its options) predicts
        the centre at each frame, picks the ball's markers by it and fits them with it as the prior; "off" (default): not used;
        "assist": the ball samples are the stickers-only fits of the strong frames (independent measurements), the prior-fitted
        centres of the weak frames follow the ball; "feed": every prior-fitted centre is a ball sample (they share the earlier frames'
        information: the comparison case, not for the robot)."""
        self.frame, self.det = frame, detector or ShotDetector()
        self.ball = ball if isinstance(ball, BallMarkers) else BallMarkers(ball or "covered")
        if ball_prior not in ("off", "assist", "feed"):
            raise ValueError(f"ball_prior: off, assist or feed, not {ball_prior!r}")
        self.ball_prior = ball_prior
        self.tracker = None
        self.last_track = None  # the tracker's TrackStep of the last frame (None outside a shot)
        if ball_prior != "off":
            from pingpong.deploy.ball_tracker import BallTracker

            self.tracker = BallTracker(self.ball, **dict(tracker_kw or {}))
            track_weak = True
        self.ball_k = {}  # markers per ball sample sent: {k: count} (a stickered ball: how many stickers OptiTrack sees)
        self.last_ball_k = 0  # ... of the last one
        self.last_candidates = (np.zeros((0, 3)), np.zeros(0, int))
        self.last_points = np.zeros((0, 3))  # the last frame's unlabeled markers, table frame
        self.track_weak = bool(track_weak) and self.ball.min_markers > 1
        self.n_weak = 0  # frames the ball was followed through a weak candidate only (no sample sent)
        # calibrated: the heading with the robot facing the table, the pivot from the legs (TableFrame.pelvis_mount); given ones win
        self.pelvis_mount = {**(frame.pelvis_mount() if hasattr(frame, "pelvis_mount") else {}), **dict(pelvis_mount or {})}
        # a torso rigid body -> torso_link (TableFrame.torso_mount, scripts/deploy/torso_calibration.py); given ones win
        self.torso_mount = {**(frame.torso_mount() if hasattr(frame, "torso_mount") else {}), **dict(torso_mount or {})}
        self.n_torso = 0
        self.shot_id = 0
        self.n_frames = self.n_pelvis = self.n_starts = 0
        self.ends = {}
        self._last_t, self.n_restarts = None, 0  # restarts: the world clock went back (a new simulation): the shot detector starts afresh
        self._table_seen = {}  # reference index -> deque of its positions (table frame) over the last frames
        self.table_offset = None  # how far the table's markers sit from their calibrated places (averaged over ~1 s, median over the
        # markers) [m]: None without a table rigid body; above TABLE_MOVED the table has moved
        # the table top as a mirror: markers below it, over it, are reflections (the lab's glossy table, 2026-11-02: the tracker followed
        # a ball's mirror image down at the bounce and lost the ball); none without the table's size
        from pingpong import config

        T = config.table()["table"]
        self._top = None if getattr(frame, "table_height", None) is None else (
            T["near_edge_x"], T["near_edge_x"] + (frame.length or T["length"]), 0.5 * (frame.width or T["width"]), frame.table_height)
        self.n_mirror = 0  # markers dropped as reflections
        # Motive solving the pelvis rigid body upside down (2026-11-02: 16 of 42 balls, a symmetric marker set): turned back
        self._fwd = {}  # rigid body -> its last upright x axis (table frame)
        self.n_flipped = 0
        self.flipped = {}  # rigid body -> its upside-down solves turned back

    @property
    def table_moved(self):
        return self.table_offset is not None and self.table_offset > TABLE_MOVED

    def reset(self):
        self.det.reset()
        if self.tracker is not None:
            self.tracker.stop()

    def _no_mirror(self, P):
        """Markers (table frame) without the table top's reflections: below the top, over it (a real marker is never there)."""
        if self._top is None or not len(P):
            return P
        x0, x1, hw, h = self._top
        bad = (P[:, 0] > x0) & (P[:, 0] < x1) & (np.abs(P[:, 1]) < hw) & (P[:, 2] < h - MIRROR_MARGIN)
        self.n_mirror += int(bad.sum())
        return P[~bad]

    def _pelvis(self, p_rb, q_rb):
        """The pelvis pose (table frame) of the pelvis rigid body, with Motive's upside-down solves turned back. A symmetric marker set
        can be solved rotated by 180 deg about one of the rigid body's own axes (2026-11-02, 16 of 42 balls: the pelvis came out upside
        down, its pivot offset then pushed the pelvis 5 cm down instead of 2.5 cm up and the paddle appeared on the wrong side). The robot
        is never upside down, so an up axis pointing down is such a solve; of the three turns the upright one whose heading is nearest
        the last upright pose's is taken (the pivot offset follows the corrected rotation)."""
        return self._upright(p_rb, q_rb, self.pelvis_mount, "pelvis")

    def _upright(self, p_rb, q_rb, mount, key):
        """A rigid body's pose (table frame) with its mount, an upside-down solve turned back (see _pelvis; the torso is never upside
        down either)."""
        pos, R = self.frame.pose(p_rb, q_rb, **mount)
        if R[2, 2] >= 0.0:
            self._fwd[key] = R[:, 0].copy()
            return pos, R
        Rrb = quat_xyzw_to_mat(q_rb)
        fwd = self._fwd.get(key, R[:, 0])
        best = None
        for F in (np.diag([1.0, -1.0, -1.0]), np.diag([-1.0, 1.0, -1.0]), np.diag([-1.0, -1.0, 1.0])):
            c = self.frame.pose(p_rb, mat_to_quat_xyzw(Rrb @ F), **mount)
            score = (c[1][2, 2] >= 0.0, c[1][:, 0] @ fwd)
            if best is None or score > best[0]:
                best = (score, c)
        self.n_flipped += 1
        self.flipped[key] = self.flipped.get(key, 0) + 1
        return best[1]

    def process(self, f):
        """One raw frame -> PerceptionMsgs (the last one carries this frame's pelvis)."""
        self.n_frames += 1
        if self._last_t is not None and f.t < self._last_t - 0.5:  # the clock went back: a new simulation started (a robot's never does)
            self.det.reset()
            self.n_restarts += 1
        self._last_t = f.t
        if f.table_markers is not None and self.frame.ref_markers is not None:  # a table rigid body: is the table where it was calibrated?
            for i, p in self.frame.match_ref_markers(f.table_markers).items():
                self._table_seen.setdefault(i, deque(maxlen=240)).append(p)
            offs = [np.linalg.norm(np.mean(q, axis=0) - self.frame.ref_markers[i]) for i, q in self._table_seen.items() if len(q) >= 20]
            if offs:
                self.table_offset = float(np.median(offs))
        own = PerceptionMsg(t=f.t, src_seq=f.seq, t_arrival=f.t_arrival, world_clock=f.world_clock)
        if f.pelvis_pos is not None:
            own.pelvis_pos, own.pelvis_R = self._pelvis(f.pelvis_pos, f.pelvis_quat)
            self.n_pelvis += 1
        if getattr(f, "torso_pos", None) is not None:
            own.torso_pos, own.torso_R = self._upright(f.torso_pos, f.torso_quat, self.torso_mount, "torso")
            self.n_torso += 1
        lat = f.t_arrival - f.t if f.t_arrival else 0.0
        out = []
        Pt = self._no_mirror(self.frame.point(f.markers)) if len(f.markers) else np.zeros((0, 3))
        self.last_points = Pt
        C, K = self.ball.candidates(Pt, min_markers=1 if self.track_weak else None)
        weak = K < self.ball.min_markers
        self.last_candidates = (C[~weak], K[~weak])  # this frame's ball candidates (table frame) and their marker counts, shot or not
        pred = None
        self.last_track = None
        if self.tracker is not None and self.det.shot and self.tracker.active:  # the ball's markers by the prediction
            tr = self.last_track = self.tracker.step(f.t, Pt, C[~weak])
            if tr.centre is not None:
                c = tr.sample if (self.ball_prior == "assist" and tr.sample is not None) else tr.centre
                C, K, weak = c[None], np.array([tr.k]), np.array([self.ball_prior == "assist" and tr.sample is None])
                pred = (c, np.inf)
            else:
                C, K, weak = np.zeros((0, 3)), np.zeros(0, int), np.zeros(0, bool)
        for ev in self.det.update(f.t, C, weak, pred=pred):
            if ev[0] == "start":
                if self.tracker is not None:
                    pts_, wk_ = ev[2], (ev[3] if len(ev) > 3 else [False] * len(ev[2]))
                    self.tracker.start([s for s, w in zip(pts_, wk_) if not w] or list(pts_))
                self.shot_id += 1
                self.n_starts += 1
                pts, wk = ev[2], (ev[3] if len(ev) > 3 else [False] * len(ev[2]))
                for i, ((t, p), w) in enumerate(zip(pts[:-1], wk[:-1])):  # the samples that confirmed the shot, before this frame's
                    out.append(PerceptionMsg(t=t, ball=None if w else p, shot_id=self.shot_id, event=START if i == 0 else 0, src_seq=f.seq,
                                             t_arrival=t + lat, world_clock=f.world_clock))
                own.ball = None if wk[-1] else pts[-1][1]
                self.last_ball_k = 0  # (not counted: a start's samples)
                own.event = START if len(pts) == 1 else 0
            elif ev[0] == "sample" and len(ev) > 3 and ev[3]:  # followed through a weak candidate: no sample for the estimator
                self.n_weak += 1
            elif ev[0] == "sample":
                own.ball = ev[2]
                j = np.where(np.all(C == own.ball, axis=1))[0]
                k = int(K[j[0]]) if len(j) else 0
                self.ball_k[k] = self.ball_k.get(k, 0) + 1
                self.last_ball_k = k
            elif ev[0] == "end":
                if self.tracker is not None:
                    self.tracker.stop()
                own.event, own.end_reason = END, ev[1]
                self.ends[ev[1]] = self.ends.get(ev[1], 0) + 1
        own.shot_id = self.shot_id
        out.append(own)
        return out


# ---- the wire ---------------------------------------------------------------------------------------------------------------
JOINTS_MAGIC = b"PPJ1"  # the robot's joint angles on their way back, for the viewer only


def encode_joints(names, q, gravity_b, plan=None, t=None):
    """plan: the swing being played, {p: the paddle face's centre at the hit, n: its normal (this robot's table frame), tts: s until the hit
    (negative after it), swing: its name}, or None while the robot waits for a ball. t: the robot's clock (the log's times are on it)."""
    d = dict(names=list(names), q=[round(float(v), 4) for v in q], gravity=[round(float(v), 4) for v in gravity_b])
    if t is not None:
        d["t"] = round(float(t), 4)
    if plan is not None:
        d["plan"] = dict(p=[round(float(v), 4) for v in plan["p"]], n=[round(float(v), 4) for v in plan["n"]], tts=round(float(plan["tts"]), 3),
                         swing=str(plan["swing"]))
    return JOINTS_MAGIC + json.dumps(d, separators=(",", ":")).encode()


def decode_joints(data):
    """{names, q, gravity (, plan, t)} or None."""
    if data[:4] != JOINTS_MAGIC:
        return None
    try:
        d = json.loads(data[4:])
        return d if len(d["names"]) == len(d["q"]) and len(d["gravity"]) == 3 else None
    except (ValueError, KeyError, TypeError):
        return None


def encode_msg(m, seq, age):
    flags = ((1 if m.pelvis_pos is not None else 0) | (2 if m.ball is not None else 0) | (4 if m.event == START else 0)
             | (8 if m.event == END else 0) | (16 if m.world_clock else 0) | (32 if m.torso_pos is not None else 0)
             | (64 if m.want_joints else 0) | (128 if m.want_log else 0))
    code = END_REASONS.index(m.end_reason) if m.end_reason in END_REASONS else 0
    b = HEADER.pack(MAGIC, seq & 0xFFFFFFFF, m.src_seq & 0xFFFFFFFF, float(m.t), float(age), flags, code, m.shot_id & 0xFFFFFFFF)
    if m.pelvis_pos is not None:
        b += struct.pack("<3d4d", *np.asarray(m.pelvis_pos, float), *mat_to_quat_xyzw(m.pelvis_R))
    if m.ball is not None:
        b += struct.pack("<3d", *np.asarray(m.ball, float))
    if m.torso_pos is not None:
        b += struct.pack("<3d4d", *np.asarray(m.torso_pos, float), *mat_to_quat_xyzw(m.torso_R))
    return b


def decode_msg(data, t_arrival):
    if len(data) < HEADER.size or data[:4] != MAGIC:
        return None
    _, seq, src_seq, t_src, age, flags, code, shot_id = HEADER.unpack_from(data)
    off = HEADER.size
    m = PerceptionMsg(t=0.0, shot_id=shot_id, src_seq=src_seq, seq=seq, world_clock=bool(flags & 16), want_joints=bool(flags & 64),
                      want_log=bool(flags & 128))
    try:
        if flags & 1:
            v = struct.unpack_from("<3d4d", data, off)
            m.pelvis_pos, m.pelvis_R, off = np.array(v[:3]), quat_xyzw_to_mat(v[3:]), off + 56
        if flags & 2:
            m.ball, off = np.array(struct.unpack_from("<3d", data, off)), off + 24
        if flags & 32:
            v = struct.unpack_from("<3d4d", data, off)
            m.torso_pos, m.torso_R, off = np.array(v[:3]), quat_xyzw_to_mat(v[3:]), off + 56
    except struct.error:
        return None
    m.event = START if flags & 4 else (END if flags & 8 else 0)
    m.end_reason = END_REASONS[code] if code < len(END_REASONS) else ""
    m.t = t_src if m.world_clock else t_arrival - age
    m.t_arrival = t_src + age if m.world_clock else t_arrival
    m.t_src = t_src
    return m


class PerceptionSender:
    """Sends PerceptionMsgs; `clock` is the clock their capture times are on (for the age), unused in a simulation (world clock). source:
    this computer's address to send from ("" = any): which network port the messages leave by, on a computer with one per robot."""

    def __init__(self, host="127.0.0.1", port=7780, clock=time.perf_counter, source=""):
        self.addr, self.seq, self.clock = (host, port), 0, clock
        self.want_joints = False  # ask the player for its joint angles (a viewer is open, or a recording is made); replies() reads them
        self.want_log = False  # ... and for its log when it ends
        self.on_sent = self.on_reply = None  # (recording) called with every message's bytes as sent, every answer's as received
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        if source:
            self.sock.bind((source, 0))

    def send(self, m):
        self.seq += 1
        m.want_joints, m.want_log = self.want_joints, self.want_log
        # simulation: the delay accumulated so far (the cameras' latency), on the world clock; robot: capture to now on this computer
        age = max(m.t_arrival - m.t, 0.0) if m.world_clock else self.clock() - m.t
        b = encode_msg(m, self.seq, age)
        self.sock.sendto(b, self.addr)
        if self.on_sent is not None:
            self.on_sent(b)

    def replies(self, at_most=20):
        """The player's latest joint angles since the last call (decode_joints) or None; never waits."""
        out = None
        for _ in range(at_most):
            try:
                if not select.select([self.sock], [], [], 0)[0]:
                    break
                b = self.sock.recvfrom(4096)[0]
            except OSError:  # Windows: "connection reset" stands for an earlier message that reached no player
                continue
            if self.on_reply is not None:
                self.on_reply(b)
            out = decode_joints(b) or out
        return out

    def close(self):
        self.sock.close()


def PerceptionReceiver(port=7780, host="0.0.0.0", clock=time.perf_counter, threaded=True):
    """A MocapReceiver for PerceptionMsgs: poll() returns them in order, stamped as the module docstring says."""
    return MocapReceiver(port=port, host=host, clock=clock, threaded=threaded, decoder=decode_msg)
