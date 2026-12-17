"""The link from run_motive_pc.py to a viewer (scripts/deploy/mujoco_viewer.py): a copy of what it sends the robots, for looking at.

    ViewSender   in run_motive_pc.py (--view): connects to the viewer, whenever one is there, and sends it at most `hz` messages a second
    ViewReceiver in the viewer: listens, one connection at a time, poll() gives the messages

TCP on this computer's own loopback address (127.0.0.1) by default: it needs no firewall rule, stays off the robots' cables, and also
reaches a viewer inside WSL. The robots' streams never wait for it: a thread does the writing, and with a slow, stuck or missing viewer the
messages are thrown away.

A message is one line of JSON, positions in the table frame of the FIRST robot (m; quaternions x y z w):
    table    {origin, R (3 x 3): that table frame in Motive's coordinates, length, width, height}
    markers  the table's stickers      loose  every unlabeled marker      balls  the ball, steadied (ball_picture.py)
    ball     what is known of it: shot, k (stickers per frame), jitter [m] (None unless it lies still)
    robots   [{name, home [x, y, yaw], torso [position, quaternion] or null when not tracked, pelvis (the same), note, joints {names, q,
             gravity} or null: the robot's own joint angles and gravity direction, from its player while that runs, plan {p, n, tts, swing}
             or null: the swing it is playing, where its planner wants the paddle face at the hit (perception.encode_joints)}]
    samples  the ball samples sent to a player since the last message: [robot's index, shot id, x, y, z]

While a robot's joint angles come, its torso is the one of THEIR instant, not the newest (2026-12-15): the waist turns up to 280 deg/s in a
swing, and with angles 40 ms older than the torso the picture's pelvis was up to 9 deg and its feet 9 cm off for a moment (MuJoCo, 6 balls;
of the same instant: 0.7 deg, 5 mm)."""

from __future__ import annotations

import json
import queue
import select
import socket
import threading
import time
from collections import deque

import numpy as np

from pingpong.deploy.table_frame import mat_to_quat_xyzw

PORT = 7785
SEEN = 0.25  # s: a body not tracked for longer than this is shown as lost
JOINTS_AGE = 0.004  # s: how old the joint angles are when they are read here: the motors' own delay, the cable, the wait for the next frame
SAME = 0.012  # s: a torso this close in time to the joint angles is of the same instant


def _r(x):
    return np.round(np.asarray(x, float), 4).tolist()


class ViewSender:
    def __init__(self, host, port, frames, names, hz=60.0):
        """frames, names: every robot's TableFrame and name; the first one's frame is the one everything is sent in."""
        self.addr, self.period, self.names = (host, port), 1.0 / hz - 0.002, list(names)  # (2 ms: frames come in steps of 4 or 8)
        D = frames[0]
        self.to_view = [(D.R.T @ F.R, D.R.T @ (F.origin - D.origin)) for F in frames]  # each robot's table frame -> the first one's
        self.base = D
        self.table = dict(origin=_r(D.origin), R=np.asarray(D.R, float).tolist(), length=D.length, width=D.width, height=D.table_height)
        self.homes = [_r([p[0], p[1], np.arctan2(R[1, 0], R[0, 0])]) for R, p in self.to_view]
        self.notes, self.n_sent, self.n_dropped, self.connected, self.stop = [""] * len(frames), 0, 0, False, False
        self.reset()
        self.q = queue.Queue(maxsize=2)
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def reset(self):
        """Nothing seen yet (a recording played from another moment: its times may go back)."""
        n = len(self.names)
        self.last = [{} for _ in range(n)]  # robot -> body -> (position, rotation, time)
        self.torso = [deque(maxlen=60) for _ in range(n)]  # robot -> its torso's latest (position, rotation, time)
        self.last_joints = [deque(maxlen=6) for _ in range(n)]  # robot -> its latest (decode_joints(), time they were read at)
        self.samples, self.balls, self.markers, self.loose, self.t_sent, self.snap = [], None, None, [], -np.inf, None

    def again(self):
        """The latest picture once more, without its raw samples (a recording is paused: the viewer takes silence for a lost connection)."""
        if self.connected and self.snap is not None and self.q.empty():
            t, last, _, *rest = self.snap
            rest[-2] = list(self.notes)
            self.q.put_nowait((t, last, [], *rest))

    # ---- the frames' side: cheap, never waits --------------------------------------------------------------------------------
    def message(self, i, m):
        """A PerceptionMsg sent to robot i."""
        if not self.connected:
            return
        if m.torso_pos is not None:
            self.last[i]["torso"] = (m.torso_pos, m.torso_R, m.t)
            self.torso[i].append(self.last[i]["torso"])
        if m.pelvis_pos is not None:
            self.last[i]["pelvis"] = (m.pelvis_pos, m.pelvis_R, m.t)
        if m.ball is not None:
            self.samples.append((i, m.shot_id, m.ball))

    def joints(self, i, d, t):
        """The joint angles robot i's player sent back (perception.decode_joints) at time t."""
        self.last_joints[i].append((d, t - JOINTS_AGE))

    def _robot(self, i, t):
        """Robot i for a message at time t: its bodies, its joint angles or None. With joint angles: the newest ones a torso of the same
        instant has come for, and that torso."""
        b, J = dict(self.last[i]), [x for x in self.last_joints[i] if t - x[1] < SEEN]
        if not J:
            return b, None
        for jn, tj in reversed(J):
            if "torso" in b and b["torso"][2] >= tj - 0.002:
                near = min(self.torso[i], key=lambda x: abs(x[2] - tj))
                if abs(near[2] - tj) < SAME:
                    b["torso"] = near
                    return b, jn
        return b, J[-1][0]

    def frame(self, f, ball, t):
        """The raw frame f (as the first robot's perception got it), the ball (BallPicture.step(): None or its dict), the time."""
        if not self.connected:
            self.samples = []
            return
        self.balls = ball
        if f.table_markers is not None:
            self.markers = f.table_markers
        self.loose = f.markers
        if t - self.t_sent < self.period:
            return
        self.t_sent = t
        robots = [self._robot(i, t) for i in range(len(self.names))]
        snap = self.snap = (t, [b for b, _ in robots], self.samples, self.balls, self.markers, self.loose, list(self.notes), [j for _, j in robots])
        try:
            self.q.put_nowait(snap)
            self.samples = []
        except queue.Full:
            self.n_dropped += 1
            del self.samples[:-600]

    def encode(self, t, last, samples, ball, markers, loose, notes, joints):
        robots = []
        for (R, p), b, name, home, note, jn in zip(self.to_view, last, self.names, self.homes, notes, joints):
            body = lambda k: None if k not in b or t - b[k][2] > SEEN else [_r(p + R @ b[k][0]), _r(mat_to_quat_xyzw(R @ b[k][1]))]  # noqa: B023,E731
            plan = jn.get("plan") if jn else None
            if plan is not None:
                plan = {**plan, "p": _r(p + R @ np.asarray(plan["p"], float)), "n": _r(R @ np.asarray(plan["n"], float))}
            robots.append(dict(name=name, plan=plan, home=home, torso=body("torso"), pelvis=body("pelvis"), note=note,
                               joints=jn))
        room = lambda P: [] if P is None or not len(P) else _r(self.base.point(P))  # noqa: E731
        at = None if ball is None else self.to_view[ball["robot"]]
        d = dict(t=t, table=self.table, markers=room(markers), loose=room(loose), balls=[] if ball is None else [_r(at[1] + at[0] @ ball["p"])],
                 ball=None if ball is None else dict(shot=ball["shot"], k=round(ball["k"], 1), jitter=None if ball["jitter"] is None else round(ball["jitter"], 5)),
                 robots=robots,
                 samples=[[i, int(s), *_r(self.to_view[i][1] + self.to_view[i][0] @ x)] for i, s, x in samples])
        return (json.dumps(d, separators=(",", ":")) + "\n").encode()

    # ---- the viewer's side: its own thread -----------------------------------------------------------------------------------
    def _write(self):
        while not self.stop:
            try:
                with socket.create_connection(self.addr, timeout=1.0) as s:
                    print(f"[view] the viewer at {self.addr[0]}:{self.addr[1]} is connected", flush=True)
                    while not self.q.empty():
                        self.q.get_nowait()
                    self.connected = True
                    while not self.stop:
                        try:
                            s.sendall(self.encode(*self.q.get(timeout=0.2)))
                            self.n_sent += 1
                        except queue.Empty:
                            pass
            except OSError:
                if self.connected:
                    print("[view] the viewer has gone (the robots' streams go on)", flush=True)
            self.connected = False
            for _ in range(5):
                if not self.stop:
                    time.sleep(0.2)

    def close(self):
        self.stop = True
        self.thread.join(timeout=2.0)


class ViewReceiver:
    def __init__(self, host="127.0.0.1", port=PORT):
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows, where SO_REUSEADDR would let a second viewer take the same port
            self.server.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((host, port))
        self.server.listen(1)
        self.port = self.server.getsockname()[1]
        self.conn, self.buf, self.n_bad = None, b"", 0

    def poll(self, timeout=0.0):
        """The messages that came, waiting up to `timeout` s for something."""
        out = []
        ready = select.select([self.server] + ([self.conn] if self.conn else []), [], [], timeout)[0]
        if self.server in ready:  # the program was restarted: the new connection replaces the old one
            if self.conn:
                self.conn.close()
            self.conn, self.buf = self.server.accept()[0], b""
            return out
        if self.conn in ready:
            try:
                data = self.conn.recv(1 << 18)
            except OSError:
                data = b""
            if not data:
                self.conn.close()
                self.conn, self.buf = None, b""
                return out
            *lines, self.buf = (self.buf + data).split(b"\n")
            for ln in lines:
                try:
                    out.append(json.loads(ln))
                except ValueError:
                    self.n_bad += 1
        return out

    def close(self):
        for s in (self.conn, self.server):
            if s is not None:
                s.close()
