"""The link from run_motive_pc.py to a viewer (scripts/deploy/mujoco_viewer.py): a copy of what it sends the robots, for looking at.

    ViewSender   in run_motive_pc.py (--view): connects to the viewer, whenever one is there, and sends it at most `hz` messages a second
    ViewReceiver in the viewer: listens, one connection at a time, poll() gives the messages

TCP on this computer's own loopback address (127.0.0.1) by default: it needs no firewall rule, stays off the robots' cables, and also
reaches a viewer inside WSL. The robots' streams never wait for it: a thread does the writing, and with a slow, stuck or missing viewer the
messages are thrown away.

A message is one line of JSON, positions in the table frame of the FIRST robot (m; quaternions x y z w):
    table    {origin, R (3 x 3): that table frame in Motive's coordinates, length, width, height}
    markers  the table's stickers      loose  every unlabeled marker      balls  the ball candidates' centres
    robots   [{name, home [x, y, yaw], torso [position, quaternion] or null when not tracked, pelvis (the same), note, joints {names, q,
             gravity} or null: the robot's own joint angles and gravity direction, from its player while that runs}]
    samples  the ball samples sent to a player since the last message: [robot's index, shot id, x, y, z]"""

from __future__ import annotations

import json
import queue
import select
import socket
import threading
import time

import numpy as np

from pingpong.deploy.table_frame import mat_to_quat_xyzw

PORT = 7785
SEEN = 0.25  # s: a body not tracked for longer than this is shown as lost


def _r(x):
    return np.round(np.asarray(x, float), 4).tolist()


class ViewSender:
    def __init__(self, host, port, frames, names, hz=30.0):
        """frames, names: every robot's TableFrame and name; the first one's frame is the one everything is sent in."""
        self.addr, self.period, self.names = (host, port), 1.0 / hz, list(names)
        D = frames[0]
        self.to_view = [(D.R.T @ F.R, D.R.T @ (F.origin - D.origin)) for F in frames]  # each robot's table frame -> the first one's
        self.base = D
        self.table = dict(origin=_r(D.origin), R=np.asarray(D.R, float).tolist(), length=D.length, width=D.width, height=D.table_height)
        self.homes = [_r([p[0], p[1], np.arctan2(R[1, 0], R[0, 0])]) for R, p in self.to_view]
        self.last = [{} for _ in frames]  # robot -> body -> (position, rotation, time)
        self.last_joints = [(None, -np.inf) for _ in frames]  # robot -> (decode_joints(), time)
        self.samples, self.balls, self.markers, self.loose, self.notes = [], [], None, [], [""] * len(frames)
        self.t_sent, self.n_sent, self.n_dropped, self.connected, self.stop = -np.inf, 0, 0, False, False
        self.q = queue.Queue(maxsize=2)
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    # ---- the frames' side: cheap, never waits --------------------------------------------------------------------------------
    def message(self, i, m):
        """A PerceptionMsg sent to robot i."""
        if not self.connected:
            return
        if m.torso_pos is not None:
            self.last[i]["torso"] = (m.torso_pos, m.torso_R, m.t)
        if m.pelvis_pos is not None:
            self.last[i]["pelvis"] = (m.pelvis_pos, m.pelvis_R, m.t)
        if m.ball is not None:
            self.samples.append((i, m.shot_id, m.ball))

    def joints(self, i, d, t):
        """The joint angles robot i's player sent back (perception.decode_joints) at time t."""
        self.last_joints[i] = (d, t)

    def frame(self, f, balls, t):
        """The raw frame f (as the first robot's perception got it), its ball candidates' centres (the first robot's frame), the time."""
        if not self.connected:
            self.samples = []
            return
        if len(balls):
            self.balls = balls
        if f.table_markers is not None:
            self.markers = f.table_markers
        self.loose = f.markers
        if t - self.t_sent < self.period:
            return
        self.t_sent = t
        snap = (t, [dict(b) for b in self.last], self.samples, self.balls, self.markers, self.loose, list(self.notes),
                list(self.last_joints))
        try:
            self.q.put_nowait(snap)
            self.samples, self.balls = [], []
        except queue.Full:
            self.n_dropped += 1
            del self.samples[:-600]

    def encode(self, t, last, samples, balls, markers, loose, notes, joints):
        robots = []
        for (R, p), b, name, home, note, (jn, tj) in zip(self.to_view, last, self.names, self.homes, notes, joints):
            body = lambda k: None if k not in b or t - b[k][2] > SEEN else [_r(p + R @ b[k][0]), _r(mat_to_quat_xyzw(R @ b[k][1]))]  # noqa: B023,E731
            robots.append(dict(name=name, home=home, torso=body("torso"), pelvis=body("pelvis"), note=note,
                               joints=jn if t - tj < SEEN else None))
        room = lambda P: [] if P is None or not len(P) else _r(self.base.point(P))  # noqa: E731
        d = dict(t=t, table=self.table, markers=room(markers), loose=room(loose), balls=_r(balls) if len(balls) else [], robots=robots,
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
