"""The RAW mocap link (OptiTrack's view, before perception): one packet per frame - the pelvis rigid body, the table rigid body's markers
(if the table is one) and the unlabeled markers, in OptiTrack's coordinates - a UDP sender and a receiver. Perception (pingpong/deploy/perception.py, scripts/deploy/run_perception.py) reads it.

Who sends it: on the real robot, the relay on the Motive computer (scripts/deploy/natnet_relay.py: the only place that knows NatNet); in
simulation, the simulated world's cameras (RoboJuDo's PingPongSimWorldCtrl, pingpong.deploy.emulator).

Timestamps, two ways (no clock needs to be synchronized between computers):
    real (flag bit 1 clear)   `age` = Motive's figure for the frame (transmit time minus the cameras' mid-exposure time, both on Motive's
                              clock); the receiver stamps the capture time as its arrival on ITS clock minus that age, and then (ClockMap)
                              replaces it by `t_src` (Motive's frame time, exactly on its frame grid) plus the median offset between the
                              two clocks: the arrival's jitter (the network, the receiving thread's turn) leaves the times, the mean level
                              stays. 2026-11-02: arrival minus age put 120 Hz frames 6.6-8.3 ms apart (and some 0.6 ms) instead of 8.33.
    simulation (bit 1 set)    `t_src` is the capture time on the simulated world's clock, which every program of a simulation runs on:
                              the receiver keeps it as it is (the simulation may run slower or faster than real time).

Wire format (little endian):
    header   magic "PPMC" (4s) | seq (u32) | t_src s (f64) | age s (f32) | flags (u8: bit 0 pelvis valid, bit 1 world clock, bit 2 table,
             bit 3 torso valid) | n (u16)
    pelvis   (if valid) position xyz (3 x f64), quaternion x y z w (4 x f64), OptiTrack coordinates, z up
    table    (if bit 2) k (u8), k x (x, y, z) f32: the table rigid body's markers (labeled by Motive: never taken for the ball)
    markers  n x (x, y, z) f32, OptiTrack coordinates (unlabeled markers: the ball and anything else the cameras see)
    torso    (if bit 3; 2026-12-11) the torso rigid body as the pelvis's: position (3 x f64), quaternion x y z w (4 x f64). Last, so
             that a receiver older than it reads the rest unchanged and sees no torso
"""

from __future__ import annotations

import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

MAGIC = b"PPMC"
HEADER = struct.Struct("<4sIdfBH")
MAX_UDP = 1400  # one datagram; at most (1400 - header - pelvis) / 12 markers fit
WORLD_CLOCK = 2  # flag: t_src is the simulated world's clock
TABLE = 4  # flag: the table rigid body's markers follow the pelvis
TORSO = 8  # flag: the torso rigid body's pose follows the markers


@dataclass
class MocapFrame:
    t: float  # capture time: on the receiving computer's clock (real), or the simulated world's (simulation)
    pelvis_pos: np.ndarray | None  # OptiTrack coordinates
    pelvis_quat: np.ndarray | None  # x y z w
    markers: np.ndarray  # (n, 3), OptiTrack coordinates
    seq: int = 0
    t_arrival: float = 0.0  # when it reached this computer (same clock as t)
    world_clock: bool = False
    table_markers: np.ndarray | None = None  # (k, 3): the table rigid body's markers, OptiTrack coordinates (None: no table rigid body)
    t_src: float = 0.0  # the sender's own capture time (Motive's frame time; the simulated world's clock)
    torso_pos: np.ndarray | None = None  # the torso rigid body (OptiTrack coordinates); None: not tracked / not streamed
    torso_quat: np.ndarray | None = None  # x y z w


class ClockMap:
    """A sender's capture times on this computer's clock without the arrival jitter: t_src + the median of (arrival - age - t_src) over
    the last `window` packets. The offset holds the clocks' difference and the mean latency; the median follows a slow drift. An offset
    `reset` s away from it (the sender restarted, its clock jumped) starts over; a sender without times (t_src <= 0) keeps arrival - age."""

    def __init__(self, window=240, reset=0.25):
        self.d, self.reset = deque(maxlen=window), reset
        self.n_resets = 0
        self._med = None

    def __call__(self, t_src, t_raw):
        if not t_src > 0.0:
            return t_raw
        off = t_raw - t_src
        if self._med is not None and abs(off - self._med) > self.reset:
            self.d.clear()
            self.n_resets += 1
        self.d.append(off)
        self._med = float(np.median(self.d))
        return t_src + self._med


def encode(seq, t_src, age, pelvis_pos, pelvis_quat, markers, world_clock=False, table_markers=None, torso_pos=None, torso_quat=None):
    markers = np.asarray(markers, np.float32).reshape(-1, 3)
    has = pelvis_pos is not None
    body = b""
    if has:
        body += struct.pack("<3d4d", *np.asarray(pelvis_pos, float), *np.asarray(pelvis_quat, float))
    if table_markers is not None:
        tm = np.asarray(table_markers, np.float32).reshape(-1, 3)[:16]
        body += struct.pack("<B", len(tm)) + tm.tobytes()
    tail = b"" if torso_pos is None else struct.pack("<3d4d", *np.asarray(torso_pos, float), *np.asarray(torso_quat, float))
    n_fit = (MAX_UDP - HEADER.size - len(body) - len(tail)) // 12
    markers = markers[:n_fit]
    flags = ((1 if has else 0) | (WORLD_CLOCK if world_clock else 0) | (TABLE if table_markers is not None else 0)
             | (TORSO if torso_pos is not None else 0))
    return HEADER.pack(MAGIC, seq & 0xFFFFFFFF, float(t_src), float(age), flags, len(markers)) + body + markers.tobytes() + tail


def decode(data, t_arrival):
    """bytes -> MocapFrame; None if it is not ours. Capture time: t_src (world clock) or t_arrival - age (real)."""
    if len(data) < HEADER.size or data[:4] != MAGIC:
        return None
    _, seq, t_src, age, flags, n = HEADER.unpack_from(data)
    off, pos, quat, table = HEADER.size, None, None, None
    try:
        if flags & 1:
            v = struct.unpack_from("<3d4d", data, off)
            pos, quat, off = np.array(v[:3]), np.array(v[3:]), off + 56
        if flags & TABLE:
            (k,) = struct.unpack_from("<B", data, off)
            table = np.frombuffer(data, np.float32, count=3 * k, offset=off + 1).reshape(k, 3).astype(float)
            off += 1 + 12 * k
    except (struct.error, ValueError):
        return None
    if len(data) < off + 12 * n:
        return None
    markers = np.frombuffer(data, np.float32, count=3 * n, offset=off).reshape(n, 3).astype(float)
    tpos = tquat = None
    if flags & TORSO:
        try:
            v = struct.unpack_from("<3d4d", data, off + 12 * n)
        except struct.error:
            return None
        tpos, tquat = np.array(v[:3]), np.array(v[3:])
    wc = bool(flags & WORLD_CLOCK)
    t = t_src if wc else t_arrival - age
    return MocapFrame(t=t, pelvis_pos=pos, pelvis_quat=quat, markers=markers, seq=seq, t_arrival=t + age if wc else t_arrival,
                      world_clock=wc, table_markers=table, t_src=t_src, torso_pos=tpos, torso_quat=tquat)


class MocapSender:
    def __init__(self, host="127.0.0.1", port=7770):
        self.addr, self.seq = (host, port), 0
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, t_src, age, pelvis_pos, pelvis_quat, markers, world_clock=False, table_markers=None, torso_pos=None, torso_quat=None):
        self.seq += 1
        self.sock.sendto(encode(self.seq, t_src, age, pelvis_pos, pelvis_quat, markers, world_clock, table_markers, torso_pos, torso_quat),
                         self.addr)
        return self.seq

    def close(self):
        self.sock.close()


class MocapReceiver:
    """Receives packets; `poll()` returns the frames that arrived since the last call, in order, each stamped with its capture time
    (see the module docstring: arrival on `clock` minus the age, or the world clock in a simulation). `decoder` makes it a receiver of
    another packet kind (perception.decode_msg).

    threaded=True (the robot): a thread receives and stamps each packet the moment it arrives. threaded=False (a simulation sending
    to itself over loopback): poll() drains the socket and stamps what it finds with the clock's current reading - right when the
    sender ran in the same step just before, as loopback delivers at once, and the sender's latency field carries each frame's age.

    map_clock (real time only): capture times through a ClockMap (the sender's own times + the median offset: no arrival jitter);
    `jitter` keeps how far each moved (|arrival - age - mapped|, s)."""

    def __init__(self, port=7770, host="0.0.0.0", clock=time.perf_counter, maxlen=4096, threaded=True, decoder=decode, map_clock=True):
        self.clock, self.threaded, self.decoder = clock, threaded, decoder
        self.clock_map = ClockMap() if map_clock else None
        self.jitter = deque(maxlen=2000)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
        # no SO_REUSEADDR: one program per port. With it, a second (or a forgotten) receiver binds the same port without a word and the
        # datagrams go to one of them - a stale perception program would quietly feed a new player.
        try:
            self.sock.bind((host, port))
        except OSError as e:
            self.sock.close()
            raise OSError(f"UDP port {port} is already in use: another program is receiving there (a perception program or player "
                          f"still running? `ps -ef | grep -E 'run_perception|run_pingpong'`)") from e
        self.port = self.sock.getsockname()[1]
        self.q = deque(maxlen=maxlen)
        self.n_received = self.n_bad = self.n_gap = 0
        self._seq, self._run = None, True
        self.last_addr = None  # (host, port) the latest datagram came from
        self.log_to = None  # (that address, when) of the latest message that asks for the player's log (recording.offer_log)
        if threaded:
            self.sock.settimeout(0.2)
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()
        else:
            self.sock.setblocking(False)

    def _take(self, data, addr=None):
        self.last_addr = addr or self.last_addr
        f = self.decoder(data, self.clock())
        if f is None:
            self.n_bad += 1
            return
        if addr is not None and getattr(f, "want_joints", False):  # the sender has a viewer open: where the player's joint angles go
            f.reply = (self.sock, addr)
        if addr is not None and getattr(f, "want_log", False):
            self.log_to = (addr, time.perf_counter())
        if self.clock_map is not None and not f.world_clock:
            t = self.clock_map(f.t_src, f.t)
            self.jitter.append(abs(f.t - t))
            f.t = t
        if self._seq is not None and f.seq != ((self._seq + 1) & 0xFFFFFFFF):
            self.n_gap += 1
        self._seq = f.seq
        self.n_received += 1
        self.q.append(f)

    def _loop(self):
        while self._run:
            try:
                data, addr = self.sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                return
            self._take(data, addr)

    def poll(self):
        if not self.threaded:
            while True:
                try:
                    data, addr = self.sock.recvfrom(2048)
                except (BlockingIOError, InterruptedError):
                    break
                self._take(data, addr)
        out = []
        while self.q:
            out.append(self.q.popleft())
        return out

    def close(self):
        self._run = False
        self.sock.close()
