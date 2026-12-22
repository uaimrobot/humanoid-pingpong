"""One file per run with everything (2026-12-17): what Motive saw, what each robot was sent, what it did, and the robot's own log.

    Motive PC   run_motive_pc.py run --record     Recorder: Motive's packets, the messages to each robot, the joint angles and planned hits that
                                                  come back. While the robot plays, only this; the disk is written by a thread.
    robot       run_pingpong.py --log             keeps its log in memory as always. AFTER the motors are released it offers the log
                                                  (offer_log), the Motive PC fetches it and puts it into the same file.
The Motive PC opens the connection, not the robot: Windows' firewall stops what comes in.

A file begins when a robot's player starts to answer (with the PRE s before it) and ends when the players have been quiet for QUIET s and their
logs are in. Without a log it waits for one until the next run starts or the program ends; `session.py <file> --add robot_1 <log>` adds it later.

The file (.ppr): gzip members one after the other, one per write, so a run that is cut off can be read up to its last half second. In it:
MAGIC, then records of kind (1 byte), time (s, the Motive PC's perf_counter), length, data:
    M  JSON: the date, the set-up, every robot's calibration; robots = their names, in the order of the index below
    N  JSON: NatNet's version and the rigid bodies' names (again when they change)
    F  Motive's frame packet as it came (natnet_client.parse_frame reads it)
    S  robot index (1 byte) + the message as sent to its player (perception.decode_msg)
    J  robot index + the player's answer (perception.decode_joints): joint angles, gravity, the planned hit, the robot's clock
    L  robot index + the length of the log's name (1 byte) + name + the log file's bytes
    T  a line this program wrote to its terminal (UTF-8), or one typed in it ("> h 1"), at the time it was written (2026-12-22). A file
       begins with the program's first HEAD_TEXT lines (its start: calibration, warnings) and those since the file before; then they come
       as they are written. Readers that do not know T skip it."""

from __future__ import annotations

import gzip
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
import zlib
from collections import deque
from pathlib import Path

MAGIC = b"PPREC1\n"
HEAD = struct.Struct("<cdI")
OFFER_MAGIC = b"PPL1"  # the robot: "my log is ready", on the way its joint angles take
PRE, QUIET = 10.0, 5.0  # s kept from before a player's first answer (its ramp to the ready pose); s without an answer = it has stopped
EVERY = 0.5  # s between writes
MAX_WAITING = 100000  # records waiting for a disk that does not keep up (minutes); more are dropped and counted
HEAD_TEXT, TEXT_SINCE = 300, 3000  # terminal lines: the program's first ones, put into every file; the most kept between two files


def code_version(folder):
    """The git commit of the code in `folder`, with "+changes" when files differ from it; None without git. Ask at the start, not while playing."""
    git = lambda *a: subprocess.run(["git", "-C", str(folder), *a], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5, check=True).stdout.decode().strip()  # noqa: E731
    try:
        return git("rev-parse", "--short", "HEAD") + ("+changes" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.SubprocessError):
        return None


# ---- the file ---------------------------------------------------------------------------------------------------------------
def pack(kind, t, data):
    return HEAD.pack(kind, t, len(data)) + data


def pack_log(robot, name, data):
    n = os.path.basename(name).encode()[:255]
    return bytes([robot, len(n)]) + n + data


def read(path):
    """(kind, time, data) of every record; a file cut off in the middle ends with its last whole record."""
    with open(path, "rb") as f, gzip.open(f) as g:
        if g.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path}: not a recording of run_motive_pc.py --record")
        while True:
            try:
                head = g.read(HEAD.size)
                if len(head) < HEAD.size:
                    return
                kind, t, n = HEAD.unpack(head)
                data = g.read(n)
            except (EOFError, zlib.error, OSError):
                return
            if len(data) < n:
                return
            yield kind, t, data


def append_log(path, robot, name, data):
    """The robot's log into a finished recording."""
    with open(path, "ab") as f:
        f.write(gzip.compress(pack(b"L", 0.0, pack_log(robot, name, data)), 6))


class TerminalLines:
    """What this program writes to its terminal (stdout and stderr), line by line, for the T records. The terminal gets every write first,
    unchanged; the copy is an append to memory under a lock: no I/O, never raises. take() hands over the lines since its last call (the
    Recorder, between two frames); typed() adds a line typed in the terminal (it shows there, but nothing printed it).

        lines = TerminalLines().install()      # first thing in the program
        Recorder(..., terminal=lines)"""

    KEEP, WIDTH = 20000, 4000  # lines waiting for take() at most (the oldest go, counted); characters per line

    def __init__(self):
        self.lock = threading.RLock()  # (re-entrant: a print in a signal handler on the thread that holds it)
        self.new, self.partial, self.n_lost, self.streams = deque(), {}, 0, {}
        self.ansi = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")

    def install(self):
        for name in ("stdout", "stderr"):
            s = getattr(sys, name)
            if s is not None and not isinstance(s, _TeeStream):
                self.streams[name] = s
                setattr(sys, name, _TeeStream(s, self, name))
        return self

    def uninstall(self):
        for name, s in self.streams.items():
            setattr(sys, name, s)
        self.streams = {}

    def add(self, name, s):
        try:
            t = time.perf_counter()
            with self.lock:
                *lines, rest = (self.partial.get(name, "") + (s if isinstance(s, str) else bytes(s).decode(errors="replace"))).split("\n")
                self.partial[name] = rest[-self.WIDTH:]
                for ln in lines:
                    self._keep(t, self.ansi.sub("", ln.rstrip("\r").rsplit("\r", 1)[-1]).rstrip())  # \r: what the terminal shows
        except Exception:  # noqa: BLE001
            pass

    def typed(self, line):
        try:
            with self.lock:
                self._keep(time.perf_counter(), "> " + str(line).strip())
        except Exception:  # noqa: BLE001
            pass

    def _keep(self, t, line):
        if len(self.new) >= self.KEEP:
            self.new.popleft()
            self.n_lost += 1
        self.new.append((t, line[:self.WIDTH]))

    def take(self):
        with self.lock:
            out = list(self.new)
            self.new.clear()
        return out


class _TeeStream:
    """A terminal stream that also hands what is written to a TerminalLines; everything else is the stream's own."""

    def __init__(self, stream, lines, name):
        self._stream, self._lines, self._name = stream, lines, name

    def write(self, s):
        n = self._stream.write(s)
        self._lines.add(self._name, s)
        return n

    def writelines(self, lines):
        for s in lines:
            self.write(s)

    def __getattr__(self, k):
        return getattr(self._stream, k)


class Recorder:
    """The Motive PC's side. names: the robots' names; meta(): what goes first into a file (called by the writer's thread); terminal: a
    TerminalLines whose lines go in as T records.

    frame(), sent() and answer() are called between two frames of Motive: they append to a list and return."""

    def __init__(self, folder, names, meta, say=print, terminal=None):
        self.folder, self.names, self.meta, self.say, self.terminal = Path(folder), list(names), meta, say, terminal
        self.text_head, self.text_since, self.n_text = [], deque(maxlen=TEXT_SINCE), 0  # (number, T record): the first lines, those since the last file
        self.folder.mkdir(parents=True, exist_ok=True)
        self.before, self.q = deque(), deque()  # the last PRE s; what the writer has to do: bytes, or (what, ...)
        self.state = "idle"  # idle: no player; play: everything is written; hold: the players are quiet, a log is still to come
        self.last, self.done = {}, {}  # robot -> its player's latest answer, its log's arrival (this file's players only)
        self.version_names, self.n_dropped = None, 0
        self.f = self.path = None  # (the writer's)
        self.failed, self._stop, self._wake = False, False, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # ---- between two frames --------------------------------------------------------------------------------------------------
    def _put(self, kind, t, data):
        r = pack(kind, t, data)
        self.before.append((t, r))
        while self.before and self.before[0][0] < t - PRE:
            self.before.popleft()
        if self.state == "play":
            if len(self.q) < MAX_WAITING:
                self.q.append(r)
            else:
                self.n_dropped += 1

    def sent(self, robot, data):
        self._put(b"S", time.perf_counter(), bytes([robot]) + data)

    def _text(self):
        """The terminal's new lines: into the open file, else kept for the next one."""
        if self.terminal is None:
            return
        for t, line in self.terminal.take():
            r, k = pack(b"T", t, line.encode("utf-8", "replace")), self.n_text
            self.n_text += 1
            if k < HEAD_TEXT:
                self.text_head.append((k, r))
            if self.state == "idle":
                self.text_since.append((k, r))
            elif len(self.q) < MAX_WAITING:
                self.q.append(r)
            else:
                self.n_dropped += 1

    def answer(self, robot, data):
        t = time.perf_counter()
        self._text()
        if self.state == "hold" or (self.state == "play" and self._all_in()):  # the next run
            self._finish()
        if self.state == "idle":
            since = {k for k, _ in self.text_since}
            text = [r for k, r in self.text_head if k not in since] + [r for _, r in self.text_since]
            self.text_since.clear()
            self.q.append(("open", text + [r for _, r in self.before], json.dumps(self.version_names).encode(), t))
            self.state = "play"
        self.last[robot] = t
        self._put(b"J", t, bytes([robot]) + data)

    def frame(self, t, packet, version, names):
        """Motive's packet that came at time t; call it after the robots' messages are out."""
        self._text()
        vn = (version, names)
        if vn != self.version_names:
            self.version_names = (tuple(version), dict(names))
            self._put(b"N", t, json.dumps(self.version_names).encode())
        self._put(b"F", t, packet)
        if self.state != "idle" and t - max(self.last.values()) > QUIET:
            if self._all_in():
                self._finish()
            elif self.state == "play":
                self.state = "hold"
                who = " and ".join(self.names[i] for i in self._missing())
                self.say(f"[record] {who}: the player has stopped. Waiting for its log (Ctrl+C once more on the robot; it needs --log)")

    def _missing(self):
        return [i for i, t in self.last.items() if self.done.get(i, -1.0) < t]

    def _all_in(self):
        return bool(self.last) and not self._missing()

    def _finish(self):
        self.q.append(("close", [self.names[i] for i in self._missing()]))
        self.last, self.done, self.state = {}, {}, "idle"

    # ---- other threads -------------------------------------------------------------------------------------------------------
    def add_log(self, robot, name, data, timeout=20.0):
        """A robot's log into the open file; returns the file's name once it is on the disk (None: it is not)."""
        ready, out = threading.Event(), []
        self.q.append(("log", robot, name, data, out, ready))
        self._wake.set()
        ready.wait(timeout)
        if out and out[0]:
            self.done[robot] = time.perf_counter()
            self.say(f"[record] {self.names[robot]}'s log is in ({os.path.basename(name)}, {len(data) / 1e6:.1f} MB)")
        return out[0] if out else None

    def close(self):
        self._text()
        if self.state != "idle":
            self._finish()
        self._stop = True
        self._wake.set()
        self.thread.join(timeout=20.0)

    def _run(self):
        while True:
            self._wake.wait(EVERY)
            self._wake.clear()
            stop = self._stop
            got = []
            while self.q:
                x = self.q.popleft()
                if isinstance(x, bytes):
                    got.append(x)
                    continue
                self._safely(self._write, got)
                got = []
                self._safely(getattr(self, "_do_" + x[0]), *x[1:])
                if x[0] == "log":
                    x[-1].set()
            self._safely(self._write, got)
            if stop:
                return

    def _safely(self, do, *args):
        """Whatever the disk does, the robots' streams go on."""
        try:
            do(*args)
        except Exception as e:  # noqa: BLE001
            if not self.failed:
                self.say(f"[record] CANNOT WRITE {self.path or self.folder}: {e!r}. The robots' streams go on; this recording ends here")
            self.failed = True

    def _write(self, records):
        if records and self.f is not None and not self.failed:
            self.f.write(gzip.compress(b"".join(records), 1))  # (zlib lets the other threads run meanwhile)
            self.f.flush()

    def _do_open(self, before, names, t):
        self.failed, self.t_open = False, t
        first = stem = "run_" + time.strftime("%Y%m%d_%H%M%S")
        k = 1
        while (self.folder / (stem + ".ppr")).exists():
            k += 1
            stem = f"{first}_{k}"
        self.path = self.folder / (stem + ".ppr")
        self.f = open(self.path, "wb")  # noqa: SIM115
        meta = dict(self.meta(), robots=self.names, date=time.strftime("%Y-%m-%d %H:%M:%S"), unix_minus_clock=time.time() - time.perf_counter())
        self.f.write(gzip.compress(MAGIC + pack(b"M", t, json.dumps(meta).encode()) + pack(b"N", t, names) + b"".join(before), 1))
        self.f.flush()
        self.say(f"[record] recording to {self.path}")

    def _do_log(self, robot, name, data, out, ready):
        if self.f is None:  # (this program was started again in between)
            self._do_open([], b"null", time.perf_counter())
            self._write([pack(b"L", time.perf_counter(), pack_log(robot, name, data))])
            out.append(None if self.failed else self.path.name)
            self._do_close([])
            return
        self._write([pack(b"L", time.perf_counter(), pack_log(robot, name, data))])
        out.append(None if self.failed else self.path.name)

    def _do_close(self, missing):
        if self.f is None:
            return
        f, self.f = self.f, None
        f.close()
        size = self.path.stat().st_size / 1e6
        self.say(f"[record] {self.path.name} is complete ({size:.1f} MB)" + (f", {self.n_dropped} records dropped: the disk was too slow" if self.n_dropped else "")
                 + (f", WITHOUT the log of {' and '.join(missing)}: copy it from the robot (RoboJuDo logs/pingpong/) and run "
                    f"scripts/deploy/session.py {self.path} --add {missing[0]} <the log>" if missing else ""))
        self.n_dropped = 0


# ---- the robot's log, after the run ------------------------------------------------------------------------------------------
def offer_log(rx, path, wait=12.0, fresh=3.0, say=print):
    """The robot: give the log file to the Motive PC when it records (rx: the player's PerceptionReceiver, whose messages ask for it). Call it
    after the motors are released: it may take `wait` s. Returns the recording's name, or None: the log is then only here."""
    to = getattr(rx, "log_to", None)  # (the Motive PC's address, when it last asked)
    if to is None:
        return None
    (host, port), t = to
    if time.perf_counter() - t > fresh:
        say(f"the Motive PC has stopped recording: the log is only here, {path}")
        return None
    with open(path, "rb") as f:
        data = f.read()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.bind(("0.0.0.0", 0))
        srv.listen(2)
        srv.settimeout(0.3)
        offer = OFFER_MAGIC + json.dumps(dict(port=srv.getsockname()[1], size=len(data), crc=zlib.crc32(data), name=os.path.basename(path))).encode()
        say(f"giving the log to the Motive PC ({len(data) / 1e6:.1f} MB) ...")
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < wait:
            rx.sock.sendto(offer, (host, port))
            try:
                c, addr = srv.accept()
            except socket.timeout:
                continue
            with c:
                if addr[0] != host:
                    continue
                try:
                    c.settimeout(wait)
                    c.sendall(data)
                    c.shutdown(socket.SHUT_WR)
                    name = c.recv(300).decode("utf-8", "replace")
                except OSError:
                    continue
                if name:
                    say(f"the log is in the Motive PC's recording {name} (and here, {path})")
                    return name
    say(f"the Motive PC did not take the log: it is only here, {path}")
    return None


class LogFetcher:
    """The Motive PC: fetches a log a robot offers, on a thread, into the Recorder."""

    def __init__(self, recorder, robot, host, source=""):
        self.recorder, self.robot, self.host, self.source = recorder, robot, host, source
        self.busy, self.have = False, None

    def offered(self, data):
        """An offer_log() packet (they repeat until the log is fetched)."""
        try:
            d = json.loads(data[len(OFFER_MAGIC):])
            d = dict(port=int(d["port"]), size=int(d["size"]), crc=int(d["crc"]), name=str(d["name"]))
        except (ValueError, KeyError, TypeError):
            return
        if self.busy or d == self.have:
            return
        self.busy = True
        threading.Thread(target=self._fetch, args=(d,), daemon=True).start()

    def _fetch(self, d):
        try:
            with socket.create_connection((self.host, d["port"]), timeout=5.0, source_address=(self.source, 0) if self.source else None) as c:
                parts, n = [], 0
                while n < d["size"]:
                    b = c.recv(1 << 16)
                    if not b:
                        break
                    parts.append(b)
                    n += len(b)
                data = b"".join(parts)
                if len(data) != d["size"] or zlib.crc32(data) != d["crc"]:
                    return  # cut off: the robot offers it again
                name = self.recorder.add_log(self.robot, d["name"], data)
                if name:
                    self.have = d
                    c.sendall(name.encode())
        except OSError as e:
            self.recorder.say(f"[record] could not fetch the robot's log from {self.host}:{d['port']}: {e}")
        finally:
            self.busy = False
