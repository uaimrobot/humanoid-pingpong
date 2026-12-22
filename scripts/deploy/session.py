"""What is in a recording of run_motive_pc.py run --record, and the robot's log out of it.

    python scripts/deploy/session.py recordings/run_20261217_143012.ppr                            # what is in it
    python scripts/deploy/session.py recordings/run_20261217_143012.ppr --play                     # watch it in the 3D window (--speed 0.25: slow)
    python scripts/deploy/session.py recordings/run_20261217_143012.ppr --extract                  # + the robot's log as its own file next to it,
                                                                                                   #   for scripts/deploy/analyze_shots.py
    python scripts/deploy/session.py recordings/run_20261217_143012.ppr --add robot_1 shots_x.json # put a log in that did not come by itself
    python scripts/deploy/session.py recordings/run_20261217_143012.ppr --terminal                 # what the Motive PC's and the robots'
                                                                                                   #   terminals said, on one time line

--play opens its own window (mujoco_viewer.py) and shows the run through the same code as `run --view` did. It sends nothing to a robot and
needs neither Motive nor a robot. In this terminal: Enter = pause / go on, a number = go to that second, x0.25 = a quarter of the speed, q = end.

Session reads one in Python: frames() (Motive's, with every sticker), sent(i), answers(i), logs, terminal (the Motive PC program's lines), and
clock(i), which puts the robot's log on the Motive PC's clock. Needs Python 3.8+ and numpy."""

import argparse
import json
import queue
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists())
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from natnet_client import parse_frame  # noqa: E402

from pingpong.deploy import recording  # noqa: E402
from pingpong.deploy.perception import START, decode_joints, decode_msg  # noqa: E402


class Session:
    def __init__(self, path):
        self.path, self.meta, self.logs = Path(path), {}, []  # logs: [(robot index, name, bytes)]
        self.R, self.terminal = [], []  # terminal: [(time, line)] the Motive PC program wrote (T records; none before 2026-12-22)
        for kind, t, data in recording.read(path):
            if kind == b"M":
                self.meta = json.loads(data)
            elif kind == b"L":
                n = data[1]
                self.logs.append((data[0], data[2:2 + n].decode(), data[2 + n:]))
            elif kind == b"T":
                self.terminal.append((t, data.decode("utf-8", "replace")))
            else:
                self.R.append((kind, t, data))
        self.terminal.sort(key=lambda x: x[0])  # (the file's first ones were written before it began)
        self.robots = self.meta.get("robots", [])

    def records(self, first=0):
        """(kind, time, what) from record `first` on: F a Frame, S (robot, PerceptionMsg), J (robot, answer)."""
        version, names = (4, 1), {}
        for k, (kind, t, data) in enumerate(self.R):
            if kind == b"N" and json.loads(data):
                v, n = json.loads(data)
                version, names = tuple(v), {int(i): x for i, x in n.items()}
            if k < first or kind == b"N":
                continue
            if kind == b"F":
                fr = parse_frame(data, version)
                for rb in fr.rigid_bodies:
                    rb.name = names.get(rb.id, "")
                yield "F", t, fr
            elif kind == b"S":
                m = decode_msg(data[1:], t)
                m.t = m.t_src
                yield "S", t, (data[0], m)
            elif kind == b"J":
                d = decode_joints(data[1:])
                if d:
                    yield "J", t, (data[0], d)

    def frames(self):
        """(arrival time, natnet_client.Frame) with the rigid bodies' names."""
        return ((t, x) for kind, t, x in self.records() if kind == "F")

    def sent(self, i):
        """The messages to robot i's player (PerceptionMsg; t = capture time, this PC's clock)."""
        for kind, t, data in self.R:
            if kind == b"S" and data[0] == i:
                m = decode_msg(data[1:], t)
                m.t = m.t_src
                yield m

    def answers(self, i):
        """(arrival time, {names, q, gravity, t (the robot's clock), plan}) of robot i's player, every control step."""
        for kind, t, data in self.R:
            if kind == b"J" and data[0] == i:
                d = decode_joints(data[1:])
                if d:
                    yield t, d

    def clock(self, i, log):
        """(offset, spread, shots): the Motive PC's clock minus the robot's [s], from the shots that both have: a shot's first sample is the same
        instant in the message and in the log. None without one."""
        begin = {m.shot_id: m.t for m in self.sent(i) if m.event == START}
        d = [begin[s["shot_id"]] - s["t_origin"] for s in log.get("shots", []) if s.get("shot_id") in begin and "t_origin" in s]
        return (float(np.median(d)), float(np.max(np.abs(np.array(d) - np.median(d)))), len(d)) if d else None

    def robot_terminal(self, k):
        """Log k's terminal lines on this PC's clock: ([(time, line)], how the clock was matched); ([], why) if it has none."""
        i, _, data = self.logs[k]
        try:
            d = json.loads(data)
            lines = d["terminal"]["lines"]
        except (ValueError, KeyError, TypeError):
            return [], "its log has no terminal lines (a player older than 2026-12-22, or not a .json log)"
        c = self.clock(i, d)
        if c is not None:
            off, how = c[0], f"clock matched by {c[2]} shots"
        else:  # its answers carry its clock too: they arrive ~1-5 ms after they were stamped
            dt = [t - a["t"] for t, a in self.answers(i) if "t" in a]
            if not dt:
                return [(float(t), str(x)) for t, x in lines], "its own clock: NOT matched to this PC's (no shot, no answer with its time)"
            off, how = float(np.median(dt)), "clock matched by its answers (within a few ms)"
        return [(float(t) + off, str(x)) for t, x in lines], how


def report(s):
    T = [t for k, t, _ in s.R if k == b"F"]
    print(f"{s.path.name}: {s.meta.get('date', '?')}, {', '.join(s.robots)}; code on the Motive PC: {s.meta.get('version') or '?'}")
    if len(T) > 1:
        seen, loose, n = {}, 0, 0
        for _, fr in s.frames():
            n += 1
            for rb in fr.rigid_bodies:
                who = rb.name or f"id {rb.id}"
                seen[who] = seen.get(who, 0) + rb.tracking_valid
            loose += sum((m.unlabeled or m.model_id == 0) and not m.occluded for m in fr.markers)
        print(f"  Motive: {T[-1] - T[0]:.1f} s, {n} frames ({(n - 1) / (T[-1] - T[0]):.0f}/s, longest gap {1000 * np.diff(T).max():.0f} ms); "
              + ", ".join(f"{k} tracked {v / n:.0%}" for k, v in sorted(seen.items())) + f"; {loose / n:.1f} loose stickers per frame")
    for i, name in enumerate(s.robots):
        M, J = list(s.sent(i)), list(s.answers(i))
        print(f"  {name}: {len(M)} messages sent, {sum(m.event == START for m in M)} balls announced; {len(J)} answers with joint angles, "
              f"{sum('plan' in d for _, d in J)} of them with a planned hit")
    for i, name, data in s.logs:
        print(f"  {s.robots[i] if i < len(s.robots) else i}'s log {name}: {len(data) / 1e6:.2f} MB", end="")
        try:
            d = json.loads(data)
            c = s.clock(i, d)
            m = d["meta"]
            print(f"; {len(d['shots'])} shots, stopped by: {m.get('stop')}; "
                  + (f"its clock + {c[0]:.4f} s = this recording's (from {c[2]} shots, within {1000 * c[1]:.1f} ms)" if c else "no shot that both have: its clock is not matched"))
            print(f"    policy {'/'.join(str(m.get('checkpoint')).replace(chr(92), '/').split('/')[-2:])}" + (f" (sha256 {m['checkpoint_sha256']})" if m.get("checkpoint_sha256") else "")
                  + (", dry run" if m.get("dry_run") else "") + f"; code: pingpong {m.get('pingpong_version') or '?'}, RoboJuDo {m.get('robojudo_version') or '?'}")
        except (ValueError, KeyError, TypeError):
            print(" (not a shot log)")
    if not s.logs:
        print("  no log of the robot (the policy's name, the joint commands and why it stopped are in it): --add it")
    print(f"  the Motive PC's terminal: {len(s.terminal)} lines" if s.terminal else "  the Motive PC's terminal: not in it (recorded before 2026-12-22)")


def show_terminal(s):
    """Every terminal line of the run on one time line: the Motive PC program's and each robot's player's (--log), s from the first frame."""
    rows = [(t, "Motive PC", x) for t, x in s.terminal]
    for k, (i, name, _) in enumerate(s.logs):
        who = s.robots[i] if i < len(s.robots) else str(i)
        lines, how = s.robot_terminal(k)
        print(f"{who} ({name}): {len(lines)} terminal lines, {how}")
        rows += [(t, who, x) for t, x in lines]
    if not rows:
        print("no terminal lines in this recording")
        return
    T = [t for k, t, _ in s.R if k == b"F"]
    t0 = T[0] if T else min(t for t, _, _ in rows)
    w = max(len(who) for _, who, _ in rows)
    for t, who, x in sorted(rows, key=lambda r: r[0]):
        print(f"{t - t0:+9.3f}  {who:<{w}}  {x}")


class Playback:
    """The recording as the viewer would have seen it. step() does the next record; seek() goes to another second. Nothing here can reach a robot:
    the Robots are only load()ed, which makes no sender."""

    WARM = 1.0  # s worked through before the second asked for, so that the ball and the bodies are there

    def __init__(self, s, view_port):
        from run_motive_pc import Robot, load_config

        from pingpong.deploy.view_link import ViewSender

        self.s, self.tmp = s, tempfile.TemporaryDirectory()
        (cfg := Path(self.tmp.name) / "setup.yaml").write_text(s.meta["setup"], encoding="utf-8")
        motive, top, conf = load_config(cfg)
        self.robots = []
        for k, n in enumerate(s.robots):
            f = Path(self.tmp.name) / f"{n}.json"
            f.write_text(json.dumps(s.meta["calibration"][n]))
            self.robots.append(Robot(n, k + 1, dict(conf[n], calibration=str(f)), motive, top))
            self.robots[-1].say = lambda text, flush=True: None
        self.F = [(t, k) for k, (kind, t, _) in enumerate(s.R) if kind == b"F"]  # (time, record number) of Motive's frames
        self.t0, self.length = self.F[0][0], self.F[-1][0] - self.F[0][0]
        self.balls = [(m.t - self.t0, s.robots[i]) for i in range(len(s.robots)) for m in s.sent(i) if m.event == START]
        for r in self.robots:
            r.load()
        self.view = ViewSender("127.0.0.1", view_port, [r.perc.frame for r in self.robots], s.robots)
        self.seek(0.0)

    def seek(self, second):
        from pingpong.deploy.ball_picture import BallPicture

        self.start = self.now = min(max(second, 0.0), self.length)
        first = next((k for t, k in self.F if t - self.t0 >= self.start - self.WARM), self.F[0][1])
        for r in self.robots:
            r.load()
        self.picture, self.it, self.end = BallPicture([r.perc for r in self.robots]), self.s.records(0 if first == self.F[0][1] else first), False
        self.view.reset()

    def step(self):
        """The next record. Returns the second of a frame that is to be shown, None for the others; end: there are no more."""
        kind, t, x = next(self.it, ("", 0.0, None))
        self.end = not kind
        if kind == "S":
            self.view.message(*x)
        elif kind == "J":
            self.view.joints(*x, t)
        elif kind == "F":
            raw = [r.raw(x, t) for r in self.robots]
            for r, f in zip(self.robots, raw):
                r.perc.process(f)
            self.frame = (raw[0], self.picture.step(raw[0].t), t)
            if t - self.t0 >= self.start:
                self.now = t - self.t0
                return self.now
        return None

    def show(self, note=""):
        self.view.notes[0] = note
        self.view.frame(*self.frame)

    def close(self):
        self.view.close()
        self.tmp.cleanup()


def play(s, speed, start, look, viewer=True, keys=None):
    """viewer=False, keys: for the test (it brings its own window's end and its own keys)."""
    if not s.meta.get("calibration") or sum(k == b"F" for k, _, _ in s.R) < 2:
        sys.exit("there is nothing to play in it")
    if viewer is True:
        with socket.socket() as x:  # a port of its own: a window that `run --view` uses is left alone
            x.bind(("127.0.0.1", 0))
            port = x.getsockname()[1]
        window = subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent / "mujoco_viewer.py"), "--listen", f"127.0.0.1:{port}", "--look", look],
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
        closed = lambda: window.poll() is not None  # noqa: E731
    else:
        window, (port, closed) = None, viewer
    p = Playback(s, port)
    if keys is None:
        keys = queue.Queue()
        threading.Thread(target=lambda: [keys.put(line.strip().lower()) for line in sys.stdin], daemon=True).start()
    for n in s.robots:
        at = [f"{t:.1f}" for t, who in p.balls if who == n]
        print(f"balls coming at {n}: " + (", ".join(at) + " s" if at else "none"))
    print("Enter = pause / go on, a number = go to that second, x0.25 = speed, q = end (or close the window)", flush=True)
    pause, base, t_said = False, None, 0.0
    try:
        while not p.view.connected and not closed():
            time.sleep(0.05)
        p.seek(start)
        while not closed():
            while not keys.empty():
                k = keys.get()
                try:
                    if k == "q":
                        return
                    if k == "":
                        pause = not pause
                        if p.end:
                            p.seek(0.0)
                            pause = False
                    elif k[0] == "x":
                        speed = min(max(float(k[1:]), 0.02), 10.0)
                    else:
                        p.seek(float(k))
                        pause = False
                    base = None
                except ValueError:
                    print("Enter, a number of seconds, x<speed> or q")
            note = f"{p.now:.1f} s" + ("" if speed == 1 else f" x{speed:g}") + (" the end" if p.end else " paused" if pause else "")
            if time.perf_counter() - t_said > (1.0 if pause or p.end else 0.25):
                t_said = time.perf_counter()
                print(f"\r  {note} of {p.length:.1f} s        ", end="", flush=True)
            if pause or p.end:
                p.view.notes[0] = note
                p.view.again()
                time.sleep(0.1)
                base = None
                continue
            t = p.step()
            if t is None:
                continue
            if base is None:
                base = (time.perf_counter(), t)
            ahead = base[0] + (t - base[1]) / speed - time.perf_counter()
            if ahead > 0:
                time.sleep(ahead)
            p.show(note)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        p.close()
        if window is not None and window.poll() is None:
            window.terminate()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--extract", action="store_true", help="write the robots' logs as files next to the recording")
    ap.add_argument("--add", nargs=2, metavar=("ROBOT", "LOG"), help="put this log into the recording")
    ap.add_argument("--play", action="store_true", help="watch it in the 3D window")
    ap.add_argument("--speed", type=float, default=1.0, help="--play: 0.25 = a quarter of the real speed")
    ap.add_argument("--start", type=float, default=0.0, metavar="S", help="--play: from this second on")
    ap.add_argument("--look", choices=["all", "1", "2"], default="all", help="--play: the first view, as in mujoco_viewer.py")
    ap.add_argument("--terminal", action="store_true", help="print what the Motive PC's and the robots' terminals said, on one time line")
    a = ap.parse_args(argv)
    s = Session(a.file)
    if a.add:
        name, log = a.add
        if name not in s.robots:
            sys.exit(f"{name}: the recording has {', '.join(s.robots)}")
        data = Path(log).read_bytes()
        if any(i == s.robots.index(name) and d == data for i, _, d in s.logs):
            sys.exit(f"{Path(log).name} is already in it")
        recording.append_log(a.file, s.robots.index(name), log, data)
        s = Session(a.file)
    report(s)
    if a.terminal:
        show_terminal(s)
    if a.extract:
        for k, (i, name, data) in enumerate(s.logs):
            out = s.path.with_name(f"{s.path.stem}_{s.robots[i]}" + (f"_{k + 1}" if sum(x[0] == i for x in s.logs) > 1 else "") + Path(name).suffix)
            out.write_bytes(data)
            print(f"-> {out}")
    if a.play:
        play(s, a.speed, a.start, a.look)
    return 0


if __name__ == "__main__":
    sys.exit(main())
