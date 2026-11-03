"""Manual planner: the policy alone, live - a person types the plans (scripts/deploy/planner_console.py, another terminal) and the
swing clock takes them as it takes the planner's. No ball, no estimator, no planner: what the policy is told is exactly what was typed.

A command names a swing and nudges it from that swing's DEFAULT target: the typical row of the planner table the run was trained on
(the medoid of the rows within the planner's reach box - the clip's own strike is not one: the planner's face normal and racket
velocity come from the ball's physics and differ from the clip's by 40-80 deg). So a bare swing name is a target the policy saw
thousands of times, and every nudge is a test of how far from that it still follows.

    <swing> [dx= dy= dz=] [in=] [step=F,L] [speed=] [up=] [yaw=]     a swing (name, unique part of a name, or number from `list`)
    random [<swing>]                                                  a random training row (of that swing, or any)
    replan [dx= dy= dz= speed= up= yaw=]                              move the target of the swing in progress (relative to its target)
    again | list | status | help

    dx dy dz   racket target offset (table frame: x toward the net, y left, z up); metres, or with a unit: 3cm, 30mm
    in         s from now to the strike (default: the swing's lead + 0.2 s; at least its lead)
    step       the station step forward, left (m); the target moves with it
    speed      x the racket velocity;  up / yaw   the face normal turned up (toward vertical) / left about vertical, degrees

Limits are the planner's: y and z offsets within its reach box, the step within the run's footwork range, the strike no sooner than
the swing's lead (a refusal says why). Outside the training rows in x, normal or speed is allowed with a warning.

ManualPipeline has BallPipeline's interface (the runtime swaps it in: RuntimeConfig.manual_port). Commands arrive as UDP text on a
listener thread; the runtime takes them in its control thread (manual_tick) and answers to the sender: a reply at once, and a result
when the swing is over (racket_report: the paddle face's closest approach to the target, as scripts/deploy/analyze_shots.py).
"""

from __future__ import annotations

import queue
import re
import socket
import threading

import numpy as np

from pingpong.deploy.swing_clock import SWING, WAIT

PORT = 7790
KEYS = ("dx", "dy", "dz", "in", "step", "speed", "up", "yaw")
REPLAN_KEYS = ("dx", "dy", "dz", "speed", "up", "yaw")
MAX_IN = 3.0  # s: the latest strike a command may ask for
X_SLACK = 0.02  # m past the training rows' x range before the warning
NORMAL_WARN = 10.0  # deg from the nearest training normal before the warning
HELP = "\n\n".join(__doc__.split("\n\n")[2:4])


def _length(s):
    m = re.fullmatch(r"([+-]?[0-9.]+)(mm|cm|m)?", s)
    if m is None:
        raise ValueError(f"not a length: {s!r} (e.g. 0.03, 3cm, 30mm)")
    return float(m.group(1)) * {"mm": 0.001, "cm": 0.01, "m": 1.0, None: 1.0}[m.group(2)]


def turn(n, up_deg=0.0, yaw_deg=0.0):
    """The normal turned up by up_deg (toward +z, in the plane of n and z) and then left by yaw_deg about z."""
    n = np.asarray(n, float)
    if up_deg:
        a = np.cross(n, [0.0, 0.0, 1.0])
        if np.linalg.norm(a) > 1e-9:
            a /= np.linalg.norm(a)
            t = np.radians(up_deg)
            n = n * np.cos(t) + np.cross(a, n) * np.sin(t) + a * (a @ n) * (1 - np.cos(t))
    if yaw_deg:
        c, s = np.cos(np.radians(yaw_deg)), np.sin(np.radians(yaw_deg))
        n = np.array([c * n[0] - s * n[1], s * n[0] + c * n[1], n[2]])
    return n / np.linalg.norm(n)


def racket_report(rec):
    """The swing's racket against its (last) target, from a shot record's steps: the paddle face's closest approach to the target
    within 0.1 s of the commanded strike (1 ms grid), when, the face normal's angle there, and the pelvis against the station.
    analyze_shots.shot_report's racket numbers, for one shot. None if the record has no strike."""
    F, plans = rec.get("step_fields"), rec.get("plans")
    if not F or not plans or not rec.get("steps"):
        return None
    S = np.array(rec["steps"], float)
    col = {k: i for i, k in enumerate(F)}
    hit = np.nonzero((S[:, col["mode"]] == SWING) & (S[:, col["tts"]] <= 1e-6))[0]
    if not len(hit):
        return None
    ts = S[:, col["t"]]
    t_hit = ts[hit[0]]
    grid = np.arange(max(t_hit - 0.1, ts[0]), min(t_hit + 0.1, ts[-1]), 0.001)
    if len(grid) < 2:
        return None
    sel = lambda names: np.stack([np.interp(grid, ts, S[:, col[k]]) for k in names], 1)  # noqa: E731
    Fg, Tg, Ng = sel(("face_x", "face_y", "face_z")), sel(("tp_x", "tp_y", "tp_z")), sel(("n_x", "n_y", "n_z"))
    i = int(np.argmin(np.linalg.norm(Fg - Tg, axis=1)))
    tn = np.asarray(plans[-1]["normal"], float)
    nerr = float(np.degrees(np.arccos(np.clip(Ng[i] @ tn / max(np.linalg.norm(Ng[i]) * np.linalg.norm(tn), 1e-9), -1, 1))))
    pel = S[hit[0], [col["pelvis_x"], col["pelvis_y"]]]
    return dict(err_mm=(Fg[i] - Tg[i]) * 1000, dt_ms=(grid[i] - t_hit) * 1000, normal_deg=nerr,
                station_err_mm=(pel - np.asarray(plans[-1]["step"], float)) * 1000)


class ManualPipeline:
    def __init__(self, clock, lib, targets_npz, reach, fwx, fwy, dt=0.02, port=PORT, host="127.0.0.1", listen=True):
        """clock: the SwingClock; lib: the SwingLibrary; targets_npz: the run's planner table (command.planner_targets); reach: the
        planner's (lat, lo, hi); fwx, fwy: per swing, the largest forward / sideways station step. listen=False: no socket (tests
        call handle() directly)."""
        self.clock, self.lib, self.dt = clock, lib, float(dt)
        self.lat, self.lo, self.hi = (float(x) for x in reach)
        self.fwx, self.fwy = np.asarray(fwx, float), np.asarray(fwy, float)
        t = np.load(targets_npz)
        if [str(x) for x in t["names"]] != list(lib.names):
            raise ValueError(f"{targets_npz}: its swings differ from the swing library's")
        if not np.allclose(t["ref_pos"], lib.strike_pos, atol=1e-3):
            raise ValueError(f"{targets_npz} was built from another swing library (reference strikes differ)")
        self.rows, self.default = [], []
        for c in range(len(lib)):
            m = t["swing"] == c
            P, V, N = (np.asarray(t[k][m], float) for k in ("p_face", "v_racket", "normal"))
            d = P - lib.strike_pos[c]
            keep = (np.abs(d[:, 1]) <= self.lat) & (d[:, 2] >= self.lo) & (d[:, 2] <= self.hi)  # as the training keeps them
            P, V, N = P[keep], V[keep], N[keep]
            if not len(P):  # a swing the planner never chooses (the training gave it no rally swings): refused
                self.rows.append(None)
                self.default.append(None)
                continue
            X = np.concatenate([P / 0.05, V / 0.5, N / np.radians(10.0)], 1)  # 5 cm ~ 0.5 m/s ~ 10 deg
            j = int(np.argmin(np.linalg.norm(X - np.median(X, 0), axis=1)))
            self.rows.append((P, V, N))
            self.default.append(dict(p=P[j], v=V[j], n=N[j] / np.linalg.norm(N[j])))
        self.rng = np.random.default_rng(0)
        self.shot = self.record = None
        self.last_cmd = None
        self.client = None  # the last console's address: where results go
        self._inbox = queue.Queue()
        self.sock = None
        if listen:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                self.sock.bind((host, int(port)))
            except OSError as e:
                self.sock.close()
                raise OSError(f"manual planner: cannot listen on {host}:{port} ({e.strerror}) - another player with --manual still "
                              f"running? Stop it, or use another port (run_pingpong.py --manual {int(port) + 1}, planner_console.py "
                              f"--port {int(port) + 1})") from e
            self.sock.settimeout(0.2)
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._listen, daemon=True, name="manual-planner")
            self._thread.start()

    # ---- the console link ---------------------------------------------------------------------------------------------------
    def _listen(self):
        while not self._stop.is_set():
            try:
                data, addr = self.sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            self._inbox.put((data.decode("utf-8", "replace").strip(), addr))

    def take(self):
        """The commands received since the last call: [(text, sender)]."""
        out = []
        while True:
            try:
                out.append(self._inbox.get_nowait())
            except queue.Empty:
                return out

    def send(self, addr, text):
        if self.sock is not None and addr is not None:
            try:
                self.sock.sendto(text.encode(), addr)
            except OSError:
                pass

    # ---- commands -----------------------------------------------------------------------------------------------------------
    @staticmethod
    def alias(name):
        """A swing's short name: forehand -> fh, backhand -> bh, no yt_ (forehand_t100 -> fh_t100, yt_bh_flick_t125 -> bh_flick_t125)."""
        n = name.replace("forehand", "fh").replace("backhand", "bh")
        return n[3:] if n.startswith("yt_") else n

    def swing_index(self, word):
        """A swing by number, name, short name, or a part of either that only one swing has. Refuses a swing without training rows."""
        names = self.lib.names
        if re.fullmatch(r"[0-9]+", word):
            c = int(word)
            if c >= len(names):
                raise ValueError(f"no swing {c} (0-{len(names) - 1}; `list`)")
        elif word in names or word in [self.alias(n) for n in names]:
            c = names.index(word) if word in names else [self.alias(n) for n in names].index(word)
        else:
            hits = [c for c, n in enumerate(names) if word in n or word in self.alias(n)]
            if len(hits) != 1:
                raise ValueError(f"{'no' if not hits else 'more than one'} swing matches {word!r}"
                                 + (f": {[names[c] for c in hits]}" if hits else " (`list`)"))
            c = hits[0]
        if self.rows[c] is None:
            raise ValueError(f"{names[c]}: the run never trained it with planner targets (the planner does not choose it)")
        return c

    def lead(self, c):
        """The soonest strike after a plan for swing c (s): its clip from the ready frame, no hold."""
        return (int(self.lib.strike_idx[c]) + 1) * self.dt

    def _args(self, words, allowed):
        a = {}
        for w in words:
            if "=" not in w:
                raise ValueError(f"{w!r}: expected key=value ({', '.join(allowed)})")
            k, v = w.split("=", 1)
            if k not in allowed:
                raise ValueError(f"unknown {k!r} (have: {', '.join(allowed)})")
            if k in ("dx", "dy", "dz"):
                a[k] = _length(v)
            elif k == "step":
                parts = v.split(",")
                if len(parts) != 2:
                    raise ValueError("step=F,L (forward, left; m)")
                a[k] = np.array([_length(x) for x in parts])
            else:
                try:
                    a[k] = float(v)
                except ValueError:
                    raise ValueError(f"{k}={v!r}: not a number") from None
        return a

    def _check(self, c, p, v, n, step):
        """Refusals (the planner's limits) raise; returns the warnings (outside the training rows)."""
        d = p - self.lib.strike_pos[c] - np.array([step[0], step[1], 0.0])
        if abs(step[0]) > self.fwx[c] + 1e-9 or abs(step[1]) > self.fwy[c] + 1e-9:
            raise ValueError(f"step ({step[0]:+.2f}, {step[1]:+.2f}) beyond this swing's footwork (+-{self.fwx[c]:.2f}, +-{self.fwy[c]:.2f} m)")
        if abs(d[1]) > self.lat + 1e-9:
            raise ValueError(f"target {d[1] * 100:+.1f} cm sideways of the swing's strike: beyond the reach box (+-{self.lat * 100:.0f} cm; "
                             "step= moves the station and the target with it)")
        if not self.lo - 1e-9 <= d[2] <= self.hi + 1e-9:
            raise ValueError(f"target {d[2] * 100:+.1f} cm in height from the swing's strike: beyond the reach box "
                             f"({self.lo * 100:+.0f} to {self.hi * 100:+.0f} cm)")
        P, V, N = self.rows[c]
        dx = P[:, 0] - self.lib.strike_pos[c][0]
        warn = []
        if not dx.min() - X_SLACK <= d[0] <= dx.max() + X_SLACK:
            warn.append(f"x offset {d[0] * 100:+.1f} cm: training rows {dx.min() * 100:+.1f}..{dx.max() * 100:+.1f} cm")
        ang = np.degrees(np.arccos(np.clip((N / np.linalg.norm(N, axis=1, keepdims=True)) @ n, -1, 1))).min()
        if ang > NORMAL_WARN:
            warn.append(f"normal {ang:.0f} deg from the nearest training normal")
        sp, S = np.linalg.norm(v), np.linalg.norm(V, axis=1)
        if not S.min() * 0.97 <= sp <= S.max() * 1.03:
            warn.append(f"racket speed {sp:.2f} m/s: training {S.min():.2f}-{S.max():.2f}")
        return warn

    def parse(self, text):
        """A command -> (kind, value): ("swing", plan), ("replan", nudges), ("text", reply), ("again", None). Raises ValueError with
        the reason for anything refused."""
        words = text.split()
        if not words:
            raise ValueError("empty command (`help`)")
        w0, rest = words[0].lower(), words[1:]
        if w0 in ("help", "?"):
            return "text", HELP
        if w0 == "list":
            return "text", self.listing()
        if w0 == "status":
            return "status", None
        if w0 == "again":
            if self.last_cmd is None:
                raise ValueError("no swing yet")
            return self.parse(self.last_cmd)
        if w0 == "replan":
            return "replan", self._args(rest, REPLAN_KEYS)
        if w0 == "random":
            c = (self.swing_index(rest[0]) if rest and "=" not in rest[0]
                 else int(self.rng.choice([k for k in range(len(self.lib)) if self.rows[k] is not None])))
            a = self._args([w for w in rest if "=" in w], ("in", "step"))
            P, V, N = self.rows[c]
            j = int(self.rng.integers(len(P)))
            base, label = dict(p=P[j], v=V[j], n=N[j] / np.linalg.norm(N[j])), f"training row {j} of {len(P)}"
        else:
            c = self.swing_index(words[0])
            a = self._args(rest, KEYS)
            base, label = self.default[c], "default"
        step = a.get("step", np.zeros(2))
        p = base["p"] + np.array([a.get("dx", 0.0), a.get("dy", 0.0), a.get("dz", 0.0)]) + np.array([step[0], step[1], 0.0])
        v = base["v"] * a.get("speed", 1.0)
        n = turn(base["n"], a.get("up", 0.0), a.get("yaw", 0.0))
        t_in = a.get("in", self.lead(c) + 0.2)
        if t_in < self.lead(c) - 1e-9:
            raise ValueError(f"in={t_in:.2f} s: {self.lib.names[c]} needs at least {self.lead(c):.2f} s (its swing to the strike)")
        if t_in > MAX_IN:
            raise ValueError(f"in={t_in:.2f} s: at most {MAX_IN:.1f} s")
        if not 0.3 <= a.get("speed", 1.0) <= 2.0:
            raise ValueError("speed between 0.3 and 2")
        if max(abs(a.get("up", 0.0)), abs(a.get("yaw", 0.0))) > 45.0:
            raise ValueError("up / yaw within +-45 deg")
        warn = self._check(c, p, v, n, step)
        self.last_cmd = text
        return "swing", dict(swing=c, t_strike=t_in, p_face=p, v_racket=v, normal=n, step=step, valid=True, warn=warn, label=label,
                             nudge=np.array([a.get("dx", 0.0), a.get("dy", 0.0), a.get("dz", 0.0)]), text=text,
                             turned=(a.get("up", 0.0), a.get("yaw", 0.0)))

    def replanned(self, nudge):
        """The swing in progress' target moved by a replan's nudges (relative to its current target). Raises if beyond the limits."""
        pl = self.shot["plan"]
        p = pl["p_face"] + np.array([nudge.get("dx", 0.0), nudge.get("dy", 0.0), nudge.get("dz", 0.0)])
        v = pl["v_racket"] * nudge.get("speed", 1.0)
        n = turn(pl["normal"], nudge.get("up", 0.0), nudge.get("yaw", 0.0))
        warn = self._check(pl["swing"], p, v, n, pl["step"])
        return dict(pl, p_face=p, v_racket=v, normal=n, warn=warn)

    def listing(self):
        L = [f"{'#':>2} {'swing':18s} {'short':14s} {'lead s':>6}  default target - its strike (cm)  speed  step max F/L (m)"]
        for c, n in enumerate(self.lib.names):
            if self.default[c] is None:
                L.append(f"{c:2d} {n:18s} {self.alias(n):14s}   (not trained with planner targets: refused)")
                continue
            d = (self.default[c]["p"] - self.lib.strike_pos[c]) * 100
            L.append(f"{c:2d} {n:18s} {self.alias(n):14s} {self.lead(c):6.2f}  ({d[0]:+5.1f} {d[1]:+5.1f} {d[2]:+5.1f})"
                     f"                {np.linalg.norm(self.default[c]['v']):4.1f}   {self.fwx[c]:.2f} / {self.fwy[c]:.2f}")
        L.append(f"reach box from a swing's strike: y +-{self.lat * 100:.0f} cm, z {self.lo * 100:+.0f} to {self.hi * 100:+.0f} cm")
        return "\n".join(L)

    @staticmethod
    def describe(pl, names):
        s = (f"{names[pl['swing']]} ({pl['label']}): strike in {pl['t_strike']:.2f} s, step ({pl['step'][0]:+.2f}, {pl['step'][1]:+.2f}) m, "
             f"target ({pl['p_face'][0]:+.3f}, {pl['p_face'][1]:+.3f}, {pl['p_face'][2]:+.3f}) m")
        if np.any(pl["nudge"]):
            s += " = default + (" + ", ".join(f"{x * 100:+.1f}" for x in pl["nudge"]) + ") cm"
        s += f", racket {np.linalg.norm(pl['v_racket']):.2f} m/s"
        if any(pl.get("turned", (0.0, 0.0))):
            s += f", face normal turned up {pl['turned'][0]:+.0f} / left {pl['turned'][1]:+.0f} deg"
        return s + "".join(f"\n  WARNING (outside training): {w}" for w in pl.get("warn", []))

    # ---- BallPipeline's interface (the runtime) -----------------------------------------------------------------------------
    @property
    def active(self):
        return self.shot is not None

    def start_shot(self, t_origin, aim_u=None, record=None, oracle_state=None, plan=None):
        self.shot = dict(t0=t_origin, plan=plan, applied=False, swung=False)
        self.record = record if record is not None else {}
        self.record.update(played=False, late=False, switches=0, replans=0, manual=plan["text"])
        return self.shot

    def over(self):
        """The swing was applied and the clock is back to waiting."""
        return self.shot is not None and self.shot["swung"] and self.clock.mode == WAIT

    def step(self, t, k_now):
        sh = self.shot
        if sh is None:
            return []
        if not sh["applied"]:
            sh["applied"] = True
            pl = sh["plan"]
            late = self.clock.apply_plan(pl, pl["step"], k_now) < 0
            self.record.update(played=True, late=late, swing=self.lib.names[pl["swing"]], step=[float(x) for x in pl["step"]])
            self._note("full", t, pl)
        if self.clock.mode == SWING:
            sh["swung"] = True
        return []

    def replan(self, plan, t, k_now):
        """Apply a re-plan to the swing in progress (the control thread). Returns whether the clock took it (not in the last
        freeze steps)."""
        if not self.clock.apply_replan(plan, k_now):
            return False
        self.shot["plan"] = plan
        self.record["replans"] += 1
        self._note("replan", t, plan)
        return True

    def _note(self, kind, t, pl):
        if "plans" not in self.record:
            return
        L = lambda x: [round(float(v), 5) for v in np.ravel(x)]  # noqa: E731
        nan3 = [float("nan")] * 3
        t_use = round(float(t - self.shot["t0"]), 4)
        self.record["plans"].append(dict(kind=kind, t_use=t_use, t_av=t_use, swing=self.lib.names[pl["swing"]], t_strike=float(pl["t_strike"]),
                                         p_ball=nan3, v_ball=nan3, p_face=L(pl["p_face"]), v_racket=L(pl["v_racket"]), normal=L(pl["normal"]),
                                         step=L(pl["step"]), hold=int(self.clock.hold), clip_t=int(self.clock.t), tp=L(self.clock.tp),
                                         manual=pl["text"]))

    def add_frame(self, t_capture, pos, t_arrival):
        pass

    def stop_jobs(self):
        pass

    def finish(self):
        if self.shot is not None:
            self.record.update(first_plan_s=0.0, compute_ms=[])
        return self.record

    def end_shot(self):
        self.shot, self.record = None, None

    def close(self):
        if self.sock is not None:
            self._stop.set()
            self.sock.close()
            self.sock = None
