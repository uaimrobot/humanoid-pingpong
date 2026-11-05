"""The player: the table-tennis brain on the robot's side, free of any simulator and robot SDK.

    rt = PingPongRuntime(checkpoint)
    rt.on_perception(msg)         # every perception message (perception.py: pelvis pose, ball samples, shot start / end; table frame)
    out = rt.step(now, q, dq, ang_vel_b, gravity_b)   # every 20 ms: the robot's signals in -> joint targets out

Perception normally runs as its own program (scripts/deploy/run_perception.py) and the messages arrive over UDP; for single-process
simulations the runtime can own one: PingPongRuntime(checkpoint, frame=table_frame) and rt.on_frame(raw mocap frame).

Everything is in seconds on ONE clock: the messages' capture times and the `now` passed to step() (the robot's computer's clock, or a
simulation's world clock). Joint arrays are in the policy's joint order (JointMap converts from / to the motors').

Shot recorder (cfg.record_shots): each record in rt.shots also gets the ball samples received ("ball": [t, x, y, z]), every plan
applied ("plans": the planner's predicted ball at the strike, the racket target, ...: ball_pipeline._note_plan) and, every step from
the shot's start to `record_after` s past its end, the swing clock and the paddle face from the joint angles ("steps": STEP_FIELDS);
times are seconds after the shot's origin, positions in the table frame. scripts/deploy/analyze_shots.py reads them.

Shadow swings (cfg.script_plans = a shot log): the policy alone - the log's plans are applied to the swing clock on a timer
(script_plans.ScriptPipeline in place of the BallPipeline), the balls perception reports are ignored, the pelvis pose is used.
Manual planner (cfg.manual_port): the policy alone, live - plans typed in scripts/deploy/planner_console.py arrive over UDP
(manual_plans.ManualPipeline in place of the BallPipeline); balls ignored, every swing recorded, its racket result sent back.

Inside: perception messages -> BallPipeline (OnlineEstimator + FastPlanner jobs, results applied to the SwingClock) -> observation ->
Actor -> joint targets. The same classes run in scripts/main/live_mujoco.py.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from pingpong import paths
from pingpong.deploy import ball_pipeline as bp
from pingpong.deploy.actor import Actor, JointMap
from pingpong.deploy.library import SwingLibrary
from pingpong.deploy.observation import build_obs, forward_xy
from pingpong.deploy.pelvis_gate import PelvisGate
from pingpong.deploy.perception import END, START, Perception
from pingpong.deploy.manual_plans import ManualPipeline, racket_report
from pingpong.deploy.script_plans import ScriptPipeline
from pingpong.deploy.ball_markers import DETECTOR
from pingpong.deploy.body_fk import BodyFK
from pingpong.deploy.shot_detector import ShotDetector
from pingpong.deploy.swing_clock import WAIT, SwingClock


@dataclass
class RuntimeConfig:
    dt: float = 0.02
    cam_hz: float = 240.0
    noise: float = 0.001  # m per axis: the estimator's gate and fit weights
    latency: float = 0.010  # s, capture to the estimator: where the first plan job is scheduled (the sim's OptiTrack preset)
    gate_sigma: float = 8.0
    fit_window: float = 0.10
    replan_dt: float = 0.04
    late_commit: bool = True
    commit_every: int = 2
    commit_until: float = 0.6
    freeze_steps: int = 3
    net_margin: float = 0.06
    lat_comfort: float = 0.15
    avoid_late: bool = False  # the planner prefers a footwork step / stroke type that starts on time over a late swing (opt-in)
    late_types: tuple = ()  # with avoid_late: for the balls late anyway, these stroke types first (the sim-tested: forehand, backhand)
    planner_paddle_e: float = None  # the paddle restitution the planner assumes; None: ball.yaml's
    compute_scale: float = 1.0
    threaded: bool = False  # run the estimator + planner jobs on a worker thread (the robot); False: in the caller's thread, their
    # computation time delaying only when their results are usable (the simulators)
    restep: int | None = None  # None: the run's
    wait_hold: int = 75  # eval_mujoco.HWAIT: the ready hold shown while waiting
    pelvis_timeout: float = 0.05  # s: a pelvis pose older than this is stale
    pelvis_extrapolate: bool = True  # carry the pelvis pose forward from its capture to `now` at its fitted velocity
    pelvis_fit_n: int = 6  # samples of the velocity fit
    pelvis_gate: bool = True  # leave out Motive's bad solves of the pelvis (pelvis_gate.py)
    pelvis_max_ahead: float = 0.10  # s: the longest extrapolation
    detector: dict = field(default_factory=dict)  # ShotDetector overrides
    ball: str = "covered"  # in-process perception (set_frame): covered (one marker) | stickers (ball_markers.py)
    record_shots: bool = False  # the shot recorder (see the module docstring): ball samples, plans, paddle face per step
    record_after: float = 0.4  # s: the steps recorded past a shot's end
    racket_z_offset: float = 0.0  # m: added to the racket target's height in the observation (the arm sags below its target)
    script_plans: str | None = None  # shadow swings: a shot log whose plans are replayed without a ball (script_plans.py)
    script_start: float = 3.0  # s of policy steps (advance()) before the first scripted shot
    script_gap: float = 1.0  # s between a scripted swing's end (the clock back to waiting) and the next shot
    script_repeat: int = 1
    manual_port: int | None = None  # manual planner: plans typed in scripts/deploy/planner_console.py, UDP to this port (manual_plans.py)
    manual_host: str = "127.0.0.1"  # the interface it listens on (0.0.0.0: a console on another computer)


# one row of a record's "steps": time after the origin, swing clock (mode, hold, clip frame, time to strike, target), paddle face (from
# the joints and the pelvis pose the policy sees) and its normal (the swing's sign), pelvis position and heading
STEP_FIELDS = ("t", "mode", "hold", "clip_t", "tts", "tp_x", "tp_y", "tp_z", "face_x", "face_y", "face_z", "n_x", "n_y", "n_z",
               "pelvis_x", "pelvis_y", "pelvis_z", "yaw", "tilt", "grav_err", "g_imu_x", "g_imu_y", "g_imu_z", "g_mocap_x", "g_mocap_y", "g_mocap_z")
# tilt: the pelvis up axis from vertical (deg) as perception reports it; grav_err: the angle between the gravity direction that pose
# implies in the pelvis frame and the IMU's (deg): ~0 for a good pose, ~100-180 for a pelvis Motive solved upside down.
# g_imu, g_mocap: those two gravity directions (unit, pelvis frame): a steady difference is the rigid body's pitch / roll mount error
# (pelvis_height.axes_offset), which the recorded face carries and the policy does not.
# Each record also gets "joint_names", "q" (joint angles, policy order, one row per step) and "q_target" (the targets sent).
FACE_BODY = "right_paddle_face"


class PingPongRuntime:
    def __init__(self, checkpoint, frame=None, cfg=None, clock=time.perf_counter, actor_path=None, seed=0):
        """checkpoint: a training checkpoint (<run>/model_N.pt; its run's params/training.yaml sets the planner and the swing
        library). frame: a TableFrame to run perception in this process (single-process simulations; set_frame() later works too);
        None when perception is its own program. actor_path: load the actor from this .npz/.pt instead (no torch: Actor.export_npz)."""
        self.cfg, self.clock = cfg or RuntimeConfig(), clock
        c = self.cfg
        cmd, opts = bp.run_settings(checkpoint)
        self.lib = SwingLibrary(paths.resolve(cmd["motion_file"]))
        self.planner = bp.make_planner(cmd, opts, net_margin=c.net_margin, lat_comfort=c.lat_comfort, avoid_late=c.avoid_late,
                                       late_types=tuple(c.late_types), paddle_e=c.planner_paddle_e)
        self.actor = Actor(actor_path or checkpoint)
        self.jmap = JointMap(self.lib.joint_names)
        self.swing = SwingClock(self.lib, c.dt, wait_hold=c.wait_hold, freeze_steps=c.freeze_steps,
                                restep_min=bp.restep_steps(cmd, c.restep), lat_comfort=c.lat_comfort, lateral_limits=self.planner.fwy)
        if c.script_plans and c.manual_port:
            raise ValueError("script_plans and manual_port: one or the other")
        if c.script_plans:
            self.pipe = ScriptPipeline(c.script_plans, self.swing, self.lib.names, repeat=c.script_repeat)
        elif c.manual_port:
            self.pipe = ManualPipeline(self.swing, self.lib, paths.resolve(cmd["planner_targets"]),
                                       (self.planner.lat, self.planner.lo, self.planner.hi), self.planner.fwx, self.planner.fwy, dt=c.dt,
                                       port=c.manual_port, host=c.manual_host)
        else:
            self.pipe = bp.BallPipeline(self.planner, self.swing, dt=c.dt, cam_hz=c.cam_hz, noise=c.noise, gate_sigma=c.gate_sigma,
                                        fit_window=c.fit_window, latency=c.latency, replan_dt=c.replan_dt, late_commit=c.late_commit,
                                        commit_every=c.commit_every, commit_until=c.commit_until, compute_scale=c.compute_scale,
                                        timer=time.perf_counter, threaded=c.threaded, time_fn=clock)
        self.perception = None
        if frame is not None:
            self.set_frame(frame)
        self.rng = np.random.default_rng(seed)
        self.with_normal = self.actor.obs_dim == 107
        self.face_fk = BodyFK([FACE_BODY]) if c.record_shots or c.manual_port else None  # (manual: every swing's result)
        bp.warm_up(self.planner)
        self.reset()

    # ---- state ------------------------------------------------------------------------------------------------------------
    def reset(self):
        """Back to waiting: the ready-hold goal terms, no shot, no action history. (The mocap state is kept.)"""
        self.swing.reset()
        if self.perception is not None:
            self.perception.reset()
        self.pipe.end_shot()
        self.last_action = np.zeros(len(self.lib.joint_names))
        self.pelvis = None  # (position, rotation, capture time) in the table frame
        self.pelvis_hist = []  # [(t, position, yaw)] of the latest samples (yaw unwrapped)
        self.pelvis_gate = PelvisGate()
        self.n_msgs = self.n_pelvis_msgs = 0  # perception messages received, and those with the pelvis (the stale-pose watchdog's diagnosis)
        self.shot_t0 = None
        self.shot_id = None  # the perception shot being played (None: none, or one seen while busy)
        self._last_shot_id = 0
        self.shots = []  # one record per shot: the pipeline's fields + t_origin, end reason
        self.n_busy = 0  # shots seen while the swing clock was busy (not planned)
        self._tail = None  # the shot recorder after a shot's end: (record, origin, record until)
        self._rec_now = None  # the record whose latest step still waits for its joint targets
        self.n_frames = 0
        self.n_steps = 0  # advance() calls (the policy's own steps)
        self._script_next = None  # when the next scripted shot starts

    def close(self):
        self.pipe.close()

    @property
    def waiting(self):
        return self.swing.mode == WAIT

    # ---- perception -------------------------------------------------------------------------------------------------------
    def set_frame(self, frame, detector_kw=None, pelvis_mount=None):
        """Run perception in this process (single-process simulations) with this TableFrame."""
        kw = dict(self.cfg.detector if detector_kw is None else detector_kw)
        for k, v in DETECTOR[self.cfg.ball].items():
            kw.setdefault(k, v)
        kw["line_tol"] = max(kw["line_tol"], 4.0 * self.cfg.noise)  # a ball's samples lie within a few sigma of a line
        self.perception = Perception(frame, ShotDetector(**kw), pelvis_mount, ball=self.cfg.ball)

    @property
    def frame(self):
        return None if self.perception is None else self.perception.frame

    def on_frame(self, f):
        """A RAW mocap frame, through this process's perception (set_frame first)."""
        if self.perception is None:
            return
        for m in self.perception.process(f):
            self.on_perception(m)

    def on_perception(self, m):
        """One perception message: the pelvis pose, and the incoming ball's samples and shot events."""
        self.n_frames += 1
        self.n_msgs += 1
        if m.pelvis_pos is not None:
            self.n_pelvis_msgs += 1
            pos, R = np.asarray(m.pelvis_pos, float), np.asarray(m.pelvis_R, float)
            yaw = float(np.arctan2(R[1, 0], R[0, 0]))
            if not self.cfg.pelvis_gate or self.pelvis_gate.accept(m.t, pos, yaw):
                self.pelvis = (pos, R, m.t)
                if self.pelvis_hist:
                    yaw = self.pelvis_hist[-1][2] + (yaw - self.pelvis_hist[-1][2] + np.pi) % (2 * np.pi) - np.pi  # unwrapped
                self.pelvis_hist = (self.pelvis_hist + [(m.t, pos, yaw)])[-self.cfg.pelvis_fit_n:]
        if self.cfg.script_plans or self.cfg.manual_port:  # shadow swings, manual planner: no ball is played
            return
        new_shot = m.event == START or (m.ball is not None and m.shot_id != self._last_shot_id)  # (a lost START: start at the sample)
        if new_shot:
            self._last_shot_id = m.shot_id
            if self.pipe.active:  # a new ball before the last one's END arrived
                self._end_shot("superseded")
            if not self.waiting:  # the swing clock is still in a swing: this ball cannot be planned
                self.n_busy += 1
                self.shot_id = None
            else:
                rec = {"t_origin": m.t, "shot_id": m.shot_id}
                if self.face_fk is not None:
                    rec.update(ball=[], plans=[], steps=[], step_fields=list(STEP_FIELDS), joint_names=list(self.lib.joint_names), q=[],
                               q_target=[])
                self.pipe.start_shot(m.t, self.rng.uniform(0, 1, 4), record=rec)
                self.shot_t0, self.shot_id = m.t, m.shot_id
                self.shots.append(rec)
        if m.ball is not None and self.pipe.active and m.shot_id == self.shot_id:
            self.pipe.add_frame(m.t, np.asarray(m.ball, float), m.t_arrival or m.t)
            if "ball" in self.pipe.record:
                self.pipe.record["ball"].append([round(float(m.t - self.shot_t0), 5)] + [round(float(v), 5) for v in m.ball])
        if m.event == END and self.pipe.active and m.shot_id == self.shot_id:
            if m.end_reason == "turned":
                self.pipe.stop_jobs()
            self._end_shot(m.end_reason, m.t)

    def _end_shot(self, reason, t=None):
        self.pipe.finish()
        rec = self.pipe.record
        rec["end"] = reason
        if "steps" in rec and t is not None:
            rec["t_end"] = round(float(t - self.shot_t0), 4)
            self._tail = (rec, self.shot_t0, t + self.cfg.record_after)
        self.pipe.end_shot()
        self.shot_t0 = self.shot_id = None

    def _record_step(self, now, q, pos, R, gravity_b):
        """The shot recorder: one row of STEP_FIELDS into the shot being played (or the last one, up to record_after past its end).
        Never raises: the control loop must not stop for it (a failure turns the recorder off)."""
        if self.pipe.active and "steps" in self.pipe.record:
            rec, t0 = self.pipe.record, self.shot_t0
        elif self._tail is not None and now <= self._tail[2]:
            rec, t0 = self._tail[0], self._tail[1]
        else:
            self._tail = None
            return
        try:
            pf, Rf = self.face_fk.pose(FACE_BODY, dict(zip(self.lib.joint_names, np.asarray(q, float))))
            sw = self.swing
            face, n = pos + R @ pf, self.lib.sign[sw.clip] * (R @ Rf)[:, 1]
            g_p, g_i = R.T @ np.array([0.0, 0.0, -1.0]), np.asarray(gravity_b, float)
            grav_err = np.degrees(np.arccos(np.clip(g_p @ g_i / max(np.linalg.norm(g_i), 1e-9), -1.0, 1.0)))
            row = [now - t0, sw.mode, sw.hold, sw.t, sw.time_to_strike, *sw.tp, *face, *n, *pos, np.arctan2(R[1, 0], R[0, 0]),
                   np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))), grav_err, *(g_i / max(np.linalg.norm(g_i), 1e-9)), *g_p]
            rec["steps"].append([round(float(v), 5) for v in row])
            rec["q"].append([round(float(v), 4) for v in q])
            rec["q_target"].append(None)  # act() fills it in
            self._rec_now = rec
        except Exception as e:  # noqa: BLE001
            print(f"[runtime] shot recorder off: {e!r}", flush=True)
            self.face_fk = None
            self._tail = None

    def pelvis_age(self, now):
        return np.inf if self.pelvis is None else now - self.pelvis[2]

    def pelvis_now(self, now):
        """The pelvis pose at `now` (position, rotation) in the table frame: the latest sample carried forward from its capture time at
        the velocity (and yaw rate) fitted to the latest samples. The policy was trained on the pose NOW; a mocap pose is 10-30 ms
        old, which on a stepping robot is centimetres."""
        pos, R, t_p = self.pelvis
        h = self.pelvis_hist
        ahead = min(max(now - t_p, 0.0), self.cfg.pelvis_max_ahead)
        if not self.cfg.pelvis_extrapolate or len(h) < 3 or ahead <= 0.0:
            return pos, R
        ts = np.array([x[0] for x in h]) - h[-1][0]
        A = np.stack([np.ones_like(ts), ts], 1)
        coef = np.linalg.lstsq(A, np.array([np.append(x[1], x[2]) for x in h]), rcond=None)[0]  # rows: offset, rate (x, y, z, yaw)
        v, w = coef[1][:3], coef[1][3]
        c, s_ = np.cos(w * ahead), np.sin(w * ahead)
        Rz = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        return pos + v * ahead, Rz @ R

    # ---- one policy step --------------------------------------------------------------------------------------------------
    # step() = observe() + act() + advance(); RoboJuDo's pipeline calls them apart (it advances the clock only in its main loop,
    # not while it ramps the joints to the ready pose or blends the policy in).
    def observe(self, now, q, dq, ang_vel_b, gravity_b):
        """Apply the plans that are usable at `now`, then build the observation. q, dq: joint angles / speeds in the policy's joint
        order; ang_vel_b: the pelvis angular velocity and gravity_b: the gravity direction, both in the pelvis frame (the IMU).
        Returns (obs, info); obs is None while no pelvis pose has arrived."""
        events = []
        if self.cfg.script_plans:
            self._script_tick(now)
        elif self.cfg.manual_port:
            self._manual_tick(now)
        if self.pipe.active:
            events = self.pipe.step(now, int(round((now - self.shot_t0) / self.cfg.dt)))
        info = dict(events=events, pelvis_age=self.pelvis_age(now), ok=self.pelvis is not None)
        if self.pelvis is None:
            return None, info
        pos, R = self.pelvis_now(now)
        if self.face_fk is not None:
            self._record_step(now, q, pos, R, gravity_b)
        sw = self.swing
        if self.cfg.racket_z_offset:  # the observation sees the target higher: the sagging arm then ends at the true one
            sw = SimpleNamespace(station=sw.station, tp=sw.tp + np.array([0.0, 0.0, self.cfg.racket_z_offset]), tv=sw.tv, tn=sw.tn,
                                 time_to_strike=sw.time_to_strike)
        obs = build_obs(ang_vel_b, np.asarray(q) - self.jmap.default, dq, self.last_action, gravity_b, forward_xy(R), pos, sw,
                        with_normal=self.with_normal)
        info.update(mode=self.swing.mode, time_to_strike=self.swing.time_to_strike, pelvis=pos, pelvis_R=R)
        return obs, info

    def act(self, obs):
        """The actor's action and the joint targets (policy order) for an observation."""
        a = self.actor(obs)
        self.last_action = a
        q_t = self.jmap.target(a)
        rec, self._rec_now = self._rec_now, None
        if rec is not None and rec["q_target"]:
            rec["q_target"][-1] = [round(float(v), 4) for v in q_t]
        return a, q_t

    def advance(self):
        self.swing.advance()
        self.n_steps += 1

    # ---- shadow swings ----------------------------------------------------------------------------------------------------
    @property
    def script_done(self):
        """Shadow swings: every scripted shot played and its swing over."""
        return bool(self.cfg.script_plans) and self.pipe.finished and self.waiting

    def _script_tick(self, now):
        """Shadow swings: end the scripted shot when it is over; start the next once the policy has run script_start s, a pelvis pose
        has arrived and the swing clock has waited script_gap s."""
        p, c = self.pipe, self.cfg
        if p.active:
            if p.over(now - self.shot_t0):
                self._end_shot("scripted", now)
            return
        if p.finished or self.pelvis is None or self.n_steps * c.dt < c.script_start or not self.waiting:
            self._script_next = None
            return
        if self._script_next is None:
            self._script_next = now + c.script_gap
        if now < self._script_next:
            return
        self._script_next = None
        self._last_shot_id += 1
        rec = {"t_origin": now, "shot_id": self._last_shot_id}
        if self.face_fk is not None:
            rec.update(ball=[], plans=[], steps=[], step_fields=list(STEP_FIELDS), joint_names=list(self.lib.joint_names), q=[], q_target=[])
        p.start_shot(now, None, record=rec)
        self.shot_t0, self.shot_id = now, self._last_shot_id
        self.shots.append(rec)

    # ---- manual planner ---------------------------------------------------------------------------------------------------
    def _new_record(self, now):
        self._last_shot_id += 1
        rec = {"t_origin": now, "shot_id": self._last_shot_id}
        if self.face_fk is not None:
            rec.update(ball=[], plans=[], steps=[], step_fields=list(STEP_FIELDS), joint_names=list(self.lib.joint_names), q=[], q_target=[])
        return rec

    def _manual_tick(self, now):
        """Manual planner: end the swing that is over (its result to the console), then take the commands that arrived."""
        p = self.pipe
        if p.active and p.over():
            rec = p.record
            self._end_shot("manual", now)
            r = racket_report(rec)
            rec["result"] = None if r is None else {k: np.round(np.asarray(v, float), 2).tolist() for k, v in r.items()}  # (JSON)
            msg = (f"result #{rec['shot_id']} {rec.get('swing')}: " + ("no strike recorded" if r is None else
                   f"racket {np.linalg.norm(r['err_mm']):.0f} mm from target (x {r['err_mm'][0]:+.0f} y {r['err_mm'][1]:+.0f} "
                   f"z {r['err_mm'][2]:+.0f}) at {r['dt_ms']:+.0f} ms, face normal {r['normal_deg']:.1f} deg off; pelvis vs station "
                   f"({r['station_err_mm'][0]:+.0f}, {r['station_err_mm'][1]:+.0f}) mm"))
            print(f"[manual] {msg}", flush=True)
            p.send(p.client, msg)
        for text, addr in p.take():
            p.client = addr
            try:
                kind, val = p.parse(text)
            except ValueError as e:
                p.send(addr, f"REFUSED: {e}")
                continue
            if kind == "text":
                p.send(addr, val)
            elif kind == "status":
                sw = self.swing
                p.send(addr, ("waiting" if self.waiting else f"in a swing ({self.lib.names[sw.clip]}): strike in {sw.time_to_strike:.2f} s")
                       + f"; {len(self.shots)} swings so far; policy steps {self.n_steps}; pelvis "
                       + ("none yet" if self.pelvis is None else f"({self.pelvis[0][0]:+.3f}, {self.pelvis[0][1]:+.3f}) m"))
            elif kind == "swing":
                why = ("no pelvis pose yet" if self.pelvis is None else "the policy is not running yet" if self.n_steps == 0
                       else f"busy: {self.lib.names[self.swing.clip]} in progress (strike in {self.swing.time_to_strike:.2f} s)"
                       if p.active or not self.waiting else None)
                if why:
                    p.send(addr, f"REFUSED: {why}")
                    continue
                rec = self._new_record(now)
                p.start_shot(now, record=rec, plan=val)
                self.shot_t0, self.shot_id = now, rec["shot_id"]
                self.shots.append(rec)
                msg = f"OK #{rec['shot_id']} " + p.describe(val, self.lib.names)
                print(f"[manual] {msg}", flush=True)
                p.send(addr, msg)
            elif kind == "replan":
                if not p.active or self.swing.mode != 1:
                    p.send(addr, "REFUSED: no swing in progress")
                    continue
                try:
                    pl = p.replanned(val)
                except ValueError as e:
                    p.send(addr, f"REFUSED: {e}")
                    continue
                pl["text"] = text
                ok = p.replan(pl, now, int(round((now - self.shot_t0) / self.cfg.dt)))
                p.send(addr, (f"OK re-plan: target ({pl['p_face'][0]:+.3f}, {pl['p_face'][1]:+.3f}, {pl['p_face'][2]:+.3f}) m"
                              + "".join(f"\n  WARNING (outside training): {w}" for w in pl["warn"])) if ok
                       else "REFUSED: too close to the strike (the last steps are frozen)")

    def step(self, now, q, dq, ang_vel_b, gravity_b):
        """observe + act + advance. Returns a dict: q_target (policy order), action, obs, events, pelvis_age, ok."""
        obs, info = self.observe(now, q, dq, ang_vel_b, gravity_b)
        if obs is None:
            return dict(q_target=self.jmap.default.copy(), action=np.zeros_like(self.last_action), obs=None, **info)
        a, q_t = self.act(obs)
        self.advance()
        return dict(q_target=q_t, action=a, obs=obs, **info)
