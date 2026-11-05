"""One incoming ball at a time: the online estimator + the one-ball planner, scheduled on a clock, and their results applied to
the swing clock (scripts/main/live_mujoco.py's rules, moved here unchanged).

Per policy step, call `step(t, k_now)` after adding the samples that have arrived (`add_frame`):
  * a job runs when its time has come (the first `fit_window` + `latency` s after the shot's origin, then every `replan_dt`),
    one at a time: it feeds the estimator the samples that had arrived by its start, estimates, and plans. Its result is usable
    only once its computation time (x compute_scale) has passed, so a slow plan is a late swing.
  * the first job is a full plan (footwork search). With late commitment, every `commit_every`-th re-plan up to `commit_until`
    s is a full plan too while the swing still waits in its ready hold (it replaces the swing if in reach and on time); the
    others re-plan the chosen swing, plane and aim (plan_fixed), which moves the target.
Times are in seconds on one clock (the simulator's, or the control computer's); k_now = round((t - origin) / dt).

Two ways to run a job (`threaded`): in the caller's thread, its computation time (x compute_scale) only delaying when its result is
usable (the simulators: the control loop stays on schedule, as it does on a robot whose planner has a core of its own); or on a worker
thread, whose result is usable from the moment it finishes (the robot: a 20 ms job must not hold up the 50 Hz loop).
"""

from __future__ import annotations

import json
import math
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import yaml

from pingpong import paths
from pingpong.planner.fast_estimator import OnlineEstimator
from pingpong.planner.fast_planner import FastPlanner
from pingpong.ball.ball_physics import PaddleParams
from pingpong.planner.hitter_planner import PlannerCfg


def run_settings(checkpoint):
    """A run's command settings (params/training.yaml) and its training table's planner options."""
    ck = Path(checkpoint)
    tr = yaml.safe_load(open(ck.parent / "params" / "training.yaml"))
    cmd = (tr.get("tree") or tr)["command"]
    tbl = np.load(paths.resolve(cmd["planner_targets"]))
    opts = json.loads(str(tbl["planner_options"])) if "planner_options" in tbl.files else {}
    return cmd, opts


def make_planner(cmd, opts, net_margin=0.06, lat_comfort=0.15, last_types=None, avoid_late=False, late_types=(), paddle_e=None):
    """The evaluation's planner for a run (live_mujoco.make_planner). avoid_late: a footwork step or another stroke type that starts on
    time before a late swing (eval_closed_loop.py --avoid_late); late_types: for the balls that are late anyway, these stroke types
    first (--late_types). paddle_e: the paddle's restitution the planner assumes (None: ball.yaml's)."""
    if late_types and not avoid_late:
        raise ValueError("late_types needs avoid_late")
    last = list(last_types) if last_types is not None else list(opts.get("fallback_types", []))
    cfg = PlannerCfg(velocity_mode="match_tangential", contact_offset=True, swings_npz=str(paths.resolve(cmd["motion_file"])),
                     net_margin=net_margin, random_aim=True, speed_cap=opts.get("speed_cap", 0.0),
                     push_speed_ratio=opts.get("push_speed_ratio", 0.0), exclude_types=tuple(opts.get("exclude_types", [])),
                     push_aim_types=tuple(opts.get("push_aim_types", [])), fallback_types=tuple(opts.get("fallback_types", [])),
                     **({} if paddle_e is None else {"paddle": PaddleParams(restitution=float(paddle_e))}))
    fw = tuple(cmd["footwork_range"]) if any(cmd["footwork_range"]) else (0.3, 0.4)
    fwf = tuple(cmd.get("footwork_range_fast") or ()) or None  # a smaller step for the fast tempos (as the evaluation)
    return FastPlanner(cfg, reach=tuple(cmd["planner_reach"]), fw=fw, lat_comfort=lat_comfort, last_types=tuple(last),
                       fw_fast=fwf, fast_tempo=float(cmd.get("footwork_fast_tempo", 1.0)), avoid_late=bool(avoid_late),
                       late_types=tuple(late_types))


def restep_steps(cmd, override=None):
    """Steps before the strike down to which a re-plan may move the station sideways (0 = never; a run trained with re-steps)."""
    if override is not None:
        return int(override)
    return int(cmd["restep_min_steps"]) if float(cmd.get("restep_prob", 0.0)) > 0 else 0


def warm_up(planner):
    """Compile the planner and the estimator once (numba caches on disk), so no ball pays for it."""
    z = np.zeros(3)
    planner.plan_at(np.array([3.5, 0.0, 1.0]), np.array([-6.0, 0.0, 1.5]), z, None, 0, 0.02, np.full(4, 0.5))
    e = OnlineEstimator(planner.C, 100.0, 0.005)
    for k in range(12):
        e.add(k * 0.01, np.array([3.5 - 0.06 * k, 0.0, 1.0 + 0.015 * k]))
    e.estimate(0.11)


class BallPipeline:
    def __init__(self, planner, clock, dt=0.02, cam_hz=240.0, noise=0.001, gate_sigma=8.0, fit_window=0.10, latency=0.0,
                 replan_dt=0.04, late_commit=True, commit_every=2, commit_until=0.6, compute_scale=1.0, oracle=False,
                 timer=time.perf_counter, threaded=False, time_fn=time.perf_counter, switch_interval=0.0002):
        """oracle: the exact launch state is planned once at the launch (the batch evaluation's oracle test; simulation only)."""
        self.fp, self.clock, self.dt = planner, clock, dt
        self.cam_hz, self.noise, self.gate_sigma = cam_hz, noise, gate_sigma
        self.fit_window, self.latency, self.replan_dt = fit_window, latency, replan_dt
        self.late_commit, self.commit_every, self.commit_until = late_commit, commit_every, commit_until
        self.compute_scale, self.oracle, self.timer = compute_scale, oracle, timer
        self.shot = None
        self.record = None
        self.threaded, self.time_fn = threaded, time_fn  # time_fn: when a worker's job finished (the clock `t` of step() is on)
        self._done = deque()
        self._worker = None
        if threaded:
            assert not oracle, "the oracle test is a simulation device: no worker thread"
            self._cv = threading.Condition()
            self._work = None
            self._stop = False
            # the worker's Python code and the control thread share one interpreter lock, handed over every 5 ms by default: the control
            # thread, back from its sleep, would wait up to that long for it
            sys.setswitchinterval(switch_interval)
            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()

    # ---- a shot's life ------------------------------------------------------------------------------------------------------
    def start_shot(self, t_origin, aim_u, record=None, oracle_state=None):
        """A new incoming ball. t_origin: its time origin (the opponent's hit in simulation; any instant works as long as the
        swing clock counts steps from it). aim_u: 4 numbers in [0, 1) choosing the return's aim. record: a dict that receives
        the shot's outcome fields (played, late, swing, step, switches, replans, ...)."""
        p0, v0, w0 = oracle_state if oracle_state is not None else (None, None, None)
        self.shot = dict(t_launch=t_origin, p0=p0, v0=v0, w0=w0, aim_u=aim_u, frames=[], fed=0,
                         est=None if self.oracle else OnlineEstimator(self.fp.C, self.cam_hz, self.noise, gate_sigma=self.gate_sigma),
                         next_T=t_origin + (0.0 if self.oracle else self.fit_window + self.latency), busy=-np.inf, results=[],
                         committed=None, n_jobs=0, computes=[], first_usable=None, jobs_on=True, running=False, job_T=t_origin)
        self.record = record if record is not None else {}
        self.record.update(played=False, late=False, switches=0, replans=0)
        return self.shot

    def add_frame(self, t_capture, pos, t_arrival):
        """A sample of the incoming ball: taken at t_capture, available from t_arrival (both on this pipeline's clock)."""
        if self.shot is not None:
            self.shot["frames"].append((t_capture, pos, t_arrival))

    def stop_jobs(self):
        """Our paddle has hit the ball: no more estimates or plans for it (results already computed still apply)."""
        if self.shot is not None:
            self.shot["jobs_on"] = False

    def finish(self):
        """The shot is over: its timing fields go into the record. Returns the record."""
        sh, r = self.shot, self.record
        if sh is None:
            return r
        r.update(first_plan_s=sh["first_usable"], compute_ms=[c * 1000 for c in sh["computes"]])
        if sh["est"] is not None:
            r.update(frames=len(sh["frames"]), gated=sh["est"].n_gated)
        return r

    def end_shot(self):
        self.shot, self.record = None, None

    @property
    def active(self):
        return self.shot is not None

    # ---- per policy step ---------------------------------------------------------------------------------------------------
    def step(self, t, k_now):
        """Run a job if one is due, then apply every result usable at t. Returns events in order: ("plan", seconds after the
        origin, switched) for a first or changed plan, and ("result",) after each result taken (applied or not)."""
        sh = self.shot
        if sh is None:
            return []
        if self.threaded:
            while self._done:  # jobs the worker finished: usable from this step on (stamped with this step's t, so any clock works:
                s_, _, r_ = self._done.popleft()  # the robot's wall clock, a simulation's own)
                if s_ is sh:
                    sh["running"] = False
                    sh["next_T"] = max(s_["job_T"] + self.replan_dt, t)
                    if r_ is not None:
                        sh["computes"].append(r_["compute"])
                        sh["results"].append((t, r_))
            if sh["jobs_on"] and not sh["running"] and sh["next_T"] <= t + 1e-9:
                sh["running"], sh["job_T"] = True, t
                with self._cv:
                    self._work = (sh, t)
                    self._cv.notify()
        elif sh["jobs_on"] and sh["next_T"] <= t + 1e-9:
            T = max(sh["next_T"], sh["busy"])
            r_ = self._job(sh, T)
            if r_ is not None:
                sh["busy"] = T + r_["compute"]
                sh["computes"].append(r_["compute"])
                sh["results"].append((T + r_["compute"], r_))
            sh["next_T"] = np.inf if self.oracle else max(T + self.replan_dt, sh["busy"])
        return self._apply(sh, t, k_now)

    def _worker_loop(self):
        while True:
            with self._cv:
                while self._work is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                sh, T = self._work
                self._work = None
            try:
                r_ = self._job(sh, T)
            except Exception as e:  # a failed job must not kill the worker: the shot just gets no re-plan from it
                r_ = None
                print(f"[BallPipeline] job failed: {e!r}", flush=True)
            self._done.append((sh, self.time_fn(), r_))

    def close(self):
        if self._worker is not None:
            with self._cv:
                self._stop = True
                self._cv.notify()

    def _note_plan(self, sh, t_use, kind, pl, r_, step=None):
        """The shot recorder (a record with a "plans" list, runtime.RuntimeConfig.record_shots): one applied plan, times after the origin."""
        L = lambda x: [round(float(v), 5) for v in np.ravel(x)]  # noqa: E731
        self.record["plans"].append(dict(t_use=round(t_use - sh["t_launch"], 4), kind=kind, t_av=round(float(r_["t_av"]), 4),
                                         swing=self.fp.names[int(pl["swing"])], t_strike=round(float(pl["t_strike"]), 4),
                                         p_ball=L(pl["p_ball"]), v_ball=L(pl["v_ball"]), p_face=L(pl["p_face"]),
                                         v_racket=L(pl["v_racket"]), normal=L(pl["normal"]), step=None if step is None else L(step),
                                         hold=int(self.clock.hold), clip_t=int(self.clock.t), tp=L(self.clock.tp)))

    def _apply(self, sh, t, k_now):
        events = []
        clock, fp, rec = self.clock, self.fp, self.record
        while sh["results"] and sh["results"][0][0] <= t + 1e-9:
            t_use, r_ = sh["results"].pop(0)
            com = sh["committed"]
            switched = False
            if r_["kind"] == "full" and (com is None or clock.holding):
                reach, K, hold = fp.derive(r_["plan"], r_["step"], k_now, self.dt)
                if reach and (com is None or hold >= 0):
                    late = clock.apply_plan(r_["plan"], r_["step"], k_now) < 0
                    pl = r_["plan"]
                    changed = com is None or int(pl["swing"]) != com["swing"] or not np.allclose(r_["step"], com["step"], atol=0.005)
                    sh["committed"] = dict(swing=int(pl["swing"]), plane_x=fp.pos[int(pl["swing"]), 0] + r_["step"][0], land=pl["land"],
                                           flight_time=pl["flight_time"], step=r_["step"])
                    rec.update(played=True, late=late if com is None else rec["late"], swing=fp.names[int(pl["swing"])],
                               step=[float(x) for x in r_["step"]])
                    rec["switches"] += 0 if com is None or not changed else 1
                    if sh["first_usable"] is None:
                        sh["first_usable"] = t_use - sh["t_launch"]
                    switched = True
                    if changed:
                        events.append(("plan", t_use - sh["t_launch"], com is not None))
                    if "plans" in rec:
                        self._note_plan(sh, t_use, "full", pl, r_, r_["step"])
            if not switched and "fixed" in r_ and clock.mode == 1:  # SWING
                if clock.apply_replan(r_["fixed"], k_now):
                    rec["replans"] += 1
                    if "plans" in rec:
                        self._note_plan(sh, t_use, "replan", r_["fixed"], r_)
            events.append(("result",))
        return events

    def _job(self, S_, T):
        """One estimator + planner job at time T for shot S_: the plan / re-plan from the samples that had arrived by then."""
        while S_["fed"] < len(S_["frames"]) and S_["frames"][S_["fed"]][2] <= T + 1e-9:
            tm, pm, _ = S_["frames"][S_["fed"]]
            S_["est"].add(tm - S_["t_launch"], pm)
            S_["fed"] += 1
        if S_["fed"] == 0 and not self.oracle:
            return None
        w0 = self.timer()
        t_av = S_["frames"][S_["fed"] - 1][0] - S_["t_launch"] if S_["fed"] else 0.0
        if self.oracle:
            p, v, w, t_ref, pb = S_["p0"], S_["v0"], S_["w0"], None, 0
        else:
            p, v, w, t_ref, pb = S_["est"].estimate(t_av)
        # the step after the origin at which this job's plan should be usable (only the avoid-late option uses it)
        k_av = 0 if self.oracle else int(math.ceil((T - S_["t_launch"]) / self.dt - 1e-9)) + 1
        out = dict(kind=None, t_av=t_av)
        com = S_["committed"]
        rj = S_["n_jobs"] - 1  # the re-plan index (the first plan is job 0), as the evaluation counts them
        S_["n_jobs"] += 1
        full = rj < 0 or (self.late_commit and rj % self.commit_every == 0 and t_av <= self.commit_until + 1e-9
                          and (com is None or self.clock.holding))
        if full:
            plan, step = self.fp.plan_at(p, v, w, t_ref, k_av, self.dt, S_["aim_u"], prior_bounces=pb)
            out.update(kind="full", plan=plan, step=step)
        if com is not None:
            out["fixed"] = self.fp.plan_fixed(p, v, w, t_ref, com["plane_x"], com["swing"], com["land"], com["flight_time"],
                                              prior_bounces=pb)
            out["kind"] = out["kind"] or "fixed"
        if out["kind"] is None:
            return None
        out["compute"] = (self.timer() - w0) * self.compute_scale
        return out
