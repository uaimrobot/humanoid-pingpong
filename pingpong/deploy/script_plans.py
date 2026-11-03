"""Shadow swings: the policy alone, without a ball. The plans a shot log recorded (runtime.RuntimeConfig.record_shots: every plan
applied, with the time after the shot's origin it was applied) are applied to the swing clock again on a timer, as the live
pipeline applied them - the first plan at its time, the swing switches and re-plans at theirs - so the policy sees the same 12
command numbers it saw live, with no perception, estimator or planner involved. The shot recorder then gives the paddle face
against those targets (scripts/deploy/analyze_shots.py: its racket rows); the same script in simulation gives the reference.

ScriptPipeline has BallPipeline's interface (the runtime swaps it in: RuntimeConfig.script_plans) and plays the log's shots that
have plans, in order, `repeat` times.
"""

from __future__ import annotations

import json

import numpy as np

from pingpong.deploy.swing_clock import SWING, WAIT


class ScriptPipeline:
    def __init__(self, path, clock, swing_names, after=0.3, repeat=1):
        """path: a shot log (.json); clock: the SwingClock; swing_names: the swing library's names (the log's plans name their swing);
        after: s past the last strike a scripted shot lasts."""
        log = json.load(open(path))
        self.source = [(i, s["plans"]) for i, s in enumerate(log["shots"]) if s.get("plans")] * int(repeat)
        if not self.source:
            raise ValueError(f"{path}: no shot with plans (recorded with --log x.json?)")
        self.index = {n: k for k, n in enumerate(swing_names)}
        missing = sorted({p["swing"] for _, pl in self.source for p in pl} - set(self.index))
        if missing:
            raise ValueError(f"{path}: swings {missing} are not in this checkpoint's swing library (recorded with another run?)")
        self.clock, self.after = clock, float(after)
        self.next, self.shot, self.record = 0, None, None
        self.n_skipped = 0  # plans the swing clock could not take (a replan outside a swing, a switch after the hold)

    @property
    def active(self):
        return self.shot is not None

    @property
    def finished(self):
        """Every scripted shot played."""
        return self.next >= len(self.source) and self.shot is None

    def start_shot(self, t_origin, aim_u=None, record=None, oracle_state=None):
        src, plans = self.source[self.next]
        self.next += 1
        self.shot = dict(t0=t_origin, plans=plans, k=0, src=src, t_end=max(float(p["t_strike"]) for p in plans) + self.after,
                         first=None)
        self.record = record if record is not None else {}
        self.record.update(played=False, late=False, switches=0, replans=0, script_shot=src + 1)
        return self.shot

    def over(self, t):
        """The scripted shot is over at t (s after its origin): every plan applied and its last strike `after` s past."""
        return self.shot is not None and self.shot["k"] >= len(self.shot["plans"]) and t >= self.shot["t_end"]

    def step(self, t, k_now):
        """Apply the plans due at t (the robot's clock). Returns no events (BallPipeline's interface)."""
        sh, clock, rec = self.shot, self.clock, self.record
        if sh is None:
            return []
        while sh["k"] < len(sh["plans"]) and float(sh["plans"][sh["k"]]["t_use"]) <= t - sh["t0"] + 1e-9:
            pl = sh["plans"][sh["k"]]
            sh["k"] += 1
            P = dict(swing=self.index[pl["swing"]], t_strike=float(pl["t_strike"]), p_face=np.asarray(pl["p_face"], float),
                     v_racket=np.asarray(pl["v_racket"], float), normal=np.asarray(pl["normal"], float), valid=True)
            if pl["kind"] == "full":
                if clock.mode != WAIT and not clock.holding:
                    self.n_skipped += 1
                    continue
                late = clock.apply_plan(P, np.asarray(pl["step"], float), k_now) < 0
                if sh["first"] is None:
                    sh["first"] = t - sh["t0"]
                    rec.update(played=True, late=late, swing=pl["swing"], step=[float(x) for x in pl["step"]])
                else:
                    rec["switches"] += 1
                    rec.update(swing=pl["swing"], step=[float(x) for x in pl["step"]])
            elif clock.mode == SWING and clock.apply_replan(P, k_now):
                rec["replans"] += 1
            else:
                self.n_skipped += 1
                continue
            if "plans" in rec:
                L = lambda x: [round(float(v), 5) for v in np.ravel(x)]  # noqa: E731
                rec["plans"].append(dict(pl, t_use=round(t - sh["t0"], 4), t_use_live=pl["t_use"], hold=int(clock.hold), clip_t=int(clock.t),
                                         tp=L(clock.tp)))
        return []

    # ---- BallPipeline's interface ---------------------------------------------------------------------------------------------
    def add_frame(self, t_capture, pos, t_arrival):
        pass

    def stop_jobs(self):
        pass

    def finish(self):
        if self.shot is not None:
            self.record.update(first_plan_s=self.shot["first"], compute_ms=[])
        return self.record

    def end_shot(self):
        self.shot, self.record = None, None

    def close(self):
        pass
