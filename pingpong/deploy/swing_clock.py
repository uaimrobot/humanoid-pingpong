"""The strike clock: what the policy is told about timing and targets, from the plans (scripts/main/live_mujoco.py's rules,
moved here unchanged so the simulator and the robot share one implementation).

State: mode (WAIT / SWING), the swing (clip), its reference frame t, the ready hold left, the station (forward, left from
home, table frame) and the racket target (position, velocity, face normal, table frame).
  WAIT   the hold is pinned at `wait_hold` steps and the frame at the swing's first: time to strike = (strike frame + wait_hold)
         x dt, constant; the target is the CURRENT swing's reference strike (the first swing's before any ball), station home.
  plan   apply_plan: K = round(t_strike / dt) steps after the shot's origin; hold = K - now - 1 - strike frame; a negative hold
         (a late plan) starts the clip part-way so that its strike frame still falls on step K. The target is moved to the
         step grid along the racket velocity.
  step   advance: the hold counts down, then the clip advances one frame; at its end, back to WAIT.
  replan apply_replan (same swing and aim): moves the target, the strike time while still in the hold, and (runs trained with
         re-steps) the station sideways while >= restep_min steps remain; ignored in the last freeze_steps steps. A re-plan at a
         moved plane (station_dx, BallPipeline replane_max) also moves the station forward / back, only while >= restep_min
         steps remain (else it is refused).
"""

from __future__ import annotations

import numpy as np

WAIT, SWING = 0, 1


class SwingClock:
    def __init__(self, lib, dt=0.02, wait_hold=75, freeze_steps=3, restep_min=0, lat_comfort=0.15, lateral_limits=None):
        """lib: SwingLibrary. lateral_limits: per swing, the largest sideways station step (FastPlanner.fwy); needed only with
        restep_min > 0."""
        self.lib, self.dt = lib, dt
        self.wait_hold, self.freeze_steps = int(wait_hold), int(freeze_steps)
        self.restep_min, self.lat_comfort = int(restep_min), float(lat_comfort)
        self.fwy = lateral_limits
        self.clip = 0
        self.mode, self.t, self.hold = WAIT, int(lib.seg_start[0]), self.wait_hold
        self.station, self.tp, self.tv, self.tn = np.zeros(2), np.zeros(3), np.zeros(3), np.zeros(3)
        self.set_wait()

    # ---- state ------------------------------------------------------------------------------------------------------------
    def strike_step(self):
        return self.lib.seg_start[self.clip] + self.lib.strike_idx[self.clip]

    @property
    def time_to_strike(self):
        return (self.strike_step() - self.t + self.hold) * self.dt

    @property
    def holding(self):
        """In a swing and still in its ready hold (a full re-plan may still replace the swing)."""
        return self.mode == SWING and self.hold > 0

    def set_wait(self):
        c = self.clip
        self.mode, self.t, self.hold = WAIT, self.lib.seg_start[c], self.wait_hold
        self.station = np.zeros(2)
        self.tp, self.tv, self.tn = self.lib.strike_pos[c].copy(), self.lib.strike_vel[c].copy(), self.lib.strike_normal[c].copy()

    def reset(self, clip=0):
        self.clip = clip
        self.set_wait()

    def advance(self):
        """One policy step."""
        if self.mode == SWING:
            if self.hold > 0:
                self.hold -= 1
            else:
                self.t += 1
            if self.t >= self.lib.seg_end[self.clip]:
                self.set_wait()
        if self.mode == WAIT:
            self.hold, self.t = self.wait_hold, self.lib.seg_start[self.clip]

    # ---- plans ------------------------------------------------------------------------------------------------------------
    def apply_plan(self, plan, step, k_now):
        """The swing command for a first (or switched-to) plan, usable at step k_now after the shot's origin. Returns the hold
        (negative: late)."""
        lib, dt = self.lib, self.dt
        c = int(plan["swing"])
        K = int(np.round(plan["t_strike"] / dt))
        h, Krem = K - k_now - 1 - int(lib.strike_idx[c]), K - k_now
        strike = lib.seg_start[c] + lib.strike_idx[c]
        self.mode, self.clip, self.hold = SWING, c, max(h, 0)
        self.station = np.asarray(step, float).copy()
        self.t = lib.seg_start[c] if h >= 0 else max(strike - (Krem - 1), lib.seg_start[c])
        self.tp = plan["p_face"] + plan["v_racket"] * (K * dt - plan["t_strike"])
        self.tv = np.asarray(plan["v_racket"], float)
        self.tn = np.asarray(plan["normal"], float)
        return h

    def apply_replan(self, rp, k_now, station_dx=0.0):
        """A re-plan for the swing in progress (station_dx: its plane, and so the station, moved forward by this much). Returns
        whether it was applied."""
        frames = self.strike_step() - self.t
        if not rp["valid"] or self.hold + frames < self.freeze_steps:
            return False
        if station_dx:
            if not (self.restep_min > 0 and self.hold + frames >= self.restep_min):
                return False
            self.station = np.array([self.station[0] + float(station_dx), self.station[1]])
        tj = float(rp["t_strike"])
        Kj = int(np.round(tj / self.dt))
        if self.hold > 0:
            self.hold = max(Kj - k_now - 1 - frames, 0)
        if self.restep_min > 0 and self.hold + frames >= self.restep_min:
            off = rp["p_face"][1] - self.lib.strike_pos[self.clip][1]
            lim = self.fwy[self.clip]
            self.station = np.array([self.station[0], float(np.clip(np.sign(off) * max(abs(off) - self.lat_comfort, 0.0), -lim, lim))])
        K_act = k_now + 1 + self.hold + frames
        vr = np.asarray(rp["v_racket"], float)
        self.tp = rp["p_face"] + vr * (K_act * self.dt - tj)
        self.tv = vr
        self.tn = np.asarray(rp["normal"], float)
        return True
