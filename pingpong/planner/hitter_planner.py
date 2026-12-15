"""HITTER-style racket target planner (stages 1-3 of arXiv:2508.21043, via HOPE's clean-room re-derivation), batched.

Given a ball state, it predicts where the ball crosses a fixed virtual hitting plane after one bounce on our half,
and returns the racket state that sends it back to the centre of the opponent's half:

    time of strike t*, racket face position p*, racket velocity v_r, hitting-face normal n, swing type

Frame: the STATION frame of the HITTER controller (origin = the robot's station on the floor, x forward toward the
opponent, y left, z up); the table's near edge is `table_near_x` in front of the station.

HITTER's method, and where this differs (each switchable, so the difference can be measured):
* prediction: HITTER integrates drag + gravity with a fitted bounce matrix diag(C_h, C_h, -C_v). Here the predictor is
  BallSim itself (drag, Magnus, Nakashima table contact): exact in simulation; a real robot needs a fitted model.
* hitting plane: HITTER uses one plane at the table end. Here each swing type has its own plane at the x of its
  reference strike (the controller's swings strike at different depths), and the swing whose nominal strike point is
  closest to the ball's crossing is chosen (HITTER: the sign of y).
* outgoing velocity: HITTER v_o = (p_land - p)/dt - g dt / 2 (no drag; HOPE's write-up has the gravity sign flipped).
  Here it is solved by shooting with drag + Magnus, for the first return flight time that clears the net.
* normal n = (v_o - v_i)/|v_o - v_i| and the racket's normal speed (v_o.n + e v_i.n)/(1 + e): HITTER's, unchanged.
* racket tangential velocity: HITTER 0 (frictionless contact). BallSim has paddle friction (mu 0.6), so a paddle that
  does not move with the ball along the face makes it slide, spin and leave in another direction.
  `velocity_mode="match_tangential"` moves the face with the contact point along the face so no friction acts.
* racket position: HITTER = the ball centre at the plane. `contact_offset=True` puts the FACE centre where the ball
  touches it: ball centre - (r + blade half thickness) n (2.35 cm).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from pingpong import config, paths
from pingpong.ball.ball_physics import BallParams, BallSim, PaddleParams, TableParams, table_in_front

G = config.ball()["gravity"]


@dataclass
class PlannerCfg:
    table_near_x: float = config.table()["table"]["near_edge_x"]  # m, near table edge in front of the station
    table_center_y: float = config.table()["table"]["center_y"]
    land_frac: float = 0.75  # landing target: this fraction along the table (0.75 = centre of the opponent's half)
    land_y: float = 0.0
    flight_times: tuple = (0.5, 0.45, 0.55, 0.4, 0.6, 0.35, 0.7, 0.3, 0.8)  # preference order (HOPE: 0.5 then fallbacks)
    # aim variety (off by default = HITTER: always the centre of the opponent's half, 0.5 s preferred):
    # per ball, a random landing point and a random preferred flight time (fallbacks = that +- the offsets below)
    random_aim: bool = False
    land_frac_range: tuple = (0.6, 0.9)  # fraction along the table
    land_y_range: tuple = (-0.45, 0.45)  # m
    flight_time_range: tuple = (0.4, 0.7)  # s, preferred
    flight_time_offsets: tuple = (0.0, -0.05, 0.05, -0.1, 0.1, -0.15, 0.15, 0.2, 0.3)
    # fallback swings (role 1, the short push): a short, slow return. The landing point is nearer the net and, of the
    # flight times below that clear the net, the one whose racket velocity is closest to the clip's strike velocity is
    # taken (not the first): a push recorded at ~1 m/s cannot be asked for a drive's 2.7 m/s
    push_land_frac: float = 0.62  # without random_aim
    push_land_frac_range: tuple = (0.55, 0.70)  # with random_aim
    push_flight_times: tuple = (0.6, 0.7, 0.8, 0.9, 1.0)
    # push_speed_ratio > 0: the push takes the flight time whose racket SPEED is nearest this x the clip's strike speed (the
    # training rows of the mixed library's push have a median of 0.63; on balls asked for more it returns less, 2026-10-21)
    push_speed_ratio: float = 0.0
    # speed_cap > 0: a regular swing takes the first flight time (in preference order) that clears the net with a racket speed
    # <= speed_cap x its clip's strike speed; if none does, the slowest that clears the net (the wide forehand was asked for
    # 1.43x its clip and put 9 % into the net, 2026-10-21)
    speed_cap: float = 0.0
    exclude_types: tuple = ()  # stroke type names the planner never chooses
    exclude_swings: tuple = ()  # single swings (names, e.g. one tempo of a type) the planner never chooses
    push_aim_types: tuple = ()  # stroke type names of regular swings that get the push's aim (in the mixed library the push is regular)
    # stroke type names planned like fallback swings (role 1): only for the balls no other type can plan, with their own regular
    # aim. The mixed library's push as nearest type took fast normal balls; in the rally it is best kept for the balls nothing
    # else can play (2026-10-21: +4.9 points on short balls), so its training targets should be those balls too
    fallback_types: tuple = ()
    # stroke-type choice. "nearest": the type whose strike point is nearest the ball, whatever the time (HITTER, every run up to fix8).
    # "on_time" (version-1, 2026-11-30): the nearest type that has a swing ON TIME, if its strike point is at most on_time_slack m
    # farther than the nearest type's; else the nearest (late). With "nearest", a far-reaching push (lead 0.54 s) took 2,015 ordinary
    # backhand balls, 22 % of them late, while the backhand blocks and t150 got no balls at all.
    # "least_turn" (stroke library v2, 2026-12-14; docs/stroke_library_retrain_design.md 3.1): of the types "on_time" accepts (a swing
    # on time, strike point within on_time_slack of the nearest type's), the one whose own racket velocity at the strike (its slowest
    # on-time swing's) points nearest the racket velocity "on_time"'s plan asks for; a type whose speed cap (speed_cap x its clip
    # speed) is below that racket's speed comes after every other. Its plan is then made for that swing (same aim); if it is not
    # valid, "on_time"'s plan stays. The policy bends a clip less, the less its racket is turned (logs/c3_precision/strokes/).
    # A type other than "on_time"'s own pick must also meet the ball inside least_turn_reach (lateral half width, height range of the
    # crossing relative to its swing's reference strike: training's command.planner_reach, whose filter drops the rows outside it;
    # without it 62 % of a v2 table's rows fell outside, vs 43 % with "on_time", 2026-12-14).
    type_choice: str = "nearest"
    on_time_slack: float = 0.2  # m
    least_turn_reach: tuple = (0.25, -0.30, 0.10)  # m
    net_margin: float = 0.03  # m above the net top for the ball centre
    velocity_mode: str = "match_tangential"  # or "hitter"
    contact_offset: bool = True
    dt: float = 0.002  # prediction step
    horizon: float = 2.5  # s
    shoot_iters: int = 6
    swings_npz: str = str(paths.MOTIONS / "swings_tempo.npz")
    policy_dt: float = 0.02  # the controller's step: a swing fits if its lead time + one step <= the time to the strike
    # physical constants (BallSim defaults; the real values are still estimates)
    ball: BallParams = field(default_factory=BallParams)
    paddle: PaddleParams = field(default_factory=PaddleParams)

    def table(self) -> TableParams:
        return table_in_front(self.table_near_x, self.table_center_y)


def _mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def mat_to_quat(R: torch.Tensor) -> torch.Tensor:
    """(N,3,3) rotation matrices -> (N,4) wxyz (Shepperd)."""
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    q = torch.empty(R.shape[0], 4, dtype=R.dtype, device=R.device)
    c0 = tr > 0
    c1 = ~c0 & (R[:, 0, 0] >= R[:, 1, 1]) & (R[:, 0, 0] >= R[:, 2, 2])
    c2 = ~c0 & ~c1 & (R[:, 1, 1] >= R[:, 2, 2])
    c3 = ~c0 & ~c1 & ~c2
    s = torch.sqrt(torch.clamp(tr + 1, min=1e-12)) * 2
    q[c0] = torch.stack([0.25 * s, (R[:, 2, 1] - R[:, 1, 2]) / s, (R[:, 0, 2] - R[:, 2, 0]) / s, (R[:, 1, 0] - R[:, 0, 1]) / s], -1)[c0]
    s = torch.sqrt(torch.clamp(1 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2], min=1e-12)) * 2
    q[c1] = torch.stack([(R[:, 2, 1] - R[:, 1, 2]) / s, 0.25 * s, (R[:, 0, 1] + R[:, 1, 0]) / s, (R[:, 0, 2] + R[:, 2, 0]) / s], -1)[c1]
    s = torch.sqrt(torch.clamp(1 + R[:, 1, 1] - R[:, 0, 0] - R[:, 2, 2], min=1e-12)) * 2
    q[c2] = torch.stack([(R[:, 0, 2] - R[:, 2, 0]) / s, (R[:, 0, 1] + R[:, 1, 0]) / s, 0.25 * s, (R[:, 1, 2] + R[:, 2, 1]) / s], -1)[c2]
    s = torch.sqrt(torch.clamp(1 + R[:, 2, 2] - R[:, 0, 0] - R[:, 1, 1], min=1e-12)) * 2
    q[c3] = torch.stack([(R[:, 1, 0] - R[:, 0, 1]) / s, (R[:, 0, 2] + R[:, 2, 0]) / s, (R[:, 1, 2] + R[:, 2, 1]) / s, 0.25 * s], -1)[c3]
    return q / q.norm(dim=-1, keepdim=True)


class SwingLibrary:
    """Reference strike states of the controller's swings, in the station frame (from motions/npz/swings.npz)."""

    def __init__(self, path: str, device):
        d = np.load(path)
        names = list(d["body_names"])
        fi, pi = names.index("right_paddle_face"), names.index("pelvis")
        self.names = [str(s) for s in d["seg_names"]]
        rows = []
        for c in range(len(self.names)):
            s0 = int(d["seg_start"][c])
            k = s0 + int(d["strike_idx"][c])
            st = d["body_pos_w"][s0, pi]
            R = _mat(d["body_quat_w"][k, fi])
            sign = float(d["swing_sign"][c])
            rows.append(dict(pos=d["body_pos_w"][k, fi] - np.array([st[0], st[1], 0.0]), vel=d["body_lin_vel_w"][k, fi],
                             normal=sign * R[:, 1], face_x=R[:, 0], sign=sign, lead=int(d["strike_idx"][c]) / float(d["fps"][0])))
        t = lambda k: torch.tensor(np.stack([r[k] for r in rows]), dtype=torch.float32, device=device)  # noqa: E731
        self.pos, self.vel, self.normal, self.face_x = t("pos"), t("vel"), t("normal"), t("face_x")
        self.sign = torch.tensor([r["sign"] for r in rows], dtype=torch.float32, device=device)
        self.lead = torch.tensor([r["lead"] for r in rows], dtype=torch.float32, device=device)  # swing start -> strike
        S = len(self.names)
        self.seg_type = torch.tensor(d["seg_type"] if "seg_type" in d.files else np.arange(S), dtype=torch.long, device=device)
        self.tempo = torch.tensor(d["seg_tempo"] if "seg_tempo" in d.files else np.ones(S), dtype=torch.float32, device=device)
        self.role = torch.tensor(d["seg_role"] if "seg_role" in d.files else np.zeros(S), dtype=torch.long, device=device)
        self.type_names = [str(x) for x in d["type_names"]] if "type_names" in d.files else list(self.names)


class HitterPlanner:
    def __init__(self, cfg: PlannerCfg | None = None, device="cpu"):
        self.cfg = cfg or PlannerCfg()
        self.device = torch.device(device)
        self.swings = SwingLibrary(self.cfg.swings_npz, self.device)
        self.table = self.cfg.table()
        b = self.cfg.ball
        self.k_drag, self.k_magnus, self.r = b.k_drag, b.k_magnus, b.radius
        self.D = b.radius + self.cfg.paddle.half_thickness
        self.e_paddle = self.cfg.paddle.restitution
        T = self.table
        self.x_net = T.center_x
        self.land = torch.tensor([T.center_x - T.length / 2 + self.cfg.land_frac * T.length, self.cfg.land_y,
                                  T.height + b.radius], device=self.device)

    # ------------------------------------------------------------------ flight model (BallSim's, without contacts)
    def _accel(self, v, w):
        return (-self.k_drag * v.norm(dim=-1, keepdim=True) * v + self.k_magnus * torch.cross(w, v, dim=-1)
                + torch.tensor([0.0, 0.0, -G], device=v.device))

    def fly(self, p, v, w, t: torch.Tensor, h=0.002):
        """Free flight for per-ball durations t (N,), RK2 midpoint like BallSim. Returns final p, v."""
        p, v = p.clone(), v.clone()
        n = int(math.ceil(float(t.max()) / h))
        for i in range(n):
            hh = torch.clamp(t - i * h, 0.0, h)[:, None]
            a0 = self._accel(v, w)
            vm = v + 0.5 * hh * a0
            vn = v + hh * self._accel(vm, w)
            p = p + hh * 0.5 * (v + vn)
            v = vn
        return p, v

    def shoot(self, p0, w, p_goal, t, iters=None):
        """Velocity leaving p0 that reaches p_goal after t (drag + Magnus with spin w), by fixed-point shooting."""
        iters = iters or self.cfg.shoot_iters
        v = (p_goal - p0) / t[:, None] - 0.5 * torch.tensor([0.0, 0.0, -G], device=p0.device) * t[:, None]
        for _ in range(iters):
            pe, _ = self.fly(p0, v, w, t)
            v = v + (p_goal - pe) / t[:, None]
        return v

    def net_clear(self, p0, v0, w):
        """Height of the ball centre where its flight crosses the net plane (x = x_net); -inf if it never does."""
        h = 0.002
        p, v = p0.clone(), v0.clone()
        z_net = torch.full((p.shape[0],), -math.inf, device=p.device)
        y_net = torch.zeros(p.shape[0], device=p.device)
        done = torch.zeros(p.shape[0], dtype=torch.bool, device=p.device)
        for _ in range(int(1.5 / h)):
            a0 = self._accel(v, w)
            vm = v + 0.5 * h * a0
            vn = v + h * self._accel(vm, w)
            pn = p + h * 0.5 * (v + vn)
            cross = ~done & (p[:, 0] < self.x_net) & (pn[:, 0] >= self.x_net)
            a = ((self.x_net - p[:, 0]) / (pn[:, 0] - p[:, 0]).clamp_min(1e-9))
            z_net = torch.where(cross, p[:, 2] + a * (pn[:, 2] - p[:, 2]), z_net)
            y_net = torch.where(cross, p[:, 1] + a * (pn[:, 1] - p[:, 1]), y_net)
            done |= cross
            p, v = pn, vn
            if bool(done.all()):
                break
        return z_net, y_net

    # ------------------------------------------------------------------ stage 2: prediction with BallSim
    def predict(self, p, v, w, planes, prior_bounces=None):
        """Simulate each ball (BallSim, no paddle, no robot) and record its crossing of each x plane, after exactly one
        bounce on our half (`prior_bounces` (N,): bounces that already happened before this state, e.g. 1 for a ball
        estimated after its bounce). Returns dict per plane: t, pos, vel, spin, valid (N,)."""
        N, dev = p.shape[0], self.device
        sim = BallSim(N, device=dev, table=self.table)
        sim.reset(torch.arange(N, device=dev), p, v, w)
        far = (torch.tensor([0.0, 0.0, -50.0], device=dev).expand(N, 3).contiguous(),
               torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(N, 4).contiguous())
        P = len(planes)
        out = {k: torch.zeros(P, N, 3, device=dev) for k in ("pos", "vel", "spin")}
        out["t"] = torch.full((P, N), math.nan, device=dev)
        out["valid"] = torch.zeros(P, N, dtype=torch.bool, device=dev)
        near_b = torch.zeros(N, dtype=torch.long, device=dev) if prior_bounces is None else prior_bounces.long().clone()
        bad = torch.zeros(N, dtype=torch.bool, device=dev)
        bounced_step = torch.zeros(N, dtype=torch.bool, device=dev)
        done = torch.zeros(P, N, dtype=torch.bool, device=dev)
        X = torch.tensor(planes, dtype=torch.float32, device=dev)[:, None]  # (P, 1)
        t = 0.0
        h = self.cfg.dt
        # the step is launch-bound: on the GPU one captured CUDA graph per prediction, replayed (the same kernels, the same numbers)
        step = sim.graphed_step(h) if dev.type == "cuda" else (lambda f0, f1: sim.step(h, f0, f1))
        for _ in range(int(self.cfg.horizon / h)):
            p0, v0 = sim.pos.clone(), sim.vel.clone()
            ev = step(far, far)
            nb = ev["table_hit"] & (ev["table_hit_side"] < 0)
            near_b += nb.long()
            bad |= (ev["table_hit"] & (ev["table_hit_side"] > 0)) | ev["net_hit"] | ev["floor_hit"]
            bounced_step = nb
            # all planes at once (P, N): the same arithmetic per element as one plane at a time, ~P x fewer kernel launches
            cross = ~done & (p0[None, :, 0] > X) & (sim.pos[None, :, 0] <= X)
            a = ((p0[None, :, 0] - X) / (p0[None, :, 0] - sim.pos[None, :, 0]).clamp_min(1e-9))[..., None]
            ok = cross & ((near_b == 1) & ~bad & ~bounced_step)[None]
            out["pos"] = torch.where(cross[..., None], p0 + a * (sim.pos - p0), out["pos"])
            out["vel"] = torch.where(cross[..., None], v0 + a * (sim.vel - v0), out["vel"])
            out["spin"] = torch.where(cross[..., None], sim.spin, out["spin"])
            out["t"] = torch.where(cross, t + a[..., 0] * h, out["t"])
            out["valid"] |= ok
            done |= cross
            t += h
            if bool(done.all()):
                break
        return out

    # ------------------------------------------------------------------ stage 3: racket target
    def racket_target(self, p_hit, v_in, w_in, swing, goal=None, ft_pref=None, aim_u=None):
        """Racket state that returns the ball (centre p_hit, velocity v_in, spin w_in) to the landing target. `goal` (N, 3) and
        `ft_pref` (N,) fix the landing point and the preferred flight time (re-planning keeps the aim of the first plan).
        A fresh plan for a fallback swing (role 1) aims short and takes the flight time closest to its clip (PlannerCfg.push_*).
        `aim_u` (N, 4): uniform numbers for the random aim (landing along, across, flight time, push landing) instead of fresh
        draws, so a ball keeps its aim whichever swing, step or estimate it is planned with."""
        N, dev = p_hit.shape[0], self.device
        push = (self.swings.role[swing] == 1) | self.type_mask(self.cfg.push_aim_types)[swing] if goal is None else \
            torch.zeros(N, dtype=torch.bool, device=dev)
        T, c = self.table, self.cfg
        u = lambda lo, hi, k: lo + (hi - lo) * (torch.rand(N, device=dev) if aim_u is None else aim_u[:, k])  # noqa: E731
        if goal is not None:
            ft0 = torch.nan_to_num(ft_pref, nan=self.cfg.flight_times[0]) if ft_pref is not None else \
                torch.full((N,), self.cfg.flight_times[0], device=dev)
            offs = self.cfg.flight_time_offsets if self.cfg.random_aim else tuple(f - self.cfg.flight_times[0] for f in self.cfg.flight_times)
            candidates = [torch.clamp(ft0 + o, min=0.25) for o in offs]
        elif self.cfg.random_aim:
            goal = torch.stack([T.center_x - T.length / 2 + u(*c.land_frac_range, 0) * T.length,
                                T.center_y + u(*c.land_y_range, 1), torch.full((N,), float(self.land[2]), device=dev)], -1)
            ft0 = u(*c.flight_time_range, 2)
            candidates = [torch.clamp(ft0 + o, min=0.25) for o in c.flight_time_offsets]
        else:
            goal = self.land.expand(N, 3)
            candidates = [torch.full((N,), ft, device=dev) for ft in self.cfg.flight_times]
        if bool(push.any()):  # the push's own aim (the draws above stay as they were, so regular rows are unchanged)
            frac = u(*c.push_land_frac_range, 3) if c.random_aim else torch.full((N,), c.push_land_frac, device=dev)
            goal = torch.where(push[:, None], torch.stack([T.center_x - T.length / 2 + frac * T.length, goal[:, 1], goal[:, 2]], -1), goal)
        z_top = self.table.height + self.table.net_height + self.r + self.cfg.net_margin
        y_lim = self.table.width / 2 + self.table.net_overhang
        w_out = w_in if self.cfg.velocity_mode == "match_tangential" else torch.zeros_like(w_in)  # spin kept if no slip

        def candidates_all(tts):  # every flight time at once, (C, N, 3) and (C, N): per ball the same arithmetic as one at a time
            C_ = len(tts)
            rep = lambda x: x.unsqueeze(0).expand(C_, *x.shape).reshape(C_ * N, *x.shape[1:])  # noqa: E731
            v_o = self.shoot(rep(p_hit), rep(w_out), rep(goal), torch.stack(tts, 0).reshape(-1))
            z_net, y_net = self.net_clear(rep(p_hit), v_o, rep(w_out))
            ok = (z_net >= z_top) & ((y_net - self.table.center_y).abs() <= y_lim)
            return v_o.view(C_, N, 3), ok.view(C_, N)

        best_v = torch.zeros(N, 3, device=dev)
        best_dt = torch.full((N,), math.nan, device=dev)
        found = torch.zeros(N, dtype=torch.bool, device=dev)
        cap = c.speed_cap * self.swings.vel[swing].norm(dim=-1) if c.speed_cap > 0 else None
        slow_v, slow_dt, slow_s = best_v.clone(), best_dt.clone(), torch.full((N,), math.inf, device=dev)
        V_all, OK_all = candidates_all(candidates)
        for ci, tt in enumerate(candidates):  # regular swings: the first flight time (in preference order) that clears the net
            v_o, ok = V_all[ci], OK_all[ci].clone()
            ok &= ~push
            if cap is not None:  # ... and is slow enough; the slowest one is kept for the balls where none is
                s = self._racket(v_o, v_in, w_in)[1].norm(dim=-1)
                sl = ok & (s < slow_s)
                slow_v, slow_dt, slow_s = torch.where(sl[:, None], v_o, slow_v), torch.where(sl, tt, slow_dt), torch.where(sl, s, slow_s)
                ok &= s <= cap
            ok &= ~found
            best_v = torch.where(ok[:, None], v_o, best_v)
            best_dt = torch.where(ok, tt, best_dt)
            found |= ok
        if cap is not None:
            sl = ~found & torch.isfinite(slow_s)
            best_v, best_dt, found = torch.where(sl[:, None], slow_v, best_v), torch.where(sl, slow_dt, best_dt), found | sl
        if bool(push.any()):  # push: of the flight times that clear the net, the racket velocity nearest the clip's
            best_cost = torch.full((N,), math.inf, device=dev)
            v_clip = self.swings.vel[swing]
            tts = [torch.full((N,), ft, device=dev) for ft in c.push_flight_times]
            V_all, OK_all = candidates_all(tts)
            for ci, tt in enumerate(tts):
                v_o, ok = V_all[ci], OK_all[ci].clone()
                v_r = self._racket(v_o, v_in, w_in)[1]
                cost = (v_r.norm(dim=-1) - c.push_speed_ratio * v_clip.norm(dim=-1)).abs() if c.push_speed_ratio > 0 else \
                    (v_r - v_clip).norm(dim=-1)
                ok &= push & (cost < best_cost)
                best_v = torch.where(ok[:, None], v_o, best_v)
                best_dt = torch.where(ok, tt, best_dt)
                best_cost = torch.where(ok, cost, best_cost)
                found |= ok
        n, v_r = self._racket(best_v, v_in, w_in)
        p_face = p_hit - self.D * n if self.cfg.contact_offset else p_hit.clone()
        # face orientation: hitting face toward n; blade long axis as close as possible to the reference's
        sign = self.swings.sign[swing]
        y_axis = sign[:, None] * n
        fx = self.swings.face_x[swing]
        x_axis = fx - (fx * y_axis).sum(-1, keepdim=True) * y_axis
        x_axis = x_axis / x_axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        z_axis = torch.cross(x_axis, y_axis, dim=-1)
        quat = mat_to_quat(torch.stack([x_axis, y_axis, z_axis], -1))
        return dict(valid=found, p_face=p_face, v_racket=v_r, normal=n, face_quat=quat, v_out=best_v, flight_time=best_dt,
                    land=goal.clone())

    def _racket(self, v_out, v_in, w_in):
        """Face normal and racket velocity that turn the incoming ball (v_in, w_in) into v_out (HITTER's normal speed, plus
        the contact point's tangential velocity in match_tangential mode)."""
        dv = v_out - v_in
        n = dv / dv.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        v_rn = ((v_out * n).sum(-1) + self.e_paddle * (v_in * n).sum(-1)) / (1 + self.e_paddle)
        v_r = v_rn[:, None] * n
        if self.cfg.velocity_mode == "match_tangential":
            u = v_in + torch.cross(w_in, -self.r * n, dim=-1)  # ball contact point velocity
            v_r = v_r + (u - (u * n).sum(-1, keepdim=True) * n)  # move with it along the face: no slip, no friction
        return n, v_r

    def plan_fixed(self, p, v, w, t0, plane_x, swing, goal, ft_pref, prior_bounces=None):
        """Re-plan for a swing already chosen: ball state (p, v, w) at time t0 (scalar or (N,)), each ball's own hitting
        plane x (N,) and swing (N,), the first plan's landing point and flight time. Same output keys as plan()."""
        xs = torch.unique(torch.round(plane_x * 1e5) / 1e5)
        planes = [float(x) for x in xs]
        pred = self.predict(p, v, w, planes, prior_bounces)
        k = torch.searchsorted(xs, torch.round(plane_x * 1e5) / 1e5)
        ar = torch.arange(p.shape[0], device=self.device)
        sel = lambda key: pred[key][k, ar]  # noqa: E731
        p_hit, v_in, w_in, t_hit, ok = sel("pos"), sel("vel"), sel("spin"), sel("t"), sel("valid")
        tgt = self.racket_target(p_hit, v_in, w_in, swing, goal=goal, ft_pref=ft_pref)
        tgt["valid"] = ok & tgt["valid"]
        t_hit = t_hit + (t0 if t0 is not None else 0.0)
        return dict(swing=swing, t_strike=t_hit, p_ball=p_hit, v_ball=v_in, w_ball=w_in, **tgt)

    def type_mask(self, type_names) -> torch.Tensor:
        """(S,) true for the swings of these stroke types (names)."""
        unknown = set(type_names) - set(self.swings.type_names)
        if unknown:
            raise ValueError(f"stroke types {sorted(unknown)} not in the library's types {self.swings.type_names}")
        ks = [self.swings.type_names.index(t) for t in type_names]
        return torch.isin(self.swings.seg_type, torch.tensor(ks, dtype=torch.long, device=self.device))

    def excluded(self) -> torch.Tensor:
        """(S,) true for the swings of the stroke types in PlannerCfg.exclude_types and the swings in exclude_swings."""
        unknown = set(self.cfg.exclude_swings) - set(self.swings.names)
        if unknown:
            raise ValueError(f"swings {sorted(unknown)} not in the library's swings {self.swings.names}")
        by_name = torch.tensor([n in self.cfg.exclude_swings for n in self.swings.names], dtype=torch.bool, device=self.device)
        return self.type_mask(self.cfg.exclude_types) | by_name

    def plan(self, p, v, w, t0=None, roles=(0, 1), types=None, t_ready=None, aim_u=None, prior_bounces=None, pred=None):
        """Full pipeline for balls at state (p, v, w) at time t0: swing choice, strike time and racket target. Swings with
        role 1 (fallback, e.g. the short push) are only used for balls that no regular swing can play. `roles` = (0,) or (1,)
        plans with only one group (a footwork search tries every step with the regular swings before any push). `types`
        (stroke type indices) restricts the choice to those types: a footwork search can try each type in turn when the
        nearest one fits at no step. `t_ready`: the time the swing can start (the plan exists only then, e.g. after a
        perception latency); a tempo fits if its lead fits after it (default: t0, the time of the ball state). `aim_u`: see
        racket_target. `prior_bounces` (N,): bounces before this state (a ball estimated after its bounce on our half). `pred`:
        predict()'s output for these balls and the current hitting planes, if already computed (it does not depend on roles / types)."""
        sw = self.swings
        planes = [float(x) for x in sw.pos[:, 0]]
        pred = self.predict(p, v, w, planes, prior_bounces) if pred is None else pred
        tm = torch.ones_like(sw.role, dtype=torch.bool) if types is None else \
            torch.isin(sw.seg_type, torch.tensor(list(types), device=self.device))
        tm &= ~self.excluded()
        fb_ = (sw.role == 1) | self.type_mask(self.cfg.fallback_types)
        groups = [m for r, m in ((0, ~fb_ & tm), (1, fb_ & tm)) if r in roles and bool(m.any())]
        if not groups:
            raise ValueError(f"plan(): no swing with roles {roles} and types {types}")
        wait = 0.0 if t_ready is None else t_ready - (0.0 if t0 is None else t0)
        out = self._choose(p, pred, t0, groups[0], wait, aim_u)
        for fb in groups[1:]:  # the fallback group, only for the balls the first group cannot plan
            need = ~out["valid"]
            if bool(need.any()):
                alt = self._choose(p, pred, t0, fb, wait, aim_u)
                use = need & alt["valid"]
                out = {k: torch.where(use.view(-1, *([1] * (v_.dim() - 1))), alt[k], v_) for k, v_ in out.items()}
        return out

    def _choose(self, p, pred, t0, allowed, wait=0.0, aim_u=None):
        """The swing choice of plan(), among the swings where `allowed` (S,) is true; `wait` s pass before a swing can start."""
        sw = self.swings
        N, S = p.shape[0], sw.pos.shape[0]
        ar = torch.arange(N, device=self.device)
        # stroke type: the type whose nominal strike point (y, z) is nearest to the ball's crossing at that type's
        # plane (each type's slowest swing represents it; its tempo variants strike at about the same point)
        d_seg = torch.stack([(pred["pos"][s, :, 1:] - sw.pos[s, 1:]).norm(dim=-1) for s in range(S)], 0)
        d_seg = torch.where(pred["valid"] & allowed[:, None], d_seg, torch.full_like(d_seg, math.inf))
        n_types = int(sw.seg_type.max()) + 1
        types = [k for k in range(n_types) if any(int(sw.seg_type[s]) == k and bool(allowed[s]) for s in range(S))]
        rep = [min((s for s in range(S) if int(sw.seg_type[s]) == k and bool(allowed[s])), key=lambda s: float(sw.tempo[s])) for k in types]
        D = torch.stack([d_seg[r] for r in rep], 0)  # (types, N)
        dist, ti = D.min(0)
        fits = torch.stack([(pred["t"][s] - wait >= sw.lead[s] + self.cfg.policy_dt - 1e-6) & pred["valid"][s] for s in range(S)], 0)
        least_turn = self.cfg.type_choice == "least_turn"
        if self.cfg.type_choice in ("on_time", "least_turn"):  # the nearest type with a swing on time, within on_time_slack of the nearest
            on = torch.stack([torch.stack([fits[s] & allowed[s] for s in range(S) if int(sw.seg_type[s]) == k], 0).any(0) for k in types], 0)
            D2 = torch.where(on & (D <= dist[None] + self.cfg.on_time_slack + 1e-9), D, torch.full_like(D, math.inf))
            d2, ti2 = D2.min(0)
            use = torch.isfinite(d2)
            ti = torch.where(use, ti2, ti)
            dist = torch.where(use, d2, dist)
        elif self.cfg.type_choice != "nearest":
            raise ValueError(f"PlannerCfg.type_choice {self.cfg.type_choice!r}: nearest, on_time or least_turn")
        if least_turn and aim_u is None and self.cfg.random_aim:  # one aim draw for both plans of a ball (racket_target draws per call)
            aim_u = torch.rand(N, 4, device=self.device)
        typ = torch.tensor(types, device=self.device)[ti]
        # tempo: the slowest swing of that type whose lead fits the time left; else the fastest (then it is late)
        swing = torch.zeros(N, dtype=torch.long, device=self.device)
        best_tempo = torch.full((N,), math.inf, device=self.device)
        fastest = torch.zeros(N, dtype=torch.long, device=self.device)
        fast_tempo = torch.full((N,), -math.inf, device=self.device)
        for s in range(S):
            if not bool(allowed[s]):
                continue
            mine = sw.seg_type[s] == typ
            better = mine & fits[s] & (sw.tempo[s] < best_tempo)
            swing = torch.where(better, s, swing)
            best_tempo = torch.where(better, sw.tempo[s], best_tempo)
            quick = mine & pred["valid"][s] & (sw.tempo[s] > fast_tempo)
            fastest = torch.where(quick, s, fastest)
            fast_tempo = torch.where(quick, sw.tempo[s], fast_tempo)
        late = torch.isinf(best_tempo)
        swing = torch.where(late, fastest, swing)
        sel = lambda k: pred[k][swing, ar]  # noqa: E731
        p_hit, v_in, w_in, t_hit = sel("pos"), sel("vel"), sel("spin"), sel("t")
        tgt = self.racket_target(p_hit, v_in, w_in, swing, aim_u=aim_u)
        tgt["valid"] = torch.isfinite(dist) & tgt["valid"]  # a predicted crossing AND a net-clearing return
        if least_turn:
            swing, typ, dist, p_hit, v_in, w_in, t_hit, tgt = self._least_turn(
                pred, allowed, fits, types, D2, use & ~late, swing, typ, dist, p_hit, v_in, w_in, t_hit, tgt, aim_u)
        t_hit = t_hit + (0.0 if t0 is None else t0)
        return dict(swing=swing, type=typ, late=late, t_strike=t_hit, p_ball=p_hit, v_ball=v_in, w_ball=w_in,
                    offset_yz=dist, **tgt)

    def _least_turn(self, pred, allowed, fits, types, D2, ok, swing, typ, dist, p_hit, v_in, w_in, t_hit, tgt, aim_u):
        """type_choice "least_turn" (PlannerCfg): among the types "on_time" accepted (D2 finite), per ball the type whose slowest
        on-time swing's clip velocity is turned least from the racket velocity of the plan made (tgt); capped types last; a type
        other than the plan's own only if its crossing is inside least_turn_reach. Balls where `ok` (an on-time plan) and that plan
        is valid move to that swing when its own plan is valid."""
        sw = self.swings
        N, S = swing.shape[0], sw.pos.shape[0]
        ar = torch.arange(N, device=self.device)
        cand = torch.full((len(types), N), -1, dtype=torch.long, device=self.device)  # each type's slowest on-time swing
        best_tempo = torch.full((len(types), N), math.inf, device=self.device)
        for j, k in enumerate(types):
            for s in range(S):
                if not bool(allowed[s]) or int(sw.seg_type[s]) != k:
                    continue
                better = fits[s] & (sw.tempo[s] < best_tempo[j])
                cand[j] = torch.where(better, s, cand[j])
                best_tempo[j] = torch.where(better, sw.tempo[s], best_tempo[j])
        vr = tgt["v_racket"]
        sp = vr.norm(dim=-1)
        u = vr / sp[:, None].clamp_min(1e-9)
        cs = cand.clamp_min(0)
        vc = sw.vel[cs]  # (types, N, 3)
        cos = ((vc * u[None]).sum(-1) / vc.norm(dim=-1).clamp_min(1e-9)).clamp(-1.0, 1.0)
        score = torch.rad2deg(torch.acos(cos))
        if self.cfg.speed_cap > 0:
            score = score + 180.0 * (sp[None] > self.cfg.speed_cap * vc.norm(dim=-1)).float()
        lat, lo, hi = self.cfg.least_turn_reach  # a type other than on_time's pick: the crossing inside the reach box
        d = pred["pos"][cs, ar[None]] - sw.pos[cs]  # (types, N, 3)
        reach = (d[..., 1].abs() <= lat) & (d[..., 2] >= lo) & (d[..., 2] <= hi)
        score = torch.where(torch.isfinite(D2) & (cand >= 0) & (reach | (cand == swing[None])), score, torch.full_like(score, math.inf))
        best, j = score.min(0)
        s1 = cand[j, ar]
        move = ok & tgt["valid"] & torch.isfinite(best) & (s1 != swing)
        if not bool(move.any()):
            return swing, typ, dist, p_hit, v_in, w_in, t_hit, tgt
        s1 = torch.where(move, s1, swing)
        sel = lambda k: pred[k][s1, ar]  # noqa: E731
        p1, v1, w1, t1 = sel("pos"), sel("vel"), sel("spin"), sel("t")
        tg1 = self.racket_target(p1, v1, w1, s1, aim_u=aim_u)
        move &= tg1["valid"]
        m1 = lambda a, b: torch.where(move.view(-1, *([1] * (a.dim() - 1))), a, b)  # noqa: E731
        typ1 = torch.tensor(types, device=self.device)[j]
        d1 = D2[j, ar]
        tgt = {k: m1(tg1[k], v_) for k, v_ in tgt.items()}
        return m1(s1, swing), m1(typ1, typ), m1(d1, dist), m1(p1, p_hit), m1(v1, v_in), m1(w1, w_in), m1(t1, t_hit), tgt
