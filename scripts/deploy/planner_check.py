"""The planner alone, on real balls: would the ball have gone back if the racket had been EXACTLY where and when the plan said?
A shot log (RoboJuDo `run_pingpong.py --log x.json`) has every plan applied and the ball samples perception saw; no robot involved.

    python scripts/deploy/planner_check.py shots_1751.json --checkpoint <run>/model_N.pt [--shots]

Per shot:
  * the ball as it really flew: the estimator fitted to ALL its incoming samples (up to its nearest point to the robot: after that it
    was hit), in hindsight - position, velocity and spin, bounce included;
  * a perfect racket for a plan: the face centre at the plan's face position at its strike time, moving at its racket velocity
    (straight, within +-80 ms of the strike), facing its normal; the blade as simulated (159 x 150 mm ellipse, rim);
  * the sim's ball physics (pingpong/ball/ball_physics.py BallSim: the paddle face and rim, table, net, floor) from the fitted state
    through the strike to the landing.
Outcome per plan: return (lands on the opponent's half), net, own half, out (long / wide), miss (the ball passes the blade; the
in-plane offset of the ball from the face centre where it crosses the face's plane is printed). For the FIRST plan applied and the
LAST (the target the robot was going for when it swung), with the ball's position error at the strike time (plan vs hindsight).
`own ball` (sanity): the same perfect racket against the plan's OWN predicted ball (its position and velocity at the strike, the
hindsight spin): should return ~all - what is left is the planner's / contact model's own failure.
Read: last plan returns most balls -> the misses on the robot come from the racket (the policy, the arm, the pelvis pose); it
does not -> the ball model / estimator (or the planner) loses them before the policy is involved.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = next((p for p in Path(__file__).resolve().parents if (p / "pingpong" / "__init__.py").exists()), None)
sys.path.insert(0, str(ROOT))
from pingpong.ball.ball_physics import BallSim  # noqa: E402
from pingpong.deploy import ball_pipeline as bp  # noqa: E402
from pingpong.planner.fast_estimator import OnlineEstimator  # noqa: E402
from pingpong.planner.fast_planner import _rk2  # noqa: E402

DT = 0.005
WINDOW = 0.08  # s around the strike in which the perfect racket exists (outside it the face is far away)
FAR = np.array([0.0, 0.0, -50.0])
AFTER = 1.6  # s simulated past the strike
FIT_OK = 0.035  # m: the fit's rms to the samples after the bounce below which it stands for the real ball (6 mm per axis noise:
# ~10 mm; fits of real balls 9-31 mm, of a tracker that followed something else 40-230 mm)
LEAD = 0.12  # s before the strike the simulation starts (the fitted state is carried back there in free flight)


def incoming(B):
    """The samples up to the ball's nearest point to the robot (smallest x)."""
    return B[: int(np.argmin(B[:, 1])) + 1] if len(B) else B


def mat_to_quat(R):
    """wxyz of a rotation matrix (columns = the frame's axes)."""
    w = math.sqrt(max(1.0 + R[0, 0] + R[1, 1] + R[2, 2], 1e-12)) / 2
    if w > 1e-3:
        return np.array([w, (R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w)])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = math.sqrt(max(1.0 + R[i, i] - R[j, j] - R[k, k], 1e-12)) * 2
    q = np.zeros(4)
    q[0] = (R[k, j] - R[j, k]) / s
    q[1 + i] = s / 4
    q[1 + j] = (R[j, i] + R[i, j]) / s
    q[1 + k] = (R[k, i] + R[i, k]) / s
    return q


def face_quat(n):
    """The face frame (BallSim: y = the face normal, x / z = the blade's length / width) for a normal: x horizontal."""
    n = np.asarray(n, float) / np.linalg.norm(n)
    x = np.cross(n, [0.0, 0.0, 1.0])
    x = x / np.linalg.norm(x) if np.linalg.norm(x) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return mat_to_quat(np.stack([x, n, np.cross(x, n)], 1))


def hindsight(B, C, cam_hz, noise):
    """(p, v, w, t_ref, bounces seen) of the ball fitted to all incoming samples (times after the origin), or None."""
    Bi = incoming(B)
    if len(Bi) < 6:
        return None
    est = OnlineEstimator(C, cam_hz, noise, gate_sigma=8.0)
    for k, r in enumerate(Bi):  # estimated every few samples, as online: its bounce detection builds on the earlier fits
        est.add(float(r[0]), r[1:4])
        if k >= 5 and k % 4 == 0:
            est.estimate(float(r[0]))
    p, v, w, t_ref, pb = est.estimate(float(Bi[-1, 0]))
    return np.asarray(p, float), np.asarray(v, float), np.asarray(w, float), float(Bi[0, 0] if t_ref is None else t_ref), int(pb)


def back(planner, p, v, w, t_ref, t_to):
    """The fitted state carried back in free flight from t_ref to t_to (2 ms steps), not below the table top (the bounce: the fit
    after it does not hold before it). Returns (p, v, t)."""
    floor = planner.T.height + planner.r
    t = t_ref
    while t > t_to + 1e-9:
        h = min(0.002, t - t_to)
        p1, v1 = _rk2(p, v, w, -h, planner.kd, planner.km, planner.g)
        if p1[2] < floor:
            break
        p, v, t = p1, v1, t - h
    return p, v, t


def fit_rms(planner, p, v, w, t_ref, Bi):
    """How well the fitted flight matches the samples after the bounce: (rms in m, samples used), the fit carried back sample by
    sample in free flight. A large rms: the samples are not one ball (another object followed, a hit the tracker kept)."""
    floor = planner.T.height + planner.r
    d = []
    for r in Bi[::-1]:
        if r[0] > t_ref + 1e-9:
            continue
        p1, v1, t1 = back(planner, p, v, w, t_ref, float(r[0]))
        if t1 > r[0] + 1e-6 or p1[2] < floor:  # reached the bounce
            break
        d.append(float(np.linalg.norm(p1 - r[1:4])))
        p, v, t_ref = p1, v1, t1
    return (float(np.sqrt(np.mean(np.square(d)))) if d else np.inf), len(d)


def play(sim, state, t0, plan):
    """BallSim from (p, v, w) at t0 with the perfect racket of `plan` (None: no racket). Returns a dict: outcome, the ball at the
    strike time, the landing point, the in-plane offset where the ball crossed the face plane."""
    p, v, w = state
    sim.reset(torch.tensor([0]), torch.tensor(p[None], dtype=torch.float32), torch.tensor(v[None], dtype=torch.float32),
              torch.tensor(w[None], dtype=torch.float32))
    ts = float(plan["t_strike"]) if plan is not None else np.inf
    q = torch.tensor(face_quat(plan["normal"])[None], dtype=torch.float32) if plan is not None else torch.tensor([[1.0, 0, 0, 0]])
    pf, vr = (np.asarray(plan["p_face"], float), np.asarray(plan["v_racket"], float)) if plan is not None else (None, None)

    def face(t, on):
        return torch.tensor((pf + vr * (t - ts) if on else FAR)[None], dtype=torch.float32)

    out = dict(outcome="miss" if plan is not None else "none", hit=False, rim=False, net=False, land=None, ball_at_strike=None, offset=None)
    t, prev_y = t0, None
    t_stop = (ts if np.isfinite(ts) else t0 + 1.0) + AFTER
    while t < t_stop:
        on = plan is not None and abs(t - ts) <= WINDOW and abs(t + DT - ts) <= WINDOW
        pb = sim.pos[0].numpy().astype(float)
        if out["ball_at_strike"] is None and np.isfinite(ts) and t + DT > ts:
            vb = sim.vel[0].numpy().astype(float)
            out["ball_at_strike"] = pb + vb * (ts - t)
        if on and not out["hit"]:  # where the ball crosses the face's plane: its offset from the face centre in that plane
            c = pf + vr * (t - ts)
            n = np.asarray(plan["normal"], float)
            y = float((pb - c) @ n)
            if prev_y is not None and np.sign(y) != np.sign(prev_y):
                d = pb - c
                out["offset"] = float(np.linalg.norm(d - (d @ n) * n))
            prev_y = y
        ev = sim.step(DT, (face(t, on), q), (face(t + DT, on), q))
        t += DT
        if bool(ev["paddle_hit"][0]):
            out["hit"] = True
            out["rim"] = out["rim"] or bool(ev["rim_hit"][0])
            if out["offset"] is None:
                c = pf + vr * (t - ts)
                n = np.asarray(plan["normal"], float)
                d = sim.pos[0].numpy().astype(float) - c
                out["offset"] = float(np.linalg.norm(d - (d @ n) * n))
        if out["hit"]:
            out["net"] = out["net"] or bool(ev["net_hit"][0])
            if bool(ev["table_hit"][0]):
                side = int(ev["table_hit_side"][0])
                out["land"] = ev["table_hit_point"][0].numpy().astype(float)
                out["outcome"] = ("return (net)" if out["net"] else "return") if side > 0 else "own half"
                return out
            if bool(ev["floor_hit"][0]):
                out["outcome"] = "net" if out["net"] else "out"
                return out
        if not sim.active[0] or sim.pos[0, 2] < -1.0:
            break
    if out["hit"] and out["outcome"] == "miss":
        out["outcome"] = "net" if out["net"] else "out"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--checkpoint", help="default: the log's (its run sets the planner's table and ball)")
    ap.add_argument("--noise", type=float, default=0.007, help="the hindsight fit's noise per axis (m)")
    ap.add_argument("--cam-hz", type=float, default=None, help="default: the log's")
    ap.add_argument("--shots", action="store_true", help="one line per shot")
    args = ap.parse_args()
    log = json.load(open(args.log))
    meta = log.get("meta", {})
    ck = args.checkpoint or meta.get("checkpoint")
    if not ck or not Path(ck).exists():
        sys.exit(f"checkpoint {ck} not found: pass --checkpoint")
    planner = bp.make_planner(*bp.run_settings(ck))
    cam_hz = args.cam_hz or float(meta.get("cam_hz", 240.0))
    sim = BallSim(1, "cpu", table=planner.T)

    rows = []
    for i, s in enumerate(log["shots"]):
        B = np.asarray(s.get("ball") or [], float).reshape(-1, 4)
        plans = s.get("plans") or []
        if not plans:
            continue
        hs = hindsight(B, planner.C, cam_hz, args.noise)
        if hs is None:
            rows.append(dict(i=i + 1, skip="too few samples"))
            continue
        p, v, w, t_ref, bounced = hs
        seen_to = float(incoming(B)[-1, 0])
        rms, n_fit = fit_rms(planner, p, v, w, t_ref, incoming(B))
        r = dict(i=i + 1, end=s.get("end"), n_plans=len(plans), seen_to=seen_to, spin=float(np.linalg.norm(w)), rms=rms, n_fit=n_fit,
                 bounced=bounced > 0 and n_fit >= 5, good=bounced > 0 and n_fit >= 5 and rms <= FIT_OK)
        if not r["bounced"] and seen_to > float(plans[-1]["t_strike"]) + 0.1:  # a track far past the strike with no flight after a
            r["bounced"], r["rms"] = True, np.inf  # bounce that fits: the samples are not one ball's flight
        for key, pl in (("first", plans[0]), ("last", plans[-1])):
            p0, v0, t0 = back(planner, p, v, w, t_ref, float(pl["t_strike"]) - LEAD) if t_ref > float(pl["t_strike"]) - LEAD else (p, v, t_ref)
            o = play(sim, (p0, v0, w), t0, pl)
            err = None if o["ball_at_strike"] is None else 1000 * float(np.linalg.norm(o["ball_at_strike"] - np.asarray(pl["p_ball"])))
            r[key] = dict(o, err=err, t_strike=float(pl["t_strike"]), extrapolated=float(pl["t_strike"]) > seen_to + 0.03)
        pl = plans[-1]  # sanity: the plan's own ball (at its strike, run back 30 ms in a straight line), the hindsight spin
        pb_, vb_ = np.asarray(pl["p_ball"], float), np.asarray(pl["v_ball"], float)
        r["own"] = play(sim, (pb_ - 0.03 * vb_, vb_, w), float(pl["t_strike"]) - 0.03, pl)
        rows.append(r)

    ok = [r for r in rows if "skip" not in r]
    print(f"{args.log}: {len(log['shots'])} shots, {len(ok)} with plans and enough samples "
          f"({sum(1 for r in rows if 'skip' in r)} skipped); planner {ck}")
    if args.shots:
        print("\n shot  end      seen to  spin  fit rms         | FIRST plan: t*    ball err  outcome        offset | LAST plan: t*    ball err  outcome"
              "        offset | own ball")
        for r in rows:
            if "skip" in r:
                print(f" {r['i']:4d}  ({r['skip']})")
                continue
            f, l_ = r["first"], r["last"]

            def cell(x):
                e = "   -" if x["err"] is None else f"{x['err']:4.0f}"
                off = "   -" if x["offset"] is None else f"{1000 * x['offset']:4.0f}"
                return f"{x['t_strike']:5.2f}{'*' if x['extrapolated'] else ' '} {e} mm  {x['outcome']:<13} {off} mm"
            fit = ("  lost <= bounce" if not r["bounced"] else f"{1000 * r['rms']:4.0f} mm{' ' if r['good'] else '!'}       " if np.isfinite(r["rms"])
                   else "     -   !       ")
            print(f" {r['i']:4d}  {str(r['end']):<8} {r['seen_to']:5.2f} s {r['spin']:4.0f}  {fit} | {cell(f)} | {cell(l_)} | {r['own']['outcome']}")
        print("  (* the strike lies past the last sample seen: the 'real' ball there is the fit's extrapolation;"
              f" ! the fit misses the samples after the bounce by > {1000 * FIT_OK:.0f} mm rms or uses < 5;\n   no bounce: the ball was"
              " lost there - the 'real' ball is the fit's own extrapolation, nothing to test against)")

    def summary(name, get, among=None):
        outs = [get(r) for r in (ok if among is None else among)]
        n = len(outs)
        if not n:
            return
        cnt = {}
        for o in outs:
            cnt[o["outcome"]] = cnt.get(o["outcome"], 0) + 1
        ret = cnt.get("return", 0) + cnt.get("return (net)", 0)
        errs = [o["err"] for o in outs if o.get("err") is not None]
        offs = [1000 * o["offset"] for o in outs if o.get("offset") is not None]
        e = f"ball err median {np.median(errs):4.0f} mm" if errs else ""
        f = f"offset in the face plane median {np.median(offs):3.0f} mm" if offs else ""
        print(f"  {name:<34} returned {ret:3d}/{n} ({100 * ret / n:5.1f} %)   " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())
              if not k.startswith("return")) + f"   {e}  {f}")

    good = [r for r in ok if r["good"]]
    nb = sum(1 for r in ok if not r["bounced"])
    print(f"\nperfect racket on the real ball (hindsight fit): the {len(good)} shots seen after their bounce whose fit matches the "
          f"samples (rms <= {1000 * FIT_OK:.0f} mm);\n  left out: {nb} lost at or before the bounce (< 5 samples after it: perception lost them), "
          f"{len(ok) - len(good) - nb} whose samples are not one ball's flight")
    summary("first plan", lambda r: r["first"], good)
    summary("last plan", lambda r: r["last"], good)
    seen = [r for r in good if not r["last"]["extrapolated"]]
    summary("last plan, ball seen to the strike", lambda r: r["last"], seen)
    print(f"all {len(ok)} shots (the fit may not be the real ball):")
    summary("first plan", lambda r: r["first"])
    summary("last plan", lambda r: r["last"])
    print("sanity, perfect racket on the plan's own ball:")
    summary("last plan", lambda r: r["own"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
