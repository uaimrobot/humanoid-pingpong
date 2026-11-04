"""Where a shot went wrong: the shot recorder's log (RoboJuDo `run_pingpong.py --log run.json`) split into the links of the chain.

    python scripts/deploy/analyze_shots.py run.json [--shots]

Per shot (times after the shot's origin, positions in the table frame, mm):
    ball model  the planner's predicted ball at its strike time (the LAST plan applied, and the FIRST) against the ball perception saw
                then (interpolated, incoming part only): the estimator + flight model (ball.yaml) error, with the prediction horizon
    timing      when the swing struck (the swing clock reaching the clip's strike frame) minus when the ball reached the hitting plane
                (the observed ball crossing the planned ball position's x)
    racket      the paddle face (forward kinematics of the joint angles, on the pelvis pose the policy saw) against the target it was
                given: its closest approach to the target and when (relative to the commanded strike: one control step late is the
                normal lag of position control), and the face normal's angle to the target normal there
    closest     the ball's closest approach to the paddle face centre, and when (relative to the commanded strike); a ball whose
                centre passes more than ~8 cm from the face centre missed the blade
Both closest approaches are taken on a 1 ms grid (the ball and the face, sampled at 120-240 Hz and 50 Hz, interpolated linearly).
Read: a large ball-model error with a small racket error = the ball does not fly as the model says (fit ball.yaml, spin, the cameras'
rate); a racket error = the robot does not reach its target (delay, gains, a target beyond reach); a timing error alone = late plans
or a clock offset. The racket's position comes from the joints, not from a tracked paddle: a paddle rigid body would be the check.
"""

import argparse
import json
import sys

import numpy as np

BLADE = 0.08  # m: ball centre to face centre at which a ball still meets the blade (blade half-width + ball radius, roughly)


def interp(B, t):
    """The ball (n, 4: t x y z) at time t, by linear interpolation; None outside the samples."""
    if len(B) < 2 or t < B[0, 0] or t > B[-1, 0]:
        return None
    return np.array([np.interp(t, B[:, 0], B[:, k]) for k in (1, 2, 3)])


def incoming(B):
    """The ball samples up to its nearest point to the robot (smallest x): after that it has been hit (or bounced off something)."""
    if not len(B):
        return B
    return B[: int(np.argmin(B[:, 1])) + 1]


def crossing_time(B, x):
    """When the incoming ball crossed the plane at x (it flies toward -x), interpolated; None if it never did within the samples."""
    for i in range(1, len(B)):
        if B[i - 1, 1] >= x >= B[i, 1] and B[i - 1, 1] != B[i, 1]:
            return B[i - 1, 0] + (B[i - 1, 1] - x) / (B[i - 1, 1] - B[i, 1]) * (B[i, 0] - B[i - 1, 0])
    return None


def shot_report(s):
    r = dict(shot=s.get("shot_id"), end=s.get("end", "?"), swing=s.get("swing", "-"), played=s.get("played", False), late=s.get("late", False),
             n_ball=len(s.get("ball", [])), n_plans=len(s.get("plans", [])))
    B = incoming(np.array(s.get("ball", []), float).reshape(-1, 4))
    plans = s.get("plans", [])
    F = s.get("step_fields")
    S = np.array(s.get("steps", []), float).reshape(-1, len(F)) if F else np.zeros((0, 1))
    col = {k: i for i, k in enumerate(F or [])}
    if not plans:
        return r
    for tag, pl in (("last", plans[-1]), ("first", plans[0])):
        p = interp(B, pl["t_strike"])
        if p is not None:
            r[f"ball_err_{tag}"] = (p - np.array(pl["p_ball"])) * 1000
            r[f"horizon_{tag}"] = pl["t_strike"] - pl["t_av"]
    if not len(S):
        return r
    if "grav_err" in col:  # the pelvis pose perception reported against the IMU's gravity (a pelvis solved upside down is ~100-180 deg off)
        r["bad_pose"] = float((S[:, col["grav_err"]] > 30.0).mean())
    if "g_imu_x" in col and (S[:, col["mode"]] == 0).any():  # at rest: the pelvis rigid body's pitch and roll against the IMU
        G = S[S[:, col["mode"]] == 0]
        gi, gm = (G[:, [col[f"g_{k}_{a}"] for a in "xyz"]] for k in ("imu", "mocap"))
        ang = lambda g: np.degrees(np.stack([np.arctan2(g[:, 0], -g[:, 2]), np.arctan2(-g[:, 1], -g[:, 2])], 1))  # noqa: E731
        r["axes_off"] = np.median(ang(gm) - ang(gi), axis=0)
    sw = S[(S[:, col["mode"]] == 1)]
    k = np.nonzero(sw[:, col["tts"]] <= 1e-6)[0]
    if not len(k):
        return r
    row = sw[k[0]]
    t_hit = row[col["t"]]
    r["t_strike_exec"] = t_hit
    i_hit = np.nonzero((S[:, col["mode"]] == 1) & (S[:, col["tts"]] <= 1e-6))[0][0]
    if s.get("q") and len(s["q"]) == len(S) and s["q_target"][i_hit] is not None:  # joint targets vs angles at the commanded strike
        r["jerr"], r["jnames"] = np.array(s["q_target"][i_hit]) - np.array(s["q"][i_hit]), s["joint_names"]
    r["t_strike_plan"] = plans[-1]["t_strike"]
    tc = crossing_time(B, plans[-1]["p_ball"][0])
    if tc is not None:
        r["timing_ms"] = (t_hit - tc) * 1000
    # on a 1 ms grid from 0.1 s before to 0.1 s after the commanded strike: the face (and the target, the normal) interpolated
    ts = S[:, col["t"]]
    grid = np.arange(max(t_hit - 0.1, ts[0]), min(t_hit + 0.1, ts[-1]), 0.001)
    if len(grid) < 2:
        return r
    sel = lambda names: np.stack([np.interp(grid, ts, S[:, col[k]]) for k in names], 1)  # noqa: E731
    Fg, Tg, Ng = sel(("face_x", "face_y", "face_z")), sel(("tp_x", "tp_y", "tp_z")), sel(("n_x", "n_y", "n_z"))
    i = int(np.argmin(np.linalg.norm(Fg - Tg, axis=1)))
    r["racket_err"], r["racket_dt_ms"] = (Fg[i] - Tg[i]) * 1000, (grid[i] - t_hit) * 1000
    tn = np.array(plans[-1]["normal"])
    r["normal_err_deg"] = float(np.degrees(np.arccos(np.clip(Ng[i] @ tn / max(np.linalg.norm(Ng[i]) * np.linalg.norm(tn), 1e-9), -1, 1))))
    keep = (grid >= B[0, 0]) & (grid <= B[-1, 0]) if len(B) >= 2 else np.zeros(len(grid), bool)
    if keep.any():
        Bg = np.stack([np.interp(grid[keep], B[:, 0], B[:, k]) for k in (1, 2, 3)], 1)
        dv = Bg - Fg[keep]
        j = int(np.argmin(np.linalg.norm(dv, axis=1)))
        r["closest_mm"], r["closest_dt_ms"], r["closest_vec"] = np.linalg.norm(dv[j]) * 1000, (grid[keep][j] - t_hit) * 1000, dv[j] * 1000
    return r


def fmt(v, w=6):
    return f"{v:{w}.0f}" if v is not None and np.isfinite(v) else " " * (w - 1) + "-"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--shots", action="store_true", help="one line per shot")
    a = ap.parse_args()
    d = json.load(open(a.log))
    shots, meta, results = d.get("shots", []), d.get("meta", {}), d.get("results", [])
    if not shots:
        sys.exit("no shots in this log")
    if "steps" not in shots[0]:
        sys.exit("no shot recorder data in this log: run the player with --log <file>.json (a newer run_pingpong.py + pingpong runtime)")
    print(f"{a.log}: {meta.get('config', '?')}, {meta.get('date', '?')}, {len(shots)} shots"
          + (f", stop: {meta['stop']}" if meta.get("stop") else "") + (f", estimator ball noise {meta['ball_noise_m'] * 1000:g} mm" if meta.get("ball_noise_m") else "")
          + (f", racket height offset {meta['racket_z_offset_m'] * 100:+.0f} cm" if meta.get("racket_z_offset_m") else "") + (f", {meta['n_busy']} balls came while a swing was busy" if meta.get("n_busy") else ""))
    R = [shot_report(s) for s in shots]
    if results and len(results) == len(R):  # simulation: the referee's verdict
        for r, res in zip(R, results):
            r["end"] = "RETURNED" if res.get("returned") else "net" if res.get("net") else "missed" if not res.get("contact") else "not returned"
    if a.shots:
        print(f"{'shot':>4} {'end':>12} {'swing':>18} {'ball@strike last':>18} {'hor':>4} {'first':>6} {'hor':>4} {'timing':>6} "
              f"{'racket err (x y z)':>20} {'at':>4} {'n deg':>5} {'closest':>7} {'at':>5}")
        for r in R:
            be, bf, re_ = r.get("ball_err_last"), r.get("ball_err_first"), r.get("racket_err")
            print(f"{r['shot']!s:>4} {r['end']:>12} {r['swing'][:18]:>18} "
                  + (" ".join(fmt(x, 5) for x in be) if be is not None else " " * 15 + "-") + "  "
                  + fmt(r.get("horizon_last", np.nan) * 1000, 4) + " " + fmt(np.linalg.norm(bf) if bf is not None else np.nan) + " "
                  + fmt(r.get("horizon_first", np.nan) * 1000, 4) + " " + fmt(r.get("timing_ms")) + " "
                  + (" ".join(fmt(x, 6) for x in re_) if re_ is not None else " " * 19 + "-") + " " + fmt(r.get("racket_dt_ms"), 4) + " "
                  + fmt(r.get("normal_err_deg"), 5) + " " + fmt(r.get("closest_mm"), 7) + " " + fmt(r.get("closest_dt_ms"), 5))
    ends = {}
    for r in R:
        ends[r["end"]] = ends.get(r["end"], 0) + 1
    ax = [r["axes_off"] for r in R if "axes_off" in r]
    if ax:
        print("pelvis rigid body against the IMU at rest (pitch nose down +, roll left side up +; the recorded face carries it, the policy "
              "does not): " + " ".join(f"{x:+.1f}" for x in np.median(ax, axis=0)) + " deg")
    bp = [r["bad_pose"] for r in R if "bad_pose" in r]
    if bp:
        print(f"pelvis pose off the IMU's gravity by > 30 deg (Motive solved it upside down?): in {sum(b > 0.05 for b in bp)} of {len(bp)} "
              f"shots, {np.mean(bp):.0%} of the recorded steps")
    print("\noutcomes:", ", ".join(f"{k} {v}" for k, v in sorted(ends.items(), key=lambda x: -x[1])),
          f"| played {sum(r['played'] for r in R)}, late plans {sum(bool(r['late']) for r in R)}")

    def med(key, f=lambda x: x):
        v = [f(r[key]) for r in R if key in r]
        return (np.median(v), np.percentile(v, 90), len(v)) if v else (np.nan, np.nan, 0)

    rows = [("ball model: predicted vs seen at the strike, last plan |err|", med("ball_err_last", np.linalg.norm), "mm"),
            ("   its prediction horizon", med("horizon_last", lambda x: x * 1000), "ms"),
            ("ball model: first plan |err|", med("ball_err_first", np.linalg.norm), "mm"),
            ("   its prediction horizon", med("horizon_first", lambda x: x * 1000), "ms"),
            ("timing: swing's strike - ball at the hitting plane", med("timing_ms"), "ms"),
            ("   |timing|", med("timing_ms", abs), "ms"),
            ("racket: closest approach |face - target|", med("racket_err", np.linalg.norm), "mm"),
            ("   when, relative to the commanded strike", med("racket_dt_ms"), "ms"),
            ("racket: face normal vs target normal", med("normal_err_deg"), "deg"),
            ("closest approach ball centre - face centre", med("closest_mm"), "mm"),
            ("   when, relative to the strike", med("closest_dt_ms"), "ms")]
    print(f"\n{'':52s} {'median':>8} {'p90':>8}   n")
    for name, (m, p, n), u in rows:
        print(f"{name:52s} {m:8.1f} {p:8.1f} {n:3d}  {u}")
    for key, name in (("ball_err_last", "ball model error, last plan"), ("racket_err", "racket error")):
        v = np.array([r[key] for r in R if key in r])
        if len(v):
            print(f"{name} per axis (x fwd to the opponent, y left, z up), median: " + " ".join(f"{x:+.0f}" for x in np.median(v, 0)) + " mm")
    J = [(r["jerr"], r["jnames"]) for r in R if "jerr" in r]
    if J:
        E, names = np.array([j[0] for j in J]), J[0][1]
        print(f"\njoint target minus joint angle at the commanded strike (deg; a steady offset = the joint sags / is pushed by load), "
              f"{len(J)} shots:")
        for i in np.argsort(-np.abs(np.median(E, 0)))[:8]:
            print(f"  {names[i]:28s} median {np.degrees(np.median(E[:, i])):+6.1f}  p90 |.| {np.degrees(np.percentile(np.abs(E[:, i]), 90)):5.1f}")
    v = np.array([r["closest_vec"] for r in R if "closest_vec" in r])
    if len(v):
        print("ball minus face at the closest approach, median: " + " ".join(f"{x:+.0f}" for x in np.median(v, 0)) + " mm"
              + f"; balls within {BLADE * 100:.0f} cm of the face centre: {int((np.linalg.norm(v, axis=1) < BLADE * 1000).sum())} / {len(v)}")


if __name__ == "__main__":
    main()
