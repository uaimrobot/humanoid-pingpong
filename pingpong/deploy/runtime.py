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
times are seconds after the shot's origin, positions in the table frame. scripts/deploy/analyze_shots.py reads them. Per step also the
joint angles ("q"), the targets ("q_target") and (2026-12-10) the joint speeds and the IMU's angular velocity exactly as the policy is
given them ("dq": policy joint order, rad/s; "ang_vel": pelvis frame, rad/s): the sensor noise the policy sees
(logs/c3_precision/noise/), and (2026-12-24) the motors' torque when the caller passes it ("tau": policy joint order, N m; the robot's
tau_est, the simulation's applied torque). Record only: the policy's inputs and outputs are unchanged.

Shadow swings (cfg.script_plans = a shot log): the policy alone - the log's plans are applied to the swing clock on a timer
(script_plans.ScriptPipeline in place of the BallPipeline), the balls perception reports are ignored, the pelvis pose is used.
Manual planner (cfg.manual_port): the policy alone, live - plans typed in scripts/deploy/planner_console.py arrive over UDP
(manual_plans.ManualPipeline in place of the BallPipeline); balls ignored, every swing recorded, its racket result sent back.

Inside: perception messages -> BallPipeline (OnlineEstimator + FastPlanner jobs, results applied to the SwingClock) -> observation ->
Actor -> joint targets. The same classes run in scripts/main/live_mujoco.py.
"""

from __future__ import annotations

import json
import socket
import time
from collections import deque
from dataclasses import dataclass, field
from types import SimpleNamespace

import numpy as np

from pingpong import paths
from pingpong.deploy import ball_pipeline as bp
from pingpong.deploy.actor import Actor, JointMap
from pingpong.deploy.aim_plan import AimPlan, aim_u_record, shot_aim
from pingpong.deploy.library import SwingLibrary
from pingpong.deploy.observation import ObsHistory, build_obs, forward_xy, layout, ref_lookahead
from pingpong.deploy.pelvis_height import LegFK
from pingpong.deploy.pelvis_track import PelvisTrack
from pingpong.deploy.perception import END, START, Perception, encode_joints
from pingpong.deploy.manual_plans import ManualPipeline, racket_report
from pingpong.deploy.script_plans import ScriptPipeline
from pingpong.deploy.ball_markers import DETECTOR
from pingpong.deploy.body_fk import BodyFK
from pingpong.deploy.shot_detector import ShotDetector
from pingpong.deploy.swing_clock import SWING, WAIT, SwingClock
from pingpong.deploy.table_frame import mat_to_quat_xyzw
from pingpong.deploy.toe_line import leg_joints
from pingpong.deploy.torso_pose import TorsoToPelvis

# the robot's aim ranges (RuntimeConfig.aim_range, 2026-12-09): where the planner's random-aim goals are drawn (PlannerCfg
# land_frac_range, land_y_range; None: the planner's default). A 5 x 5 tile grid on the far half: tiles 27.4 deep x 30.5 cm wide.
AIM_RANGES = {
    "inner": None,  # 0.27-1.10 m past the net, |y| <= 0.45 m (land_frac 0.6-0.9): the inner 3 x 3 tiles
    "whole": ((0.55, 0.95), (-0.61, 0.61)),  # between the OUTER tile centres: 0.14-1.23 m past the net (the row next to the net
    # included, user 2026-12-09), |y| <= 0.61 m
}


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
    # m; > 0: when the committed plane's fixed re-plan has no valid crossing, a re-plan may move the plane + station forward / back by up
    # to this much (BallPipeline; only while >= the run's restep_min steps remain); 0: off. ON at 0.10 for the robot from 2026-12-06 (user
    # chose 0.10 over 0.15): self-rally s5_26500, 2 seeds, OptiTrack preset (= the robot's mocap settings) 9.14 -> 10.67 returns per rally
    # [+0.73, +2.31], camera +0.88 [+0.40, +1.35]; stale-plan balls 4-6 % -> 1-2 %; launcher suite unchanged (docs/self_rally_test_analysis.md)
    replane_max: float = 0.10
    spin_prior: float = 0.0  # rad/s of topspin as the estimator's prior mean (0 = zero-mean prior). Tested 2026-12-06 and REJECTED: worse first plans
    # a ball that bounces on the FAR half first (thrown like a serve) is started afresh from that bounce, so its bounce on our half counts as
    # the one (OnlineEstimator far_restart). Off: such a ball is not planned (2026-12-22 robot runs: planned 4 of 12; balls bouncing on our
    # half only 58 of 60), because the far bounce counts as ours and the real one makes two. OFF for the robot (2026-12-22): MuJoCo
    # (sim_runtime, model_31000, 120 Hz / 7 mm, planner time x5, 256 serve-like balls seeded from the real ones): on = returned 1.2 -> 65.2 %,
    # but the robot touched the TABLE on 59 % of them (training-like balls: 8 %, unchanged by this setting): after two bounces these balls
    # cross the hitting area 7-13 cm lower (p50 16-18 cm above the table top at x 0.45-0.6 m vs 24-25 cm), so the paddle goes down to the
    # table. Feed balls that bounce once, on the robot's half
    far_bounce_restart: bool = False
    freeze_steps: int = 3
    net_margin: float = 0.06
    lat_comfort: float = 0.15
    # m; > 0: a plan whose sideways step TOWARD THE BODY for its swing (a forehand's to the left) is larger than this is taken only when no
    # stroke type at any forward / back step has a smaller one (FastPlanner inside_step_pref); 0: off. ON at 0.3 for the robot from
    # 2026-12-06 (user chose 0.3): such forehands returned 30-56 % (inside step >= 0.4 m) because the policy drifts back to the clip's own
    # strike point; a backhand / push 0.1-0.45 m forward was in reach. Self-rally (re-plane 0.10 in both arms, 2 seeds): s5_26500 OptiTrack
    # 10.30 -> 12.70 returns per rally [+1.28, +3.60], camera 7.18 -> 8.91 [+1.05, +2.41]; every checkpoint up; Isaac closed loop: the
    # changed balls 79.6 -> 97.9 % returned. ~6 % of robot balls become backhand pushes / drives (docs/self_rally_test_analysis.md, C3)
    # KEPT at 0.3 after the table test (user, 2026-12-06): it raises robot-table contact in the self-rally 3.7 -> 6.5 % of robot balls
    # (pelvis / torso 1.0 -> 2.4 %; short launcher balls 19.7 -> 27.7 %), but the table-safe variant below gives up most of the gain
    inside_step_pref: float = 0.3
    # m; not None: the inside-step replacement only when it steps at most this far forward, else the plan without the preference
    # (FastPlanner inside_step_fwd_max; table-safe variant). OFF for the robot (user, 2026-12-06): self-rally s5_26500, 2 seeds,
    # off / 0.3 / 0.3 + this at 0.2: OptiTrack 10.36 / 12.60 / 11.30, camera 7.81 / 9.15 / 7.62 returns per rally, table contact
    # 3.7 / 6.5 / 4.4 %. Table contact is mostly the policy's own habit (short balls with the rule off: 20 %, trunk 12 %, ~360 N): a
    # training matter. Switch this on (0.2) only if the real robot hits the table (logs/c3_precision/tablesafe/report.txt)
    inside_step_fwd_max: float = None
    # the learned per-ball aim correction (a scripts/checks/aim_learn.py json, "type": "mlp"; FastPlanner aim_correction): the planner
    # aims each ball where this policy's predicted miss lands it on the goal. None: off. It belongs to ONE checkpoint (fitted on that
    # policy's MuJoCo self-rally misses) and was fitted in simulation only: a real robot's racket errors may differ (added 2026-12-08;
    # MuJoCo, fresh seeds: s5_land model_31000 + data/aim_calib/aim_mlp_s5L_31000.json 5 x 5 tiles 75.8 / 67.6 % OptiTrack / camera
    # vs 54.0 / 47.4 % without; docs/self_rally_test_analysis.md "Route 2 results")
    aim_correction: str | None = None
    # the late aim correction (a scripts/checks/aim_late_learn.py json, "type": "mlp_late"; FastPlanner aim_late): the aim correction
    # decided again at every re-plan made at least the json's cutoff before the strike, from that re-plan's ball prediction and spin
    # estimate (the first plan still uses aim_correction; after the cutoff the goal stays). None: off. Needs aim_correction (tested
    # only together). Belongs to ONE checkpoint and was fitted in simulation only (added 2026-12-09; MuJoCo, fresh seeds: s5_land
    # model_31000 + aim_mlp_s5L_31000.json + data/aim_calib/aim_late_s5L_31000_250.json 5 x 5 tiles 83.6 / 75.1 % OptiTrack / camera
    # vs 75.8 / 67.6 % without, rallies 6 / 13 % longer; docs/self_rally_test_analysis.md "The late aim correction: built and tested")
    aim_late: str | None = None
    # where the returns are aimed (AIM_RANGES): "inner" (the inner 3 x 3 tiles of a 5 x 5 grid, as trained and as before) or "whole"
    # (the whole far half: goals between the outer tile centres, the row next to the net included). Each aim correction belongs to
    # ONE range (its json's "aim_range", absent = inner): the runtime refuses a correction fitted for the other range. Added
    # 2026-12-09; MuJoCo self-rally, model_31000, aiming at all 25 tiles (logs/c3_precision/edge_corr/report.txt), in the aimed tile
    # OptiTrack / camera: no correction 36 / 34 %, the inner corrections 55 / 49 %, the whole-half corrections
    # (data/aim_calib/aim_mlp_s5L_31000_wh.json + aim_late_s5L_31000_wh_250.json) 60 / 53 % (outer ring 49 / 43 %); the row next to
    # the net stays ~20 % whatever the correction (those balls land ~20 cm long, 10 % in the net); out balls 3.7 / 4.4 %. The
    # whole-half corrections on the inner range place the same but cut the rallies ~20 %, hence one correction set per range
    aim_range: str = "inner"
    # the shot-by-shot aim (pingpong/deploy/aim_plan.py, 2026-12-12): a tile of the 5 x 5 grid and / or the ball speed off the racket
    # per ball, cycled, e.g. "3,3" / "2,2; 2,4; 4,2; 4,4" / "3,3@5.0" / "*@5.5" (rows from the net, columns from the robot's right).
    # None: random goals in aim_range, random flight times (as before). Tiles outside aim_range are refused. Balls only (refused
    # with script_plans / manual_port)
    aim_plan: str | None = None
    avoid_late: bool = False  # the planner prefers a footwork step / stroke type that starts on time over a late swing (opt-in)
    late_types: tuple = ()  # with avoid_late: for the balls late anyway, these stroke types first (the sim-tested: forehand, backhand)
    # swings the planner never chooses (added 2026-12-24; () = off): names of swings (e.g. "block_fh") or of stroke types (e.g.
    # "forehand": every tempo of it) of the checkpoint's swing library, on top of the run's own exclusions (its training.yaml
    # planner_options). Only the choice changes: re-plans keep the swing already chosen. A name the library does not have, or one that
    # leaves no swing to choose, is refused. Why: the 12-23 robot runs re-played in the MuJoCo twin with one steady plan: model_31000's
    # block_fh returned 0 -> 20 % (its real plans ask the racket 0.58 m above the pelvis vs 0.22 m in sim, 42 cm wider, 1.7x faster).
    # RoboJuDo MuJoCo 2026-12-24 (model_31000 + its aim corrections, lab-like sensing 120 Hz / 7 mm, planner time x1), the 12-23 real
    # normal throws (138 balls fitted from their pre-bounce samples, 4 seeds x 160): returned none 75.3 %, block_fh 76.2, fh_drive_p35
    # 77.2, both 81.6 (every seed 81-83 vs 73-79); robot-table contact 2.5 -> 4.4 % (the paddle); standard balls 91.1 -> 91.4 %.
    # OFF for the robot until tried there
    skip_swings: tuple = ()
    # stroke types the planner tries only when no other type gives a plan (added 2026-12-29; () = off): stroke type names (e.g.
    # "forehand": every tempo of it) of the checkpoint's swing library, after the run's own fallback types (its training.yaml
    # planner_options). Unlike skip_swings, those swings stay for the balls no other type can play. Only the choice changes: re-plans
    # keep the swing already chosen. A swing name (name its type), an unknown name, a type with no swing left to choose, or a list that
    # leaves no type to try first is refused. Why: in the 12-23 robot runs model_31000's forehand broke down when the real plans moved
    # (MuJoCo twin of the 15:26 + 16:11 runs: 49 % of its 35 balls returned vs 92 % with steady plans), while fix8 played such balls
    # with yt_fh_high. MuJoCo twin (live pipeline, 105 normal throws, model_31000 + its aim corrections), last resort [forehand,
    # fh_push_p5, fh_push_p9, fh_drive_p35]: returned 55 -> 66 (+17 / -6; skip_swings [block_fh, fh_drive_p35]: 59); with
    # fitted_bounce + retime_max 6: 73 -> 76 (fix8 79). RoboJuDo MuJoCo (lab-like sensing, the 16:11 real throw paths, 258 balls,
    # fitted_bounce + retime_max 6): 67.8 -> 72.5 %, paddle-table contact 3.9 -> 3.1 %; standard balls 79.2 -> 76.8 % (re-running the
    # same setting moves these 2-3 points). Without fh_drive_p35 in the list those balls went to fh_drive_p35: 65.5 %, table contact
    # 7.8 %. OFF for the robot until tried there
    last_resort_swings: tuple = ()
    # the incoming ball's bounce on our half fitted to the real balls (added 2026-12-27; False = off = BallSim's bounce, as before):
    # the table's restitution 0.945 -> 0.92 and friction 0.25 -> 0.15, and no effect of the spin on the flight after that bounce, the
    # spin itself kept for the paddle hit (fast_planner.FITTED_BOUNCE; the return's flight unchanged). Why: in the 12-23 robot runs
    # (152 normal throws) the ball curved less after the bounce than predicted: plans made 450-600 / 600+ ms before the strike missed
    # the ball by 101 / 121 mm at the strike, 85 / 103 with this (re-run of the robot's own plans; values fitted on one policy's runs,
    # tested on the other's). MuJoCo twin of those runs with the live pipeline, normal throws returned: model_31000 52.4 -> 62.9 %
    # (+20 / -9 balls), fix8 68.6 -> 74.5 %. But in RoboJuDo MuJoCo, whose ball DOES bounce as BallSim (model_31000, lab-like
    # sensing): standard / mixed-spin / heavy-spin balls 93 / 81 / 70 -> 81 / 70 / 58 %. Setting the spin to 0 after the bounce
    # instead was worse in both (the paddle hit planned for a ball without spin). OFF for the robot until tried there
    fitted_bounce: bool = False
    # the running swing's strike time follows the re-plans (added 2026-12-28; 0 = off = as before): once the clip runs, each applied
    # re-plan whose strike step differs from the clip's moves the clip's strike ONE step toward it (a one-step stall of the reference,
    # or taking one back / skipping a frame), at most this many steps either way per swing (swing_clock.py, "retime"). Before, a
    # running clip kept the strike time it started with (12-23 robot runs: off by a median 43 ms, p90 140 ms at the strike) and a
    # re-plan could only slide the target along the racket velocity. MuJoCo twin of the 15:26 + 16:11 robot runs (model_31000, live
    # pipeline, 105 normal throws): strike-time error left after the last re-plan median / p90 60 / 160 -> 0 / 20 ms; returned 55 ->
    # 60 (10 steps; 3: 58, 6: 59), with fitted_bounce 66 -> 73 (6) / 72 (10), no falls; small, not significant alone. model_31000
    # trained with neither mid-swing stalls nor skips (retime_prob 0; only the ready hold before the clip). OFF for the robot until
    # tried there
    retime_max: int = 0
    # the swing's strike comes this many SECONDS before the plan's (added 2026-12-29; 0 = off = as before): the swing clock runs the
    # clip so that its strike frame falls swing_lead before the plan's strike time, at the plan's own racket target, and the planner
    # judges whether a swing starts on time with the same lead (SwingClock / FastPlanner strike_lead). Why: in the 2026-12-29 robot_1
    # runs the joints put the paddle 140 mm (median) off its planned point at the plan's strike time, 30 ms late along the swing (fix8
    # with the F settings: 22 ms), against 62-71 mm and 3-6 ms in RoboJuDo MuJoCo with the same settings on the same throws; 26 of
    # the 29 misses were the paddle's placement, not the ball's prediction (3-4 cm). It can fix the late part only, not the sideways
    # part (99 mm). RoboJuDo MuJoCo, F settings, lab sensing (3 x 128 standard balls / the 23 real throws x 3 seeds): the paddle comes
    # about the lead earlier (-1 -> -21 ms); with the sim's on-time arm returns 70.6 -> 70.8 % / 75.8 -> 68.2 % (+2 -7, not
    # significant); with every target sent 40 ms late (paddle +11 / +28 ms late, returns 48.0 / 48.4 %) a 20 ms lead gave 51.3 /
    # 56.1 % (ball for ball +33 -24 / +11 -5, p 0.29 / 0.21) and 40 ms overshot (-27 / -10 ms; 50.6 / 40.9 %). 20 ms = one policy
    # step is the clean value (others round the strike to the step grid and slide the target for the rest). 0 .. 0.1 s. OFF for the
    # robot until tried there
    swing_lead: float = 0.0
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
    # which rigid body perception tracks (2026-12-11): "pelvis" (the pose arrives as the pelvis's) or "torso" (it arrives as torso_link's
    # and is turned into the pelvis's with the waist angles of its capture time, torso_pose.py). A message with the other body only is
    # left out (no pose: the policy does not start / the stale-pose watchdog stops it) and reported
    pose_body: str = "pelvis"
    torso_q_age: float = 0.0  # s: how much older the joint angles handed to observe() are than its `now` (torso only)
    # a file: record every message's torso pose with the waist angles of its capture time (and the pelvis pose when the message has
    # one), the leg angles and the IMU's gravity for scripts/deploy/torso_calibration.py; written by close(). Record only: the
    # policy's inputs are unchanged
    pose_record: str | None = None
    pose_record_max: int = 240 * 1800  # rows kept at most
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


def skip_swing_names(motion_file, names):
    """The swing names RuntimeConfig.skip_swings stands for: each name is a swing of the library at motion_file, or a stroke type
    (all its swings). An unknown name raises."""
    lib = np.load(motion_file)
    swings = [str(x) for x in lib["seg_names"]]
    types = [str(x) for x in lib["type_names"]] if "type_names" in lib.files else list(swings)
    seg_type = lib["seg_type"].astype(int) if "seg_type" in lib.files else np.arange(len(swings))
    out = []
    for nm in names:
        nm = str(nm)
        if nm in swings:
            out.append(nm)
        elif nm in types:
            out += [sw for sw, k in zip(swings, seg_type) if types[k] == nm]
        else:
            raise ValueError(f"skip_swings: {nm!r} is neither a swing {swings} nor a stroke type {types} of {motion_file}")
    return tuple(dict.fromkeys(out))


def last_resort_type_names(motion_file, names):
    """The stroke types RuntimeConfig.last_resort_swings names: each a stroke type of the library at motion_file (the planner orders
    stroke types, not single swings). A swing name or an unknown name raises."""
    lib = np.load(motion_file)
    swings = [str(x) for x in lib["seg_names"]]
    types = [str(x) for x in lib["type_names"]] if "type_names" in lib.files else list(swings)
    seg_type = lib["seg_type"].astype(int) if "seg_type" in lib.files else np.arange(len(swings))
    out = []
    for nm in names:
        nm = str(nm)
        if nm in types:
            out.append(nm)
        elif nm in swings:
            raise ValueError(f"last_resort_swings: {nm!r} is a swing; name its stroke type {types[seg_type[swings.index(nm)]]!r} "
                             "(the planner orders stroke types, not single swings)")
        else:
            raise ValueError(f"last_resort_swings: {nm!r} is not a stroke type {types} of {motion_file}")
    return tuple(dict.fromkeys(out))


class PingPongRuntime:
    def __init__(self, checkpoint, frame=None, cfg=None, clock=time.perf_counter, actor_path=None, seed=0):
        """checkpoint: a training checkpoint (<run>/model_N.pt; its run's params/training.yaml sets the planner and the swing
        library). frame: a TableFrame to run perception in this process (single-process simulations; set_frame() later works too);
        None when perception is its own program. actor_path: load the actor from this .npz/.pt instead (no torch: Actor.export_npz)."""
        self.cfg, self.clock = cfg or RuntimeConfig(), clock
        c = self.cfg
        cmd, opts = bp.run_settings(checkpoint)
        if c.aim_late and not c.aim_correction:
            raise ValueError("aim_late is set without aim_correction: the late correction was tested only on top of it")
        if c.aim_range not in AIM_RANGES:
            raise ValueError(f"aim_range {c.aim_range!r}: one of {sorted(AIM_RANGES)}")
        for key in ("aim_correction", "aim_late"):
            if getattr(c, key):
                fitted = json.load(open(paths.resolve(getattr(c, key)))).get("aim_range", "inner")
                if fitted != c.aim_range:
                    raise ValueError(f"{key} {getattr(c, key)} was fitted for aim_range {fitted!r}, but aim_range is {c.aim_range!r}: "
                                     "use the corrections of that range (whole: data/aim_calib/aim_mlp_s5L_31000_wh.json + "
                                     "aim_late_s5L_31000_wh_250.json; inner: aim_mlp_s5L_31000.json + aim_late_s5L_31000_250.json)")
        self.lib = SwingLibrary(paths.resolve(cmd["motion_file"]))
        self.skipped = skip_swing_names(paths.resolve(cmd["motion_file"]), c.skip_swings) if c.skip_swings else ()
        self.last_resort = last_resort_type_names(paths.resolve(cmd["motion_file"]), c.last_resort_swings) if c.last_resort_swings else ()
        # after the run's own fallback types (None: those alone, as before)
        last_types = tuple(dict.fromkeys([*opts.get("fallback_types", []), *self.last_resort])) if self.last_resort else None
        lead = float(c.swing_lead)
        if not 0.0 <= lead <= 0.1:
            raise ValueError(f"swing_lead {c.swing_lead!r}: seconds from 0 to 0.1 (0 = off; 0.02 = one policy step)")
        self.planner = bp.make_planner(cmd, opts, net_margin=c.net_margin, lat_comfort=c.lat_comfort, avoid_late=c.avoid_late,
                                       late_types=tuple(c.late_types), paddle_e=c.planner_paddle_e, inside_step_pref=c.inside_step_pref,
                                       inside_step_fwd_max=c.inside_step_fwd_max, aim_correction=c.aim_correction, aim_late=c.aim_late,
                                       exclude_swings=self.skipped, fitted_bounce=c.fitted_bounce, last_types=last_types,
                                       strike_lead=lead)
        if self.skipped and bool(self.planner.excl.all()):
            raise ValueError(f"skip_swings {list(c.skip_swings)} leaves the planner no swing to choose (the run itself excludes "
                             f"{[n for n, x in zip(self.planner.names, self.planner.excl) if x and n not in self.skipped]})")
        if self.last_resort:
            pl = self.planner
            open_types = {str(pl.type_names[int(k)]) for k, x in zip(pl.seg_type, pl.excl) if not x}
            gone = [t for t in self.last_resort if t not in open_types]
            if gone:
                raise ValueError(f"last_resort_swings: {gone} have no swing left to choose (skipped, or excluded by the run itself)")
            if not open_types - set(last_types):
                raise ValueError(f"last_resort_swings {list(c.last_resort_swings)} leaves the planner no stroke type to try first "
                                 f"(the run's own fallback types: {list(opts.get('fallback_types', []))})")
        if AIM_RANGES[c.aim_range] is not None:
            self.planner.cfg.land_frac_range, self.planner.cfg.land_y_range = AIM_RANGES[c.aim_range]
        self.aim_plan = None
        if c.aim_plan:
            if c.script_plans or c.manual_port:
                raise ValueError("aim_plan aims the returns of real balls: not with script_plans / manual_port")
            self.aim_plan = AimPlan(c.aim_plan, c.aim_range)
            if self.aim_plan.grid is not None:
                self.planner.aim_grid = self.aim_plan.grid
        self.actor = Actor(actor_path or checkpoint)
        self.jmap = JointMap(self.lib.joint_names)
        if c.pose_body not in ("pelvis", "torso"):
            raise ValueError(f"pose_body {c.pose_body!r}: pelvis or torso")
        # torso: the torso samples wait here for the waist angles of their capture time; a pose record needs the same angles
        self.torso = TorsoToPelvis(self.lib.joint_names, q_age=c.torso_q_age) if c.pose_body == "torso" else None
        self.pose_rec_conv = (self.torso or TorsoToPelvis(self.lib.joint_names, q_age=c.torso_q_age)) if c.pose_record else None
        self.pose_rec_legs = None  # a pose record also keeps the leg angles and the IMU's gravity (torso_calibration.py --toes)
        if c.pose_record:
            self.pose_rec_legs = leg_joints(LegFK())
            names = list(self.lib.joint_names)
            self._rec_leg_idx = np.array([names.index(j) for j in self.pose_rec_legs])
        self.pose_rows = []
        # the observation layout: the run's reference look-ahead (version-1) or none (the 107 / 104 contract, e.g. fix8)
        self.lookahead = [int(k) for k in (cmd.get("ref_lookahead_steps") or [])]
        self.lookahead_terms = tuple(cmd.get("ref_lookahead_terms") or ["joint_pos"])
        # + past frames for a run trained with observation_history (2026-12-11; none = (0, ()), the observation unchanged)
        self.history = bp.run_history(checkpoint)
        self.with_normal = layout(self.actor.obs_dim, self.lookahead, len(self.lib.joint_names), self.lookahead_terms, self.history)
        self.obs_hist = ObsHistory(*self.history, with_normal=self.with_normal)
        if int(c.retime_max) != c.retime_max or c.retime_max < 0:
            raise ValueError(f"retime_max {c.retime_max!r}: a whole number of steps >= 0 (0 = off)")
        self.swing = SwingClock(self.lib, c.dt, wait_hold=c.wait_hold, freeze_steps=c.freeze_steps,
                                restep_min=bp.restep_steps(cmd, c.restep), lat_comfort=c.lat_comfort, lateral_limits=self.planner.fwy,
                                retime_max=int(c.retime_max), strike_lead=lead)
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
                                        timer=time.perf_counter, threaded=c.threaded, time_fn=clock,
                                        lock_steps=max(self.lookahead, default=0), replane_max=c.replane_max, spin_prior=c.spin_prior,
                                        far_restart=c.far_bounce_restart)
        self.perception = None
        if frame is not None:
            self.set_frame(frame)
        self.rng = np.random.default_rng(seed)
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
        self.obs_hist.reset()  # a history run's past frames: the next observation fills them
        self.ptrack = PelvisTrack(self.cfg)  # the pelvis samples -> the pose now (gate, latest samples, extrapolation)
        if self.torso is not None:
            self.torso.reset()
        self._rec_pending = deque()  # pose record: (t, torso pos, R, pelvis pos, R or None) waiting for the waist angles at t
        self._rec_state = deque()  # pose record: (t, leg angles + gravity) of the latest steps
        self.n_msgs = self.n_pelvis_msgs = 0  # perception messages received, and those with the pose (the stale-pose watchdog's diagnosis)
        self.n_wrong_body = 0  # messages with only the other rigid body (pose_body)
        self._joints_to, self._joints_sent = None, -np.inf  # a viewer on the Motive PC asks for the joint angles: (socket, address)
        self._own_body_t = None  # when the last message with this player's rigid body arrived (capture time)
        self._wrong_warned = -np.inf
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
        self.write_pose_record()

    # the pelvis pose (PelvisTrack): latest accepted sample (position, rotation, capture time) or None; the gate
    @property
    def pelvis(self):
        return self.ptrack.latest

    @property
    def pelvis_gate(self):
        return self.ptrack.gate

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
        self._joints_to = getattr(m, "reply", None)
        self._on_pose(m)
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
                if self.aim_plan is None:
                    aim_u = self.rng.uniform(0, 1, 4)
                else:
                    aim_u = self.aim_plan.next(self.rng)
                    rec.update(aim_u=aim_u_record(aim_u), aim=shot_aim(aim_u))
                self.pipe.start_shot(m.t, aim_u, record=rec)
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

    def _on_pose(self, m):
        """The message's rigid-body pose(s): the pelvis straight to the track, the torso to wait for the waist angles at its time."""
        torso = getattr(m, "torso_pos", None) is not None
        pelvis = m.pelvis_pos is not None
        if self.pose_rec_conv is not None and torso and len(self.pose_rows) + len(self._rec_pending) < self.cfg.pose_record_max:
            self._rec_pending.append((m.t, np.asarray(m.torso_pos, float), np.asarray(m.torso_R, float),
                                      None if not pelvis else np.asarray(m.pelvis_pos, float), None if not pelvis else np.asarray(m.pelvis_R, float)))
        own, other = (torso, pelvis) if self.torso is not None else (pelvis, torso)
        if own:
            self.n_pelvis_msgs += 1
            self._own_body_t = m.t
            if self.torso is not None:
                self.torso.add_torso(m.t, m.torso_pos, m.torso_R)
            else:
                self.ptrack.add(m.t, m.pelvis_pos, m.pelvis_R)
        elif other:
            self.n_wrong_body += 1
            if (self._own_body_t is None or m.t - self._own_body_t > 1.0) and m.t - self._wrong_warned > 5.0:
                self._wrong_warned = m.t
                mine, theirs = ("torso", "pelvis") if self.torso is not None else ("pelvis", "torso")
                print(f"[runtime] perception sends the {theirs.upper()} rigid body, this player expects the {mine.upper()} (pose_body = "
                      f"{self.cfg.pose_body!r}): no pose is used ({self.n_wrong_body} such messages). Run perception and the player with the "
                      "same body", flush=True)

    def _on_joints(self, now, q, gravity_b=None):
        """The step's joint angles: the torso samples (and the pose record's) they cover become pelvis samples / record rows."""
        if self.torso is not None:
            self.torso.add_q(now, q)
            for t, pos, R, _ in self.torso.flush():
                self.ptrack.add(t, pos, R)
        if self.pose_rec_conv is not None:
            if self.torso is None:
                self.pose_rec_conv.add_q(now, q)
            if gravity_b is not None:
                st, t_q = self._rec_state, float(now) - self.cfg.torso_q_age
                if st and t_q < st[-1][0] - 0.5:  # the clock went back (a new simulation): start afresh
                    st.clear()
                if not st or t_q > st[-1][0] + 1e-9:
                    st.append((t_q, np.concatenate([np.asarray(q, float)[self._rec_leg_idx], np.asarray(gravity_b, float)])))
                while len(st) > 2 and st[1][0] < t_q - 1.0:
                    st.popleft()
            keep = deque()
            for r in self._rec_pending:
                w = self.pose_rec_conv.waist_at(r[0])
                if w is None:
                    keep.append(r)
                    continue
                row = [round(r[0], 6)] + [round(float(v), 6) for v in w] + [round(float(v), 6) for v in r[1]]
                row += [round(float(v), 7) for v in mat_to_quat_xyzw(r[2])]
                row += [None] * 7 if r[3] is None else [round(float(v), 6) for v in r[3]] + [round(float(v), 7) for v in mat_to_quat_xyzw(r[4])]
                self.pose_rows.append(row + self._rec_state_at(r[0]))
            self._rec_pending = keep

    def _send_joints(self, now, q, gravity_b):
        """The joint angles, the gravity direction and the swing's planned hit back to the Motive PC, every control step while its viewer is
        open (1 kB, 0.03 ms): for looking only. It reads the swing clock and changes nothing; whatever goes wrong here is not the
        player's problem."""
        self._joints_sent = now
        try:
            sock, addr = self._joints_to
            sw = self.swing
            plan = dict(p=sw.tp, n=sw.tn, tts=sw.time_to_strike, swing=self.lib.names[sw.clip]) if sw.mode == SWING else None
            sock.sendto(encode_joints(self.lib.joint_names, q, gravity_b, plan, now), getattr(socket, "MSG_DONTWAIT", 0), addr)
        except Exception:  # noqa: BLE001
            self._joints_to = None

    def _rec_state_at(self, t):
        """The leg angles and the gravity direction at time t, between the steps around it (as the waist angles); nulls without them."""
        st = self._rec_state
        if not st:
            return [None] * (len(self.pose_rec_legs) + 3)
        i = next((k for k in range(len(st) - 1, -1, -1) if st[k][0] <= t), 0)
        (ta, a), (tb, b) = st[i], st[min(i + 1, len(st) - 1)]
        u = 0.0 if tb <= ta else min(max((t - ta) / (tb - ta), 0.0), 1.0)
        return [round(float(v), 6) for v in a + u * (b - a)]

    def write_pose_record(self):
        """The pose record (cfg.pose_record) as JSON: rows of t, waist angles, torso pose, pelvis pose (null when not seen), leg angles,
        gravity direction in the pelvis axes."""
        if not self.cfg.pose_record or not self.pose_rows:
            return
        conv = self.pose_rec_conv
        out = dict(fields=["t"] + list(conv.waist) + ["torso_x", "torso_y", "torso_z", "torso_qx", "torso_qy", "torso_qz", "torso_qw",
                                                       "pelvis_x", "pelvis_y", "pelvis_z", "pelvis_qx", "pelvis_qy", "pelvis_qz", "pelvis_qw"]
                   + self.pose_rec_legs + ["gravity_x", "gravity_y", "gravity_z"],
                   waist=list(conv.waist), legs=self.pose_rec_legs, pose_body=self.cfg.pose_body, torso_q_age=self.cfg.torso_q_age, frame="table",
                   note="torso pose as perception sent it (its torso mount applied); joint angles and gravity (pelvis axes) interpolated to the "
                        "capture time",
                   rows=self.pose_rows)
        with open(self.cfg.pose_record, "w") as f:
            json.dump(out, f)
        print(f"[runtime] pose record: {len(self.pose_rows)} rows -> {self.cfg.pose_record}", flush=True)

    def _end_shot(self, reason, t=None):
        self.pipe.finish()
        rec = self.pipe.record
        rec["end"] = reason
        if "steps" in rec and t is not None:
            rec["t_end"] = round(float(t - self.shot_t0), 4)
            self._tail = (rec, self.shot_t0, t + self.cfg.record_after)
        self.pipe.end_shot()
        self.shot_t0 = self.shot_id = None

    def _record_step(self, now, q, pos, R, gravity_b, dq=None, ang_vel_b=None, tau=None):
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
            if dq is not None:  # the policy's joint speeds and gyro as given (2026-12-10: the robot's sensor noise)
                rec.setdefault("dq", []).append([round(float(v), 4) for v in dq])
            if ang_vel_b is not None:
                rec.setdefault("ang_vel", []).append([round(float(v), 4) for v in ang_vel_b])
            if tau is not None:  # the motors' torque, N m, in q's order (2026-12-24: the robot's tau_est, the simulation's applied torque)
                rec.setdefault("tau", []).append([round(float(v), 3) for v in tau])
            self._rec_now = rec
        except Exception as e:  # noqa: BLE001
            print(f"[runtime] shot recorder off: {e!r}", flush=True)
            self.face_fk = None
            self._tail = None

    def pelvis_age(self, now):
        return self.ptrack.age(now)

    def pelvis_now(self, now):
        """The pelvis pose at `now` (position, rotation) in the table frame (PelvisTrack.now: the latest sample carried forward)."""
        return self.ptrack.now(now)

    # ---- one policy step --------------------------------------------------------------------------------------------------
    # step() = observe() + act() + advance(); RoboJuDo's pipeline calls them apart (it advances the clock only in its main loop,
    # not while it ramps the joints to the ready pose or blends the policy in).
    def observe(self, now, q, dq, ang_vel_b, gravity_b, tau=None):
        """Apply the plans that are usable at `now`, then build the observation. q, dq: joint angles / speeds in the policy's joint
        order; ang_vel_b: the pelvis angular velocity and gravity_b: the gravity direction, both in the pelvis frame (the IMU).
        tau (optional): the motors' torque in q's order, only recorded (the shot log's "tau"), never observed.
        Returns (obs, info); obs is None while no pelvis pose has arrived."""
        events = []
        if self._joints_to is not None:
            self._send_joints(now, q, gravity_b)
        self._on_joints(now, q, gravity_b)  # (torso: this step's angles turn the waiting torso samples into pelvis samples)
        if self.cfg.script_plans:
            self._script_tick(now)
        elif self.cfg.manual_port:
            self._manual_tick(now)
        if self.pipe.active:
            events = self.pipe.step(now, int(round((now - self.shot_t0) / self.cfg.dt)))
        info = dict(events=events, pelvis_age=self.pelvis_age(now), ok=self.pelvis is not None)
        if self.pelvis is None:
            self.obs_hist.reset()  # no observation this step: a history run starts its past frames afresh (training never has a gap)
            return None, info
        pos, R = self.pelvis_now(now)
        if self.face_fk is not None:
            self._record_step(now, q, pos, R, gravity_b, dq=dq, ang_vel_b=ang_vel_b, tau=tau)
        sw = self.swing
        if self.cfg.racket_z_offset:  # the observation sees the target higher: the sagging arm then ends at the true one
            sw = SimpleNamespace(station=sw.station, tp=sw.tp + np.array([0.0, 0.0, self.cfg.racket_z_offset]), tv=sw.tv, tn=sw.tn,
                                 time_to_strike=sw.time_to_strike)
        ahead = ref_lookahead(self.lib, self.swing, self.lookahead, self.jmap.default, self.lookahead_terms) if self.lookahead else None
        obs = build_obs(ang_vel_b, np.asarray(q) - self.jmap.default, dq, self.last_action, gravity_b, forward_xy(R), pos, sw,
                        with_normal=self.with_normal, ahead=ahead)
        obs = self.obs_hist(obs)  # one call per control step (a history run: push this frame; else unchanged)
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
