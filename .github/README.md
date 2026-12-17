# G1 table tennis: robot deployment (pingpong side)

> **Branch `version-1`** (2026-12-06): the deployment files of version-1, the full retrain. Its robot candidate (2026-12-07) is a
> **fine-tune of the stage-5 policy** (s5C-11 @29499, RoboJuDo `assets/motions/g1/pingpong_play_v1_s5_crouch/model_29499.pt`): the
> longest self-rallies in simulation so far, and it never reached the player's 40 degree tilt stop (peak max 32 degrees over
> 3 x 128 balls, about 2 degrees more than its fallback: watch the tilt). Its fallback is the stage-5 "rally" policy it was trained
> from (s5R-11 @26500, `pingpong_play_v1_s5/model_26500.pt`); before that, the pelvis-tilt policy (`pingpong_play_v1_tilt/model_24499.pt`).
> **Neither has been tried on the real robot yet.** RoboJuDo's default policy is still fix8, so every player command below
> takes `--checkpoint $CK`. Branch `main` is version-0 (fix8); keep its checkout as the fallback. Version-0's swing library and
> tables are here too, so fix8 also runs from this checkout (without `--checkpoint`), with the paddle size from its spec
> (blade centre 212 mm from the mount instead of 218 mm).
> **Re-plane is on by default on this branch** (`RuntimeConfig.replane_max` = 0.10 m). When a late re-plan finds no valid crossing
> at the committed strike plane, the planner may move the plane and the station forward or back by up to 0.10 m. In simulated
> self-rallies it cut stale-plan balls from 4–6 % to 1–2 % and gave +1.5 returns per rally, with no cost on launcher balls.
> Untested on the robot: the player's `--replane-max 0` turns it off.
> **The inside-step preference is on by default too** (`RuntimeConfig.inside_step_pref` = 0.3 m). A plan that needs a sideways step of
> more than 0.3 m toward the body (a forehand stepping left) is used only when no other stroke at any forward or back step needs less;
> usually a backhand push or drive with a forward step instead. In simulated self-rallies those forehands returned 30–56 %, and the
> preference gave +2.4 returns per rally on top of re-plane. Untested on the robot: the player's `--inside-step-pref 0` turns it off.

The Unitree G1 plays table tennis with a policy trained in simulation. A run is three programs that talk over UDP:

```
Motive (OptiTrack PC)
   | NatNet, unicast
   v
natnet_relay.py   --UDP 7770, raw frames-->   run_perception.py   --UDP 7780, table frame-->   run_pingpong.py (RoboJuDo)  --> G1
```

- **natnet_relay.py** reads Motive and forwards the markers and rigid bodies.
- **run_perception.py** finds the pelvis pose, the table and the ball's flight, all in the table frame.
- **run_pingpong.py** is the player. It lives in **RoboJuDo**, not here: it estimates the ball, plans the swing, runs the policy and sends the joint targets. It imports this repo's `pingpong/` package, so `PINGPONG_ROOT` has to point here.

This repo holds only what the robot needs. Training, simulation and evaluation code are not in it.

## Layout

| Path | What |
|---|---|
| `pingpong/deploy/` | the player's runtime, swing clock, ball pipeline, perception, mocap, calibration, manual planner (`manual_plans.py`), shadow swings (`script_plans.py`) |
| `pingpong/planner/`, `pingpong/ball/`, `pingpong/robot/` | ball estimator and planner, ball physics, motor model |
| `scripts/deploy/` | relay, perception, both for two robots on the Motive PC (`run_motive_pc.py`), and the analysis tools below |
| `configs/hardware/` | table, ball, paddle and robot parts |
| `data/` | the swing libraries and planner tables the policies were trained on: version-1 `swings_v1.npz` + `targets_v1_aim_mixspin_mixe_r.npz` (+ `targets_v1_s5_rally.npz`, `targets_v1_s5_land.npz`, and `aim_calib/aim_mlp_s5L_31000.json`: model_31000's learned aim correction, `--aim-correction`); fix8 `swings_mix.npz` + `targets_mixfix_aim_mixspin*.npz` |
| `assets/mjcf/` | the G1 model with the paddle (forward kinematics of the paddle face) |
| `calibration/` | **not in git.** Perception writes `table_frame.json` here: the table, the pelvis heading and the pivot, specific to this robot and day |

## Install on the robot

```bash
git clone -b version-1 https://github.com/uaimrobot/humanoid-pingpong.git ~/humanoid-pingpong-v1   # next to version-0's checkout
mkdir -p ~/humanoid-pingpong-v1/calibration && cp ~/humanoid-pingpong/calibration/table_frame.json ~/humanoid-pingpong-v1/calibration/   # or calibrate again (--calibrate-first)
export PINGPONG_ROOT=~/humanoid-pingpong-v1     # in every terminal (relay, perception, player); back to ~/humanoid-pingpong for fix8
CK=assets/motions/g1/pingpong_play_v1_s5_crouch/model_29499.pt   # in the player's terminal (RoboJuDo folder); fallback: pingpong_play_v1_s5/model_26500.pt
```

- **Player:** RoboJuDo's `robojudo` environment plus `numba`. The first run compiles the numba kernels (about a minute).
- **Relay and perception:** Python 3.8 with numpy and PyYAML. `conda env create -f scripts/deploy/g1_perception_env.yml`, then `conda activate pingpong_perception`.
- **The policy** is in RoboJuDo: version-1 `assets/motions/g1/pingpong_play_v1_s5_crouch/model_29499.pt` (`--checkpoint $CK`; fallback `pingpong_play_v1_s5/model_26500.pt`, then `pingpong_play_v1_tilt/model_24499.pt`); the default without `--checkpoint` is fix8, `assets/motions/g1/pingpong_play_fix8/model_16000.pt`. A version-1 policy needs this branch: with version-0's checkout it cannot load.
- **Update:** `git pull` (in `~/humanoid-pingpong-v1`).

## Run (each in its own terminal, with `PINGPONG_ROOT` set)

```bash
# 1. relay (Motive streams Z-up; Motive PC 192.168.123.200, this computer 192.168.123.164)
#    its status must read `clock +0.0%`: after a restart the G1 PC's clock can run 8 % fast (the relay then warns: do not play)
python scripts/deploy/natnet_relay.py --up z

# 2. perception, robot standing at home FACING THE TABLE
python scripts/deploy/run_perception.py run --calibrate-first    # first time, or when the table may have moved
python scripts/deploy/run_perception.py run                      # later: uses calibration/table_frame.json

# 3. player (RoboJuDo folder)
python scripts/run_pingpong.py -c g1_pingpong_real --checkpoint $CK --dry-run     # no torque: check the pelvis pose and the timings
python scripts/run_pingpong.py -c g1_pingpong_real --checkpoint $CK --log         # the robot; the log goes to RoboJuDo/logs/pingpong/ (simulation: logs/pingpong-sim/)
```

**The heading must be within 2 degrees** (10 degrees loses half the returns). With the robot standing still at home, squarely facing the table, and BEFORE THE FIRST BALL, type `h` + Enter in perception's terminal.

**Stops:** remote **A**, **Select** or **Start**, or Ctrl-C in the player. Every stop makes the legs go limp, so the rope must be able to hold the robot. After a stop the player holds the robot until a second Ctrl-C ends the program (the motors are then released); with `--log` the record is written at the stop and again at the end.

## Two robots, one Motive PC (2026-12-15; tested with a simulated Motive only)

For a rally between two robots, the Motive PC runs **one program** in place of both robots' relay and perception. Each robot runs only its player.

```
Motive --> run_motive_pc.py (the Motive PC) --UDP 7780--> robot 1: run_pingpong.py --> G1
                                            --UDP 7780--> robot 2: run_pingpong.py --> G1
```

Each robot gets its own stream in its own table frame (origin at its end, x toward the opponent), so a ball counts as incoming only for
the robot that has to return it. The planner, the policy and the torso -> pelvis step stay on the robot: that step needs the robot's own
waist angles at the moment of the frame.

**Network: never both robots on one switch.** Both G1s leave the factory with the same addresses (192.168.123.161 and .164), and motor
commands travel on that network: on a shared switch one robot's commands could reach the other. Give each robot its own network port on
the Motive PC (a USB-Ethernet adapter each is enough) and do not bridge the ports in Windows. With the PC at 192.168.123.200 on robot 1's
port and 192.168.123.201 on robot 2's, both robots keep their address: set `player: 192.168.123.164:7780` for both, and `source` to the
PC's address on that robot's port. This is not tried on Windows yet: check it as in step 5.

**In Motive:** rigid bodies `humanoid_1`, `humanoid_2` (stickers on the torso) and `table` (one sticker on each of the table's four corners).
No stickers on the pelvis. The names, addresses and calibration files are in `configs/hardware/two_robots.yaml`.

**Install on the Motive PC** (Windows; no WSL, no ROS): Git, Python 3.12, then in a terminal (`git pull` in that folder updates it)

```
git clone -b version-1 https://github.com/uaimrobot/humanoid-pingpong.git
cd humanoid-pingpong
py -3.12 -m pip install numpy pyyaml mujoco        # mujoco: for the 3D window only
```

**On the Motive PC** (write `py -3.12` for `python` on Windows):

```bash
python scripts/deploy/run_motive_pc.py check        # 1. the frame rate and every rigid body by name; sends nothing
python scripts/deploy/run_motive_pc.py calibrate    # 2. both robots at home, still, upright, facing the table (--robot robot_1: one robot)
#                                                        3. toes on the line, once per robot: see below
python scripts/deploy/run_motive_pc.py run --view   # 4. send to the robots (--robot robot_1: one robot; --view: also to the window below)
python scripts/deploy/mujoco_viewer.py --toes 0.40  #    in a second terminal: the 3D window, to see that everything is where it really is
```

**Seeing it.** `mujoco_viewer.py` draws the table, its stickers (green), each robot's zero point on the floor, the robot with its torso_link and
pelvis axes, and the ball; `--toes 0.40` draws the tape line, `--look 1` starts close to robot 1. The pelvis and the legs need the robot's
own joint angles: its player sends them back while the window is open, so start it on the robot without torque (`--dry-run --pose-body torso`).
The same works while it plays: every control step the player sends its joint angles (1 kB, 0.02 ms, it never waits for the PC), and the window
shows the robot's real motion, swings included, with the ball. A purple disc is the planned hit: where the planner wants the paddle, turned as
it should be. It moves with the re-plans and stays 1.5 s after the hit with how close the paddle came (no better than the calibration).
It only shows: closing or opening the window changes nothing for the robot.

**The ball.** The cameras see other stickers of it in every frame, so its raw centre jumps by some mm (faint grey dots). The window draws it steadied
(orange): in flight by a filter that knows gravity, drag and the bounce, otherwise by averaging. The robot gets the raw centres on purpose: its own
estimator fits the whole flight through them. A frame counts when it shows at least 2 stickers (`ball_min_stickers: 3` in `two_robots.yaml`,
beside `ball:`, for more). To see how good the ball is, lay it on the table: the corner says `4.2 stickers, raw jitter 6.1 mm (lying still)`. More
stickers, spread evenly, help most when it is under 3 or blinks.

Compare the numbers in the corner with a tape measure, the robot standing on the floor:

| In the window | Right when |
|---|---|
| toes to table edge | what the tape measure says, within about 1 cm, left and right |
| soles above floor | within about 10 mm of 0 |
| tilt, Motive vs IMU | below about 2 degrees |
| pelvis heading | the toes equally far from the table: within about 2 degrees of 0 |

With the rough mount after step 2 they may be several centimetres and degrees off. After step 3 they should agree; check with the toes at
another distance than the one calibrated with.

**3. Toes on the line** (once per robot, again whenever its torso stickers or its rigid body in Motive change). Motive sees the stickers, not
the robot's skeleton, so after step 2 the program only knows roughly how the torso sits behind them and says `ROUGH ... do NOT play with it`.
The robot's own joint angles give the rest while its feet are in a known place:

- Put a straight tape line on the floor, **parallel to the table's near edge**, about 0.40 m from it: measure from straight below the edge at
  both ends of the line, the two must be equal. The distance itself need not be exact.
- **The rope must carry the robot before the player starts: it goes limp, also with `--dry-run`** (the start switches Unitree's own standing off).
- Place the robot anywhere along the line, facing the table: **both toe tips touching the line**, both soles flat, feet about straight and
  25-30 cm apart. It can hang in the gantry with limp legs as long as both soles lie flat. The direction comes only from the toes: one toe 5 mm
  off is more than 1 degree. Easiest: lay a straight board along the line and push both toes against it.
- With `run` (or `run --view`) going on the Motive PC, record 30 s **on the robot** (no torque). Stand clear for the first 10 s (direction and
  height come from this part), then turn its torso slowly by hand, about 30 degrees to the left and to the right. From this the program finds
  where the robot stands (its distance from the table, and how far left or right: the stickers go round the waist). Let someone hold the hips:
  limp feet that slide a centimetre or two do no harm to the place, but the timing can only be measured when they stay:
  ```bash
  python scripts/run_pingpong.py -c g1_pingpong_real --checkpoint $CK --dry-run --pose-body torso --pose-record toes_1.json --max-seconds 30
  ```
- Lift the robot, place it on the line again, record `toes_2.json`, then `toes_3.json`. More recordings make the direction better; these may be
  short ones (10 s, standing still, no turning). Copy the three files from
  `RoboJuDo/logs/pingpong/` on the robot to this folder. On the Motive PC, stop `run` and:
  ```bash
  python scripts/deploy/torso_calibration.py toes_1.json toes_2.json toes_3.json --toes 0.40 --frame calibration/robot_1.json --write
  ```
  Without `--write` it only reports. It says where the robot stood in each recording (compare: a few centimetres off means that something is
  wrong), refuses a lifted foot or a distance more than 15 cm from `--toes`, says when the recordings do not agree, and prints the
  `torso_q_age` for `--torso-q-age-ms`. `the torso was turned too little`: record again, turning it further. Do not run `calibrate` between the
  recordings and this command. To check it, start `run` again, record the robot on the line once more and run the command with that one
  recording and without `--write`: what is left should be about 1 degree and 1 cm.

Expect a heading error of about 1 degree (2-3 in a bad case): a toe 3 mm off the line or a leg encoder 0.3 degrees off is that much.
Later `calibrate`s (the table moved) keep this result; `calibrate --recalibrate-torso` drops it. With a pelvis rigid body
(`pelvis: pelvis_1` in the yaml) the older way still works: `docs/deployment.md` in the research folder.

4. `run` refuses to start if the two calibrations are not of the same table. Every 2 s it prints a line per robot: its body tracked, where
   it is, the balls that came at it, and `table MOVED` when the table has moved (then stop and calibrate).
5. **Before any torque**, start both players with `--dry-run` and move one robot by hand. Only that robot's line and only that player's
   pose may change. If the other one changes, the addresses or the rigid body names are swapped.

**Recording a run.** `run --record` (with or without `--view`) saves every run in one file, `recordings/run_<date>_<time>.ppr` on the Motive PC:
every sticker Motive saw, what each robot was sent, its joint angles and planned hits and, after it has stopped, the robot's own log.

- Start the player with `--log`. A file begins by itself when the player starts (with the 10 s before) and is finished when its log has come.
- After a stop, press Ctrl+C once more on the robot: the motors are released, then the log goes over (it also stays on the robot, in
  `RoboJuDo/logs/pingpong/`). Leave `run` going until it says `run_... is complete`.
- While the robot plays, the only work for it is sending its joint angles, as for the window (0.07 ms of each 20 ms step on a desktop computer).
- About 4 MB per minute. `recordings/` is not in git.

```bash
python scripts/deploy/session.py recordings/run_20261217_143012.ppr             # what is in it
python scripts/deploy/session.py recordings/run_20261217_143012.ppr --play      # watch it in the 3D window; sends nothing to a robot
python scripts/deploy/session.py recordings/run_20261217_143012.ppr --extract   # the robot's log as a file, for analyze_shots.py
python scripts/deploy/session.py recordings/run_20261217_143012.ppr --add robot_1 shots_x.json   # a log that did not come by itself
```

While it plays, type in the terminal: Enter = pause / go on, `12.5` = go to that second, `x0.25` = a quarter of the speed, `q` = end.

**On each robot**, the player only (no relay, no perception): `python scripts/run_pingpong.py -c g1_pingpong_real --checkpoint $CK --pose-body torso
--torso-q-age-ms <from the torso calibration> --log`.

## Testing the policy without a ball

**You as the planner** (live). The player takes swings typed in a console:
```bash
python scripts/run_pingpong.py -c g1_pingpong_real --checkpoint $CK --manual --log     # RoboJuDo folder
python scripts/deploy/planner_console.py                              # here, another terminal
```
```
> list                          # swings and their default targets
> fh_t100                       # forehand at its default target
> fh_t100 dz=-3cm dy=2cm        # nudged from the default
> bh_t100 step=0.2,0 in=1.2    # step 20 cm forward first; strike in 1.2 s
> replan dz=2cm                 # move the target during the swing
```
Targets outside the planner's limits are refused with the reason. After each swing the console prints how far the paddle face came from the target.

**Shadow swings** replay a recorded session's plans, with no ball:
```bash
python scripts/run_pingpong.py -c g1_pingpong_real --checkpoint $CK --script-plans shots_1751.json --log
```

## Analysis (any computer with this repo)

```bash
python scripts/deploy/analyze_shots.py <log>.json --shots            # where a shot went wrong: ball model, timing, racket
python scripts/deploy/planner_check.py <log>.json --shots            # would a perfect racket have returned it? (needs torch)
python scripts/deploy/planner_timing.py <log>.json                   # planner compute time on this computer (needs numba)
```

## More

The full guide (simulation, the robot step by step, tolerances, stops) is `docs/g1_pingpong_deployment.md` in the RoboJuDo repo.
