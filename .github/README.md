# G1 table tennis: robot deployment (pingpong side)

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
| `scripts/deploy/` | relay, perception, and the analysis tools below |
| `configs/hardware/` | table, ball, paddle and robot parts |
| `data/` | the swing library and the planner table the policy was trained on |
| `assets/mjcf/` | the G1 model with the paddle (forward kinematics of the paddle face) |
| `calibration/` | **not in git.** Perception writes `table_frame.json` here: the table, the pelvis heading and the pivot, specific to this robot and day |

## Install on the robot

```bash
git clone https://github.com/uaimrobot/humanoid-pingpong.git ~/humanoid-pingpong
export PINGPONG_ROOT=~/humanoid-pingpong        # in every terminal; also in ~/.bashrc
```

- **Player:** RoboJuDo's `robojudo` environment plus `numba`. The first run compiles the numba kernels (about a minute).
- **Relay and perception:** Python 3.8 with numpy and PyYAML. `conda env create -f scripts/deploy/g1_perception_env.yml`, then `conda activate pingpong_perception`.
- **The policy** is in RoboJuDo: `assets/motions/g1/pingpong_play/model_16500.pt`.
- **Update:** `git pull`.

## Run (each in its own terminal, with `PINGPONG_ROOT` set)

```bash
# 1. relay (Motive streams Z-up; Motive PC 192.168.123.200, this computer 192.168.123.164)
#    its status must read `clock +0.0%`: after a restart the G1 PC's clock can run 8 % fast (the relay then warns: do not play)
python scripts/deploy/natnet_relay.py --up z

# 2. perception, robot standing at home FACING THE TABLE
python scripts/deploy/run_perception.py run --calibrate-first    # first time, or when the table may have moved
python scripts/deploy/run_perception.py run                      # later: uses calibration/table_frame.json

# 3. player (RoboJuDo folder)
python scripts/run_pingpong.py -c g1_pingpong_real --dry-run     # no torque: check the pelvis pose and the timings
python scripts/run_pingpong.py -c g1_pingpong_real --log         # the robot; the log goes to RoboJuDo/logs/pingpong/ (simulation: logs/pingpong-sim/)
```

**The heading must be within 2 degrees** (10 degrees loses half the returns). With the robot standing still at home, squarely facing the table, and BEFORE THE FIRST BALL, type `h` + Enter in perception's terminal.

**Stops:** remote **A**, **Select** or **Start**, or Ctrl-C in the player. Every stop makes the legs go limp, so the rope must be able to hold the robot. After a stop the player holds the robot until a second Ctrl-C ends the program (the motors are then released); with `--log` the record is written at the stop and again at the end.

## Testing the policy without a ball

**You as the planner** (live). The player takes swings typed in a console:
```bash
python scripts/run_pingpong.py -c g1_pingpong_real --manual --log     # RoboJuDo folder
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
python scripts/run_pingpong.py -c g1_pingpong_real --script-plans shots_1751.json --log
```

## Analysis (any computer with this repo)

```bash
python scripts/deploy/analyze_shots.py <log>.json --shots            # where a shot went wrong: ball model, timing, racket
python scripts/deploy/planner_check.py <log>.json --shots            # would a perfect racket have returned it? (needs torch)
python scripts/deploy/planner_timing.py <log>.json                   # planner compute time on this computer (needs numba)
```

## More

The full guide (simulation, the robot step by step, tolerances, stops) is `docs/g1_pingpong_deployment.md` in the RoboJuDo repo.
