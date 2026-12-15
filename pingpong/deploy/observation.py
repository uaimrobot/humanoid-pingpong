"""The actor's observation (pingpong/envs/hitter_env_cfg.py PolicyCfg, in its order), rebuilt from robot signals:

    pelvis angular velocity (pelvis frame) 3 | joint angles - default 29 | joint velocities 29 | last action 29 |
    gravity direction (pelvis frame) 3 | pelvis forward (table xy) 2 | station - pelvis (table xy) 2 |
    racket target - pelvis (table) 3 | racket target velocity 3 | time to strike 1 | racket face normal 3   = 107
  + (runs trained with command.ref_lookahead_steps, version-1) the reference look-ahead: the swing library's joint angles minus
    the default pose at each of those steps ahead, K x 29 (e.g. K = 4 -> 223). From the swing clock and the library, exactly as
    the training's HitterMotionCommand.ref_lookahead_joint_pos; no noise.
  + (runs trained with observation_history, 2026-12-11) past frames: each listed term's block holds its last L frames, oldest
    first, the current one last (Isaac Lab's history_length: one push per policy step, the buffer filled with the first frame after
    a reset; each frame's noise drawn once, when it was observed). ObsHistory turns the one-frame observation into that layout.

On the robot the first five come from the G1 (IMU, encoders, the policy itself) and the pelvis pose from OptiTrack, in the
table frame. The gravity direction and the forward direction are separate inputs because they have separate sources there
(IMU orientation: roll and pitch are right, its yaw drifts; OptiTrack: the heading); in a simulator both come from one pose.
"""

from __future__ import annotations

from collections import deque

import numpy as np

OBS_DIM = 107
# the training's observation noise (uniform half widths), in this order; 0 = none
NOISE = [(3, 0.2), (29, 0.01), (29, 0.5), (29, 0.0), (3, 0.05), (2, 0.02), (2, 0.01), (3, 0.01), (3, 0.05), (1, 0.0), (3, 0.02)]
TERMS = ["base_ang_vel", "joint_pos", "joint_vel", "actions", "projected_gravity", "base_forward_xy", "base_target_delta_xy",
         "racket_target_rel_base", "racket_target_vel_w", "time_to_strike", "racket_target_normal"]


def gravity_in_pelvis(R):
    """Gravity's direction in the pelvis frame from the pelvis rotation (world <- pelvis)."""
    return R.T @ np.array([0.0, 0.0, -1.0])


def forward_xy(R):
    """The pelvis x axis in the table plane, normalized."""
    return R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-6)


def build_obs(ang_vel_b, q_rel, dq, last_action, gravity_b, fwd_xy, pelvis_pos, clock, with_normal=True, ahead=None):
    """The 107 (with_normal) or 104 values, + the reference look-ahead `ahead` (ref_lookahead()) for look-ahead runs. q_rel / dq /
    last_action in the policy's joint order; pelvis_pos in the table frame."""
    o = np.concatenate([ang_vel_b, q_rel, dq, last_action, gravity_b, fwd_xy, clock.station - pelvis_pos[:2], clock.tp - pelvis_pos,
                        clock.tv, [clock.time_to_strike]])
    o = np.concatenate([o, clock.tn]) if with_normal else o
    return o if ahead is None else np.concatenate([o, ahead])


LOOKAHEAD_TERMS = ("joint_pos", "joint_vel", "pelvis")  # the order in the observation (training: stages._apply_ref_lookahead)


def lookahead_size(steps, terms=("joint_pos",), n_joints=29):
    return len(steps) * sum({"joint_pos": n_joints, "joint_vel": n_joints, "pelvis": 4}[t] for t in terms)


def ref_lookahead(lib, clock, steps, default, terms=("joint_pos",)):
    """The reference look-ahead (training: HitterMotionCommand.ref_lookahead_*), from the swing clock and the library, at each of
    `steps` policy steps ahead: the library frame is t + max(k - hold, 0), clamped to the swing's last frame (the reference stands
    still while a ready hold lasts; in WAIT the hold is pinned, so it shows the current swing's ready pose). Terms, in this order:
      joint_pos  joint angles minus the (nominal) default pose, K x joints
      joint_vel  joint velocities, 0 for a step still inside the hold, K x joints
      pelvis     the reference pelvis there relative to the current frame's, in its heading frame: forward, left, up, turn, K x 4
    lib: SwingLibrary; clock: SwingClock (clip, t = library frame, hold); default: the default pose, policy order."""
    k = np.asarray(steps, dtype=np.int64)
    ahead = np.maximum(k - int(clock.hold), 0)
    t0 = int(clock.t)
    idx = np.minimum(t0 + ahead, int(lib.seg_end[clock.clip]) - 1)
    out = []
    for term in terms:
        if term == "joint_pos":
            out.append((lib.joint_pos[idx] - default).reshape(-1))
        elif term == "joint_vel":
            out.append((lib.joint_vel[idx] * (ahead > 0)[:, None]).reshape(-1))
        elif term == "pelvis":
            d = lib.pelvis_pos[idx] - lib.pelvis_pos[t0]
            c, s = np.cos(lib.pelvis_yaw[t0]), np.sin(lib.pelvis_yaw[t0])
            dyaw = np.remainder(lib.pelvis_yaw[idx] - lib.pelvis_yaw[t0] + np.pi, 2 * np.pi) - np.pi
            out.append(np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2], dyaw], -1).reshape(-1))
        else:
            raise ValueError(f"look-ahead term {term!r}: one of {LOOKAHEAD_TERMS}")
    return np.concatenate(out)


def layout(obs_dim, steps, n_joints=29, terms=("joint_pos",), history=(0, ())):
    """An actor's input size against its run's ref_lookahead_steps / _terms and observation history (history_setting()) ->
    with_normal. Raises if they do not fit together (an actor from another run, a look-ahead or history run without its setting):
    the robot must never feed a policy a layout it was not trained on."""
    if steps and [t for t in LOOKAHEAD_TERMS if t in terms] != list(terms):
        raise ValueError(f"look-ahead terms {list(terms)}: a subset of {list(LOOKAHEAD_TERMS)}, in that order")
    check_history(*history)
    extra = (lookahead_size(steps, terms, n_joints) if steps else 0) + history_size(*history)
    base = obs_dim - extra
    if base not in (104, 107):
        raise ValueError(f"actor with {obs_dim} inputs, run's ref_lookahead_steps {list(steps)} / terms {list(terms)}, observation "
                         f"history {history[0]} x {list(history[1])}: expected {104 + extra} or {107 + extra}")
    return base == 107


def history_setting(training_yaml: dict):
    """A run's observation history (params/training.yaml: tree.observation_history) -> (length, terms); (0, ()) = none (every run
    before 2026-12-11)."""
    h = (training_yaml.get("tree") or training_yaml).get("observation_history") or {}
    length, terms = int(h.get("length") or 0), tuple(h.get("terms") or ())
    check_history(length, terms)
    return (length, terms) if length else (0, ())


def check_history(length, terms):
    """length 0 = none (no terms); else >= 2 frames and a non-empty subset of TERMS, in their order (stages.apply_tree's rule)."""
    if not length:
        if terms:
            raise ValueError(f"observation_history: terms {list(terms)} with length 0")
        return
    if length < 2 or not terms or len(set(terms)) != len(terms) or [t for t in TERMS if t in terms] != list(terms):
        raise ValueError(f"observation_history: length {length} (>= 2), terms {list(terms)}: a non-empty subset of {TERMS}, in that order")


def history_size(length, terms):
    """The inputs the history adds to the one-frame observation."""
    size = {name: n for name, (n, _) in zip(TERMS, NOISE)}
    return (length - 1) * sum(size[t] for t in terms) if length else 0


class ObsHistory:
    """The one-frame observation (build_obs, after any per-frame noise) -> the history layout of a run trained with
    observation_history (Isaac Lab's ObservationTermCfg.history_length): each listed term's block = its last `length` frames,
    oldest first, the current frame last; the other terms and the look-ahead tail as they are. `push` = a new policy step (as Isaac
    pushes once per env step); push=False replaces the current frame (a re-observation within the same step, e.g. after a re-plan).
    After reset() the next frame fills every slot (Isaac's first push after a reset). length 0 = none: returns the frame unchanged."""

    def __init__(self, length=0, terms=(), with_normal=True):
        check_history(length, terms)
        self.length, self.terms = int(length), tuple(terms)
        self.base = 107 if with_normal else 104
        self.slices, i = [], 0
        for name, (n, _) in zip(TERMS, NOISE):
            if i + n > self.base:
                break
            self.slices.append((name, slice(i, i + n)))
            i += n
        self.reset()

    def reset(self):
        self.buf = {t: deque(maxlen=self.length) for t in self.terms} if self.length else {}

    def __call__(self, o, push=True):
        if not self.length:
            return o
        o = np.asarray(o, dtype=float)
        parts = []
        for name, sl in self.slices:
            if name in self.buf:
                b, v = self.buf[name], o[sl].copy()
                if not b:
                    b.extend(v.copy() for _ in range(self.length))
                elif push:
                    b.append(v)
                else:
                    b[-1] = v
                parts.append(np.concatenate(list(b)))
            else:
                parts.append(o[sl])
        parts.append(o[self.base:])
        return np.concatenate(parts)


def noise(obs_dim):
    """The training's observation noise half widths for a ONE-FRAME observation of this size (the look-ahead has none; a history run:
    pass the size without the history, the noise goes on each frame before ObsHistory)."""
    n = np.concatenate([np.full(k, v) for k, v in NOISE])
    return np.concatenate([n, np.zeros(max(obs_dim - len(n), 0))])[:obs_dim]


def split(obs):
    """{term: values} of an observation (for logs and checks)."""
    out, i = {}, 0
    for name, (n, _) in zip(TERMS, NOISE):
        out[name] = obs[i:i + n]
        i += n
    return out
