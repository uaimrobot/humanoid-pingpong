"""Holosoma's G1 motor model: the one table every simulator in this track reads (pure python + numpy).

Used by robot_cfg.py (Isaac Lab training), the MuJoCo replay (scripts/main/eval_mujoco.py) and
scripts/asset/verify_actuators.py, which checks this table against holosoma's own config.

Model (holosoma `control_type="P"`): explicit PD, tau = clip(kp (q* - q) - kd dq, +-limit), recomputed every
physics step; targets arrive at the policy rate. Holosoma trains at 200 Hz physics with decimation 4 (50 Hz
policy). kp/kd come from each motor's armature at a 10 Hz natural frequency.
"""

import numpy as np

SIM_DT = 0.005  # s, holosoma's training physics step
DECIMATION = 4  # physics steps per policy step -> 50 Hz

JOINTS = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint",
    "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint",
    "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

# holosoma g1_29dof (config_values/robot.py), per joint type
_KP = {"hip_pitch": 40.179238471, "hip_roll": 99.098427777, "hip_yaw": 40.179238471, "knee": 99.098427777,
       "ankle_pitch": 28.501246196, "ankle_roll": 28.501246196, "waist_yaw": 40.179238471, "waist_roll": 28.501246196,
       "waist_pitch": 28.501246196, "shoulder_pitch": 14.250623098, "shoulder_roll": 14.250623098,
       "shoulder_yaw": 14.250623098, "elbow": 14.250623098, "wrist_roll": 14.250623098, "wrist_pitch": 16.778327481,
       "wrist_yaw": 16.778327481}
_KD = {"hip_pitch": 2.557889765, "hip_roll": 6.308801854, "hip_yaw": 2.557889765, "knee": 6.308801854,
       "ankle_pitch": 1.814445687, "ankle_roll": 1.814445687, "waist_yaw": 2.557889765, "waist_roll": 1.814445687,
       "waist_pitch": 1.814445687, "shoulder_pitch": 0.907222843, "shoulder_roll": 0.907222843,
       "shoulder_yaw": 0.907222843, "elbow": 0.907222843, "wrist_roll": 0.907222843, "wrist_pitch": 1.068141502,
       "wrist_yaw": 1.068141502}
# reflected rotor inertia = holosoma's `dof_armature_list` (and its MuJoCo model)
_ARM = {"hip_pitch": 0.01017752004, "hip_roll": 0.025101925, "hip_yaw": 0.01017752004, "knee": 0.025101925,
        "ankle_pitch": 0.00721945, "ankle_roll": 0.00721945, "waist_yaw": 0.01017752004, "waist_roll": 0.00721945,
        "waist_pitch": 0.00721945, "shoulder_pitch": 0.003609725, "shoulder_roll": 0.003609725,
        "shoulder_yaw": 0.003609725, "elbow": 0.003609725, "wrist_roll": 0.003609725, "wrist_pitch": 0.00425,
        "wrist_yaw": 0.00425}
# Torque limits (N m) as RoboJuDo's deploy loop clips them (`_HOLOSOMA_TORQUE_LIMITS`, = the MJCF ctrlrange).
# ONE DIFFERENCE from holosoma's training list (`dof_effort_limit_list`): hip roll is 139 there, 88 here. We
# follow deployment so that a policy never relies on torque the deploy loop removes. Hip roll peaks at
# 0.5 N m in the standing replays, and the arm joints (the ones this track is about) agree in both lists.
_TAU = {"hip_pitch": 88, "hip_roll": 88, "hip_yaw": 88, "knee": 139, "ankle_pitch": 50, "ankle_roll": 50,
        "waist_yaw": 88, "waist_roll": 50, "waist_pitch": 50, "shoulder_pitch": 25, "shoulder_roll": 25,
        "shoulder_yaw": 25, "elbow": 25, "wrist_roll": 25, "wrist_pitch": 5, "wrist_yaw": 5}
HOLOSOMA_TRAINING_TORQUE_DIFF = {"hip_roll": 139}  # what holosoma's training list says instead (see above)


def kind(joint):
    return joint.replace("left_", "").replace("right_", "").replace("_joint", "")


KP = np.array([_KP[kind(j)] for j in JOINTS])
KD = np.array([_KD[kind(j)] for j in JOINTS])
ARMATURE = np.array([_ARM[kind(j)] for j in JOINTS])
TORQUE_LIMIT = np.array([_TAU[kind(j)] for j in JOINTS], float)

# holosoma's default standing pose (scene keyframe "default_stand"): the pose the policy's actions are relative to
DEFAULT = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
                    0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])

# Joint friction. Holosoma's Isaac training uses 0.0 (`dof_joint_friction_list`), but its MuJoCo model, which
# RoboJuDo deploys, has frictionloss 0.1 N m on every joint. A constant-magnitude (Coulomb) torque opposing
# motion: Isaac static = dynamic = this value, viscous 0.
FRICTION_NOMINAL = 0.1  # N m, the deployment model
# Randomization range per joint and env. It spans holosoma's training value (0) up to twice the deployment
# value. An ASSUMPTION: the real G1's joint friction is unmeasured, and the real-robot replay (step 4) decides.
FRICTION_RANGE = (0.0, 0.2)
# The sticking torque measured on the real G1, hanging, at near-zero speed (2026-11-04, RoboJuDo scripts/measure_motor_delay.py: kp x step x
# the share of the step it fell short of the gravity-loaded simulation, or the torque held without moving). N m. Lower bounds where the joint
# never moved (ankle pitch, hip roll, right hip yaw); assumed where it was not measured (left hip yaw, shoulder yaw); wrists left out. In
# motion the robot's legs match 25-50 % of this (replay of the 2026-11-04 20:03 plans): robustness.joint_friction_share is that share.
FRICTION_MEASURED = {"left_hip_pitch_joint": 3.0, "right_hip_pitch_joint": 2.6, "left_hip_roll_joint": 6.5, "right_hip_roll_joint": 14.0,
                     "left_hip_yaw_joint": 2.5, "right_hip_yaw_joint": 5.0, "left_knee_joint": 5.4, "right_knee_joint": 5.0,
                     "left_ankle_pitch_joint": 9.5, "right_ankle_pitch_joint": 7.7, "left_ankle_roll_joint": 4.0, "right_ankle_roll_joint": 3.5,
                     "waist_yaw_joint": 0.7, "waist_roll_joint": 0.7, "waist_pitch_joint": 0.7, "left_shoulder_pitch_joint": 0.1,
                     "right_shoulder_pitch_joint": 0.15, "left_shoulder_roll_joint": 0.1, "right_shoulder_roll_joint": 0.25,
                     "left_shoulder_yaw_joint": 0.2, "right_shoulder_yaw_joint": 0.2, "left_elbow_joint": 0.5, "right_elbow_joint": 0.6}


def per_joint(values, joints=JOINTS):
    """{joint name: float} for Isaac Lab actuator configs."""
    return {j: float(v) for j, v in zip(joints, values)}
