"""What runs on the real robot's side of the table-tennis chain, free of any simulator or robot SDK (numpy + the planner).

    library.py        the swing library as the robot needs it: strike frames, lengths, reference strikes, the ready pose
    swing_clock.py    the strike clock: a plan -> ready hold, clip frame, time to strike; the goal terms of the observation
    observation.py    the policy's 107 inputs from robot signals + the pelvis pose + the clock
    actor.py          the trained actor (numpy MLP) and the action -> joint target map (gains, scales, default pose)
    ball_pipeline.py  one ball at a time: estimator + planner jobs on a clock, their results applied to the swing clock
    shot_detector.py  which mocap samples are an incoming ball (the simulator knows the opponent's hit; a robot does not)
    table_frame.py    OptiTrack's frame -> the table frame, from table-corner markers; a rigid body -> the pelvis pose
    mocap.py          the mocap packet (pelvis + ball samples, capture times) and its UDP receiver / sender

scripts/main/live_mujoco.py runs the whole chain in MuJoCo through these same classes, so what the robot runs is what the
live tests measure. RoboJuDo's ping-pong pipeline (humanoid_deployment/RoboJuDo, config g1_pingpong) wraps them for the
real G1 and for its own MuJoCo test.
"""
