# Tripod robot model (three legs, two arms)
- `robot/scene.xml`: robot plus floor for MuJoCo. Load this one. `robot/tripod.xml` is the robot alone.
- `tripod.sc`: editable SolidCraft design. `tripod.step`: same shape for any CAD program.
- `urdf/`: SolidCraft's own URDF export. Its base is fixed to the world; use `robot/` for walking.
- `previous-two-legs-in-front.zip`: the earlier layout.
- `source/`: scripts that built and tested it (build.py, exp.py, sim.py, test.py, gait.py) and gait.npy.

Look at it on Windows: `pip install mujoco`, then `python -m mujoco.viewer --mjcf=robot/scene.xml`

## Facts
1.63 kg, about 33 cm tall with antenna. +x is forward. 13 joints, 13 motors, qpos = 7 (free base) + 13.
Layout: one leg in front (F), two behind (BL at +112 deg, BR at -112 deg from +x). Face and arms look toward +x.
Control = target angle in radians; all zeros = the standing pose ("home" keyframe).
Joint and actuator order: BL, BR, F (each hip_yaw, hip_pitch, knee), then L_shoulder, L_elbow, R_shoulder, R_elbow.
Foot geoms: foot_BL, foot_BR, foot_F. Balance point is 5.9 cm in front of the line joining the back feet.

| Joint | Range (deg) | Positive direction |
|---|---|---|
| BL/BR/F_hip_yaw | -25..25 | counter-clockwise seen from above |
| BL/BR/F_hip_pitch | -50..35 | leg up |
| BL/BR/F_knee | -45..60 | foot outward |
| L/R_shoulder | -60..190 | arm forward and up |
| L/R_elbow | -3..115 | hand away from the body |

Motor: Feetech STS3215, 12 V: 2.94 N m stall (30 kg cm), 0.98 N m rated (10 kg cm), 45 rpm no load.
Estimates, not measured: kp 20, damping 0.6, friction 0.05, armature 0.028, part masses (solid PLA), battery 100 g, electronics 60 g.

## Not done
No screw holes, wiring paths or split lines for printing. It is a simulation model, not print-ready.
