# Obstacle walking, measured 2026-12-29

tripod_brain.npz = fine-tuned Walk brain (Fast 9 min, then Rough 9 min). Same format and meta as before.
Scene: clutter.py (things), course.py (test course, 8 s of full-forward, 8 tries each). early/ = real first tries of a fresh obstacle run (lesson Climb, decisions in the file name).
Film them with course.put(robot, things).

## Before (old walk)
flat            0.96 m in 8 s, 0/8 falls
cable 8 mm      0.53 m in 8 s, 0/8 falls
cable 12 mm     0.38 m in 8 s, 0/8 falls
rug edge 8 mm   0.46 m in 8 s, 0/8 falls
step 15 mm      0.21 m in 8 s, 4/8 falls
step 20 mm      0.11 m in 8 s, 7/8 falls
clutter 0       0.96 m in 8 s, 0/8 falls
clutter 1       0.94 m in 8 s, 0/8 falls
clutter 2       0.96 m in 8 s, 0/8 falls

## After (new tripod_brain.npz)
flat            1.38 m in 8 s, 0/8 falls
cable 8 mm      1.23 m in 8 s, 0/8 falls
cable 12 mm     0.37 m in 8 s, 0/8 falls
rug edge 8 mm   1.14 m in 8 s, 0/8 falls
step 15 mm      0.32 m in 8 s, 0/8 falls
step 20 mm      0.25 m in 8 s, 2/8 falls
clutter 0       1.38 m in 8 s, 0/8 falls
clutter 1       1.31 m in 8 s, 0/8 falls
clutter 2       1.35 m in 8 s, 0/8 falls

## judge.py, new brain
stand     ask [0. 0. 0.] got [ 0. -0.  0.] up 1.00 lift_mm [0 0 0] steps/4s [0, 0, 0] air% [0 0 0] slip [0. 0. 0.] rmsT 0.36 over% 0 sat% 0.0
fwd       ask [0.35 0.   0.  ] got [ 0.19  0.   -0.04] up 0.98 lift_mm [32 19 33] steps/4s [9, 9, 9] air% [47 23 43] slip [0.05 0.2  0.07] rmsT 2.35 over% 63 sat% 22.4
half      ask [0.18 0.   0.  ] got [ 0.09 -0.01 -0.01] up 0.98 lift_mm [44 27 26] steps/4s [9, 8, 9] air% [54 27 36] slip [0.05 0.13 0.06] rmsT 2.24 over% 58 sat% 22.5
back      ask [-0.35  0.    0.  ] got [-0.26 -0.02 -0.01] up 0.97 lift_mm [56 48 22] steps/4s [9, 9, 9] air% [52 41 40] slip [0.06 0.06 0.08] rmsT 2.43 over% 66 sat% 22.3
left      ask [0.  0.2 0. ] got [-0.03  0.17 -0.08] up 0.98 lift_mm [37 30 37] steps/4s [9, 9, 9] air% [46 31 44] slip [0.08 0.15 0.08] rmsT 2.29 over% 68 sat% 30.7
right     ask [ 0.  -0.2  0. ] got [-0.03 -0.17  0.08] up 0.98 lift_mm [30 37 37] steps/4s [9, 9, 9] air% [32 46 44] slip [0.15 0.08 0.08] rmsT 2.29 over% 68 sat% 30.7
turn      ask [0. 0. 1.] got [-0.02 -0.01  0.89] up 0.97 lift_mm [54 28 32] steps/4s [9, 8, 9] air% [53 26 39] slip [0.05 0.12 0.09] rmsT 2.32 over% 65 sat% 24.8
fwd+turn  ask [0.24 0.   0.7 ] got [0.12 0.   0.48] up 0.97 lift_mm [49 19 30] steps/4s [9, 8, 9] air% [52 23 40] slip [0.05 0.18 0.05] rmsT 2.18 over% 60 sat% 24.5

## Ball pushing (tripod_ball.npz, steer.py)
A second brain on top of the walking brain, trained 29 min (about 3.6M steering decisions, 5 per second).
It is given the ball's position and speed directly (Tripp has no camera). Ball: 4 cm radius, 50 g, flat floor.
In the driving program's own simulation: ball moved 0.5 m the asked way within 20 s in 40 of 40 random starts, no falls.
In the practice simulator (256 starts): 97%, median 5.6 s, 1% falls.
early/push_*.npz = its real first tries. Film with drv_test.py's scenery (Steer loads any of them).
