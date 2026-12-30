# Tripp

A small, friendly robot with three legs and two arms, built and trained in simulation.
It walks, gets up after a fall, does the Chicken Dance, pushes a ball, and explores a room
and a toy town on its own.

![Tripp](robot/tripod-wave-and-walk.gif)

This project was built with AI help.

## Try it (Windows)

1. On this page choose **Code > Download ZIP**, then extract it.
2. Open the `run` folder and double-click one of:
   - `Drive the robot.bat`: drive with the keyboard (W A S D; B dances, K knocks Tripp over)
   - `Let Tripp explore.bat`: Tripp chooses what to do in a room
   - `Let Tripp explore town.bat`: Tripp walks around a toy town

The first start downloads the simulator and takes a few minutes. More keys and notes are in
[run/README.txt](run/README.txt).

## Train it yourself

See [the training guide](docs/TRAINING.md). An ordinary 4-core processor is enough.

## What is in here

| Folder | Contents |
|---|---|
| `run/` | The Windows programs and the trained brains they use |
| `training/` | Lessons, trainer, saved training state and early tries |
| `robot/` | The robot design: MuJoCo model, URDF, STEP and SolidCraft files |
| `dance/` | The Chicken Dance as a list of moves |
| `media/` | Videos and pictures |
| `films/` | One-off scripts that recorded the videos |
| `history/` | The first Colab training run and the earlier leg layout |

## Limits

- Simulation only. The model is not ready to 3D print (no screw holes, wiring paths or split lines).
- It walks at about half of the speed it is asked for.
- It clears 8 mm cables and rug edges, but not 12 mm cables or 15 mm steps.
- The walking motors are often above their rated torque, which matters for a real build.
- Ball position is given to it by the simulator; it has no camera.
- Choosing where to go and obeying traffic lights are programmed rules, not learned.

## Credits and licences

The robot dog in the driving program comes from MuJoCo Playground (Apache 2.0) and
MuJoCo Menagerie (Unitree Go1, BSD 3-Clause); see [LICENSES.txt](LICENSES.txt).
The Chicken Dance reference is Wurstfest's
[How to Chicken Dance](https://www.youtube.com/watch?v=PtpofI1dqH0). No music or video from it is included.
