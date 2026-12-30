"""The room Tripp explores: walls, things to bump into, and things to play with."""

import mujoco
import numpy as np

HALF = 1.3  # The room is 2.6 m square.

# Where things are. Tripp has no camera, so it is told these by the simulator.
MAT = np.array([-0.75, 0.75])      # The dance mat.
BED = np.array([-0.8, -0.8])       # Where it rests.
CHAIR = np.array([0.75, 0.8])
MUG = np.array([0.9, -0.15])
CAR_CENTRE, CAR_RADIUS = np.array([0.35, -0.65]), 0.38

BOX = mujoco.mjtGeom.mjGEOM_BOX
BALL = mujoco.mjtGeom.mjGEOM_SPHERE
ROD = mujoco.mjtGeom.mjGEOM_CAPSULE
DRUM = mujoco.mjtGeom.mjGEOM_CYLINDER


def _fixed(world, kind, pos, size, rgb, solid=True, **more):
  """A thing that never moves. Flat decorations are not solid."""
  world.add_geom(type=kind, pos=pos, size=size, rgba=[*rgb, 1],
                 contype=int(solid), conaffinity=int(solid), **more)


def _loose(world, name, kind, pos, size, rgb, mass, friction=(0.7, 0.01, 0.003), **more):
  """A thing Tripp can knock around."""
  body = world.add_body(name=name, pos=pos)
  body.add_freejoint()
  body.add_geom(type=kind, size=size, rgba=[*rgb, 1], mass=mass, contype=1,
                conaffinity=1, condim=6, friction=list(friction), **more)
  return body


def furnish(spec):
  w = spec.worldbody
  wall = (0.82, 0.76, 0.66)
  for side in (-1, 1):
    _fixed(w, BOX, [side * (HALF + 0.02), 0, 0.06], [0.02, HALF + 0.04, 0.06], wall)
    _fixed(w, BOX, [0, side * (HALF + 0.02), 0.06], [HALF, 0.02, 0.06], wall)
  # Flat things on the floor.
  _fixed(w, BOX, [0.05, 0.1, 0.002], [0.45, 0.35, 0.002], (0.55, 0.2, 0.22))       # rug
  for i in range(4):
    for j in range(4):
      colour = [(0.95, 0.75, 0.2), (0.25, 0.6, 0.85), (0.85, 0.35, 0.6)][(i + j) % 3]
      _fixed(w, BOX, [MAT[0] - 0.18 + 0.12 * i, MAT[1] - 0.18 + 0.12 * j, 0.001],
             [0.058, 0.058, 0.001], colour, solid=False)
  _fixed(w, DRUM, [*BED, 0.002], [0.22, 0.002, 0], (0.3, 0.7, 0.55), solid=False)  # bed
  _fixed(w, ROD, [-0.55, -0.15, 0.004], [0.004, 0.3, 0], (0.08, 0.08, 0.1),
         quat=[0.707, 0.707, 0, 0])                                                # cable
  _fixed(w, BOX, [0.1, 0.62, 0.004], [0.3, 0.02, 0.004], (0.5, 0.35, 0.2))         # door sill
  # A chair, seen from below: four legs and a seat.
  wood = (0.55, 0.38, 0.2)
  for dx in (-0.17, 0.17):
    for dy in (-0.17, 0.17):
      _fixed(w, DRUM, [CHAIR[0] + dx, CHAIR[1] + dy, 0.2], [0.018, 0.2, 0], wood)
  w.add_geom(type=BOX, pos=[*CHAIR, 0.41], size=[0.2, 0.2, 0.012], rgba=[*wood, 0.45],
             contype=0, conaffinity=0)
  # Loose things.
  _loose(w, "ball", BALL, [0.45, 0.25, 0.045], [0.04, 0, 0], (0.9, 0.15, 0.12), 0.05,
         friction=(0.8, 0.005, 0.0006))  # As the pushing brain practised.
  _loose(w, "box", BOX, [-0.3, 0.45, 0.026], [0.025, 0.025, 0.025], (0.72, 0.55, 0.32), 0.1)
  _loose(w, "block", BOX, [-0.15, -0.6, 0.026], [0.025, 0.025, 0.025], (0.25, 0.45, 0.9), 0.1)
  mug = _loose(w, "mug", DRUM, [*MUG, 0.046], [0.032, 0.045, 0], (0.95, 0.95, 0.92), 0.15)
  mug.add_geom(type=BOX, pos=[0.042, 0, 0], size=[0.012, 0.006, 0.022],
               rgba=[0.95, 0.95, 0.92, 1], contype=0, conaffinity=0, mass=0)
  # A toy car that drives itself in circles.
  car = w.add_body(name="car", mocap=True, pos=[CAR_CENTRE[0] + CAR_RADIUS, CAR_CENTRE[1], 0.035])
  car.add_geom(type=BOX, size=[0.06, 0.035, 0.018], rgba=[0.15, 0.7, 0.3, 1],
               contype=1, conaffinity=1)
  car.add_geom(type=BOX, pos=[-0.01, 0, 0.032], size=[0.028, 0.03, 0.016],
               rgba=[0.75, 0.9, 1, 1], contype=0, conaffinity=0)
  for x in (-0.038, 0.038):
    for y in (-0.038, 0.038):
      car.add_geom(type=DRUM, pos=[x, y, -0.016], size=[0.019, 0.007, 0],
                   quat=[0.707, 0.707, 0, 0], rgba=[0.08, 0.08, 0.08, 1],
                   contype=0, conaffinity=0)
