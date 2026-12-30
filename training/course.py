"""Walks a brain straight over one kind of obstacle and reports how far it gets."""
import sys
import mujoco
import numpy as np
import clutter
from robot import Robot


def put(robot, things):
  z = robot._read(robot.path)
  m = mujoco.MjModel.from_xml_string(clutter.add(str(z["xml"]), things))
  for k, v in z.items():
    if k.startswith("model:"):
      getattr(m, k[6:])[:] = v
  m.opt.timestep = robot.meta["sim_dt"]
  robot.model, robot.data = m, mujoco.MjData(m)
  robot.reset()


def across(h, kind=clutter.BOX, half=0.05):
  """A strip lying across the path, 25 cm ahead."""
  if kind == clutter.CABLE:
    return [(kind, 0.25, 0, np.pi / 2, 0.6, h / 2, h)]
  return [(kind, 0.2 + half, 0, 0, half, 0.6, h)]  # Near edge 20 cm ahead of the centre.


COURSES = {"flat": [], "cable 8 mm": across(0.008, clutter.CABLE), "cable 12 mm": across(0.012, clutter.CABLE),
           "rug edge 8 mm": across(0.008, half=0.2) , "step 15 mm": across(0.015, half=0.2),
           "step 20 mm": across(0.02, half=0.2)}
for i in range(3):
  COURSES[f"clutter {i}"] = clutter.scatter(np.random.default_rng(100 + i), inner=0.25)

if __name__ == "__main__":
  b = Robot(sys.argv[1])
  b.path = sys.argv[1]
  for name, things in COURSES.items():
    dist, falls, trials = [], 0, 8
    for t in range(trials):
      put(b, things)
      rng = np.random.default_rng(t)
      b.data.qpos[7:16] += rng.uniform(-0.05, 0.05, 9)
      b.data.qpos[1] += rng.uniform(-0.05, 0.05)
      c = np.array([1.0, 0, 0]) * b.max_command
      down = False
      for _ in range(int(8 / b.dt)):
        # Keep it pointed forward, as a person at the keys would.
        head = np.arctan2(b.data.xmat[b.body][3], b.data.xmat[b.body][0])
        c[2] = np.clip(-2 * head, -0.5, 0.5)
        b.step(c)
        if b.upright < 0.5:
          down = True
          break
      falls += down
      dist.append(b.data.qpos[0])
    print(f"{name:14} {np.mean(dist):5.2f} m in 8 s, {falls}/{trials} falls")
