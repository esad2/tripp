"""Low things lying about on the floor: cables, rug edges, bumps and a low step."""
import numpy as np

# Each thing is (kind, x, y, yaw, half_length, half_width, height).
BOX, CABLE = 0, 1
FLOOR_LINE = '<geom name="floor"'


def scatter(rng, count=70, inner=0.3, outer=2.5, scale=1.0):
  things = []
  for _ in range(count):
    d, a = np.sqrt(rng.uniform(inner**2, outer**2)), rng.uniform(-np.pi, np.pi)
    x, y, yaw = d * np.cos(a), d * np.sin(a), rng.uniform(-np.pi, np.pi)
    what = rng.choice(["cable", "rug", "bump", "step"], p=[0.3, 0.2, 0.4, 0.1])
    if what == "cable":
      r = rng.uniform(0.004, 0.006)
      things.append((CABLE, x, y, yaw, rng.uniform(0.2, 0.5), r, 2 * r * scale))
    elif what == "bump":
      things.append((BOX, x, y, yaw, *rng.uniform(0.02, 0.06, 2), rng.uniform(0.005, 0.02) * scale))
    else:
      high = rng.uniform(0.006, 0.01) if what == "rug" else rng.uniform(0.012, 0.022)
      half = rng.uniform(0.12, 0.3, 2)
      if d - np.hypot(*half) < inner:  # Never under the robot's feet at the start.
        continue
      things.append((BOX, x, y, yaw, *half, high * scale))
  return things


def add(xml, things):
  """The robot's model with these things on its floor."""
  out = []
  for i, (kind, x, y, yaw, a, b, h) in enumerate(things):
    look = 'contype="1" conaffinity="0" priority="1" condim="3" friction="0.8"'
    wide, colour = (b, ".1 .1 .1 1") if kind == CABLE else (b, ".7 .45 .3 1")
    out.append(f'<geom name="thing{i}" type="box" size="{a} {wide} {h / 2}" pos="{x} {y} {h / 2}" '
               f'quat="{np.cos(yaw / 2)} 0 0 {np.sin(yaw / 2)}" rgba="{colour}" {look}/>')
  xml = xml.replace(FLOOR_LINE, "\n".join(out) + "\n" + FLOOR_LINE, 1)
  # A foot resting on a thing counts as touching the ground.
  return xml.replace('geom2="floor"', 'body2="world"')


def rings(rng, scale=1.0):
  """Square frames of strips around the start, so that walking away means crossing them."""
  things = []
  for d in np.arange(0.36, 1.6, 0.3):
    h, w = rng.uniform(0.006, 0.022) * scale, rng.choice([0.006, 0.02, 0.06])
    for side in range(4):
      a = side * np.pi / 2
      things.append((BOX, d * np.cos(a), d * np.sin(a), a, w, d + w, h))
  return things
