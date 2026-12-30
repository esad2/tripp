"""Extra lessons built on Walk."""
import numpy as np
import os
import mujoco
import lessons
import clutter


class Fast(lessons.Walk):
  """Walk, with extra pay for actually covering ground where the keys point."""
  weights = dict(lessons.Walk.weights, advance=3.0, overload=-0.025)

  def step(self, action):
    cmd = self.cmd.copy()
    reward, done = super().step(action)
    speed = np.linalg.norm(cmd[:, :2], axis=1)
    along = np.sum(self.s("local_linvel")[:, :2] * cmd[:, :2], 1) / np.maximum(speed, 1e-6)
    extra = self.weights["advance"] * np.clip(along, -0.35, speed) / 0.35 * (speed > 0.01)
    self.terms["advance"] = extra
    return np.clip(reward + extra * lessons.DT, 0, None), done


class Rough(Fast):
  """Walk, blind, over things lying on the floor."""
  height = 0.042

  def __init__(self, n, seed=0, vary=True, kinds=64):
    super().__init__(n, seed, vary, kinds)
    with open(os.path.join(lessons.HERE, "tripod_full.xml")) as f:
      xml = f.read()
    rng = np.random.default_rng(seed)
    built, table = [], np.zeros((kinds, 70, 7))
    for k in range(kinds):
      things = clutter.scatter(rng) if k % 8 else []  # One floor in eight stays flat.
      if k % 8 > 2:  # Most floors also have strips that cannot be walked around.
        things = clutter.rings(rng) + things[:50]
      # Every floor needs the same number of shapes; spares lie far out of reach.
      things += [(clutter.BOX, 50 + i, 50, 0, 0.01, 0.01, 0.01) for i in range(70 - len(things))]
      m = mujoco.MjModel.from_xml_string(clutter.add(xml, things))
      self.vary(m)
      built.append(m)
      table[k] = things
    self.datas = [mujoco.MjData(built[0]) for _ in range(self.threads)]
    self.models = [built[i % kinds] for i in range(n)]
    self.ground = table[np.arange(n) % kinds]

  @property
  def foot_z(self):
    z = np.stack([self.s(f + "_pos")[:, 2] for f in lessons.FEET], 1) - self.radius
    if not hasattr(self, "ground"):
      return z
    p = np.stack([self.s(f + "_pos")[:, :2] for f in lessons.FEET], 1)  # robot, foot, xy
    kind, x, y, yaw, a, b, h = np.moveaxis(self.ground, -1, 0)
    dx, dy = p[:, :, None, 0] - x[:, None], p[:, :, None, 1] - y[:, None]
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    u, v = c * dx + s * dy, c * dy - s * dx
    r = self.radius
    box = (np.abs(u) < a[:, None] + r / 2) & (np.abs(v) < b[:, None] + r / 2)
    line = np.hypot(np.maximum(np.abs(u) - a[:, None], 0), v) < b[:, None] + r / 2
    on = np.where(kind[:, None] == clutter.CABLE, line, box)
    return z - np.max(on * h[:, None], 2)


class Climb(Rough):
  """Rough, learned from the start with a slower, higher step."""
  period, height = 0.55, 0.045
  scale = np.full(9, 0.5)
  meta = dict(Rough.meta, gait_period=0.55)
  weights = dict(Rough.weights, advance=4.0)


class Even(Rough):
  """Rough, with a much higher price for any foot that stays down."""
  weights = dict(Rough.weights, miss=-5.0, lift=4.0, advance=4.0)
