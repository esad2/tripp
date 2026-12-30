"""Builds the toy town in MuJoCo and keeps it moving: cars, people, lights, doors."""

import mujoco
import numpy as np

import town_map as T

BOX, ROD = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CAPSULE
DRUM, BALL = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE
PHASE = 20.0        # Seconds each street has a green light.
CLEAR = 5.0         # Last seconds of it in which nobody should set off to cross.
STOP = 0.80         # Where cars wait, out from the middle of the crossroads.


def _paint(w, pos, size, rgb, group=1):
  """Flat decoration: not solid, and left out of the distance sensor (group 1)."""
  w.add_geom(type=BOX, pos=pos, size=size, rgba=[*rgb, 1], contype=0, conaffinity=0,
             group=group, mass=0)


def _solid(body, kind, pos, size, rgb, **more):
  body.add_geom(type=kind, pos=pos, size=size, rgba=[*rgb, 1], contype=1, conaffinity=1, **more)


def _trim(body, kind, pos, size, rgb, **more):
  body.add_geom(type=kind, pos=pos, size=size, rgba=[*rgb, 1], contype=0, conaffinity=0,
                mass=0, group=1, **more)


def furnish(spec):
  w = spec.worldbody
  # Ground: pavement, streets, lines, zebra crossings.
  _paint(w, [0, 0, 0.0006], [T.HALF, T.HALF, 0.0004], (0.45, 0.62, 0.40))
  for a in (0, 1):
    swap = (lambda x, y: [x, y]) if a else (lambda x, y: [y, x])
    _paint(w, [*swap(0, 0), 0.0015], [*swap(T.HALF, T.WALK + 0.16), 0.0003], (0.74, 0.73, 0.70))
  for a in (0, 1):
    swap = (lambda x, y: [x, y]) if a else (lambda x, y: [y, x])
    _paint(w, [*swap(0, 0), 0.0022 + 0.0001 * a], [*swap(T.HALF, T.ROAD), 0.0003], (0.23, 0.24, 0.26))
    for s in (-1, 1):
      for x in np.arange(0.85, T.HALF - 0.1, 0.24):
        _paint(w, [*swap(s * x, 0), 0.003], [*swap(0.06, 0.008), 0.0002], (0.98, 0.85, 0.3))
      for y in np.arange(-0.24, 0.25, 0.096):
        _paint(w, [*swap(s * T.WALK, y), 0.0031], [*swap(0.09, 0.024), 0.0002], (0.95, 0.95, 0.95))
  # Buildings with sliding doors.
  for name, (corner, wall, sign) in T.SHOPS.items():
    sx, sy = corner
    for x1, y1, x2, y2 in T.shop_walls(corner):
      _solid(w, BOX, [(x1 + x2) / 2, (y1 + y2) / 2, 0.17],
             [abs(x2 - x1) / 2 + 0.015, abs(y2 - y1) / 2 + 0.015, 0.17], wall)
    mid, front = sx * 1.45, sy * 1.05
    _paint(w, [mid, sy * 1.45, 0.003], [0.40, 0.38, 0.0003], (0.85, 0.75, 0.6))
    _trim(w, BOX, [mid, front, 0.43], [0.27, 0.022, 0.06], sign)
    for side in (-1, 1):
      _trim(w, BOX, [mid + side * 0.30, front - sy * 0.018, 0.22], [0.07, 0.004, 0.07], (0.55, 0.8, 0.95))
      _trim(w, BOX, [mid + side * 0.22, front, 0.36], [0.012, 0.012, 0.03], sign)
    door = w.add_body(name=f"door:{name}", mocap=True, pos=[mid, front, 0.16])
    _solid(door, BOX, [0, 0, 0], [T.DOOR / 2, 0.012, 0.16], sign)
  # Trees, lamp posts, traffic lights.
  for x, y, rad in T.TREES:
    _solid(w, DRUM, [x, y, 0.09], [rad, 0.09, 0], (0.45, 0.3, 0.18))
    _trim(w, BALL, [x, y, 0.27], [0.11, 0, 0], (0.25, 0.55, 0.22))
  for x, y, rad in T.LAMPS:
    _solid(w, DRUM, [x, y, 0.22], [rad, 0.22, 0], (0.25, 0.27, 0.3))
    _trim(w, BALL, [x, y, 0.46], [0.035, 0, 0], (1.0, 0.92, 0.6))
  for i, (x, y) in enumerate([(0.36, 0.72), (0.72, -0.36)]):
    _trim(w, DRUM, [x, y, 0.17], [0.01, 0.17, 0], (0.2, 0.2, 0.2))
    w.add_geom(name=f"light{i}", type=BALL, pos=[x, y, 0.37], size=[0.035, 0, 0],
               rgba=[0, 1, 0, 1], contype=0, conaffinity=0, mass=0, group=1)
  # Cars.
  colours = [(0.85, 0.2, 0.18), (0.95, 0.75, 0.15), (0.2, 0.45, 0.85), (0.92, 0.92, 0.95)]
  for i, rgb in enumerate(colours):
    car = w.add_body(name=f"car{i}", mocap=True, pos=[0, 0, 0.055])
    _solid(car, BOX, [0, 0, 0], [0.14, 0.072, 0.032], rgb)
    _trim(car, BOX, [-0.015, 0, 0.06], [0.072, 0.064, 0.03], (0.6, 0.8, 0.95))
    _trim(car, BOX, [-0.015, 0, 0.094], [0.07, 0.066, 0.005], rgb)
    for x in (-0.085, 0.085):
      for y in (-0.072, 0.072):
        _trim(car, DRUM, [x, y, -0.022], [0.032, 0.012, 0], (0.07, 0.07, 0.07),
              quat=[0.707, 0.707, 0, 0])
  # People.
  shirts = [(0.8, 0.25, 0.3), (0.25, 0.5, 0.75), (0.95, 0.6, 0.2),
            (0.45, 0.3, 0.6), (0.2, 0.6, 0.45), (0.85, 0.45, 0.65)]
  for i, rgb in enumerate(shirts):
    man = w.add_body(name=f"person{i}", mocap=True, pos=[0, 0, 0])
    _solid(man, DRUM, [0, 0, 0.11], [0.045, 0.11, 0], (0.25, 0.27, 0.38))
    _trim(man, ROD, [0, 0, 0.285], [0.055, 0.055, 0], rgb)
    _trim(man, BALL, [0, 0, 0.43], [0.052, 0, 0], (0.93, 0.74, 0.6))
    _trim(man, BALL, [-0.008, 0, 0.45], [0.052, 0, 0], (0.3, 0.2, 0.12))


class Walker:
  """Someone following the footpaths from place to place."""

  def __init__(self, rng, start):
    self.rng, self.at = rng, start
    self.pos = np.array(T.NODES[start], float)
    self.path, self.rest = [], 0.0
    self.aside = np.zeros(2)          # How far off the path, to get round Tripp.

  def next_stop(self):
    if not self.path:
      goal = self.rng.choice(list(T.NODES))
      self.path = T.route(self.at, goal)[1:]
    return self.path[0] if self.path else None

  def arrive(self):
    self.at = self.path.pop(0)


class Town:

  def __init__(self, model, data, seed=None):
    self.m, self.d = model, data
    self.rng = np.random.default_rng(seed)
    mocap = lambda name: model.body_mocapid[model.body(name).id]
    self.car_ids = [mocap(f"car{i}") for i in range(4)]
    self.man_ids = [mocap(f"person{i}") for i in range(6)]
    self.doors = {n: mocap(f"door:{n}") for n in T.SHOPS}
    self.lights = [model.geom(f"light{i}").id for i in range(2)]
    self.restart()

  def restart(self):
    self.time = 0.0
    self.open = dict.fromkeys(T.SHOPS, 0.0)
    # Each car has its own lane: (axis it drives along, direction).
    self.lanes = [(0, 1), (0, -1), (1, 1), (1, -1)]
    self.along = [-1.4, -1.4, -1.4, -1.4]      # How far down its lane each car is.
    starts = self.rng.choice([n for n in T.NODES if n not in T.SHOPS], 6, replace=False)
    self.people = [Walker(self.rng, str(n)) for n in starts]

  def green(self):
    """Which street's cars may go (0 east-west, 1 north-south) and seconds left."""
    return int(self.time // PHASE) % 2, PHASE - self.time % PHASE

  def may_cross(self, street):
    """street as in town_map.crossing: 0 is the north-south one."""
    axis, left = self.green()
    # Crossing the north-south street needs the east-west light.
    return axis == street and left > CLEAR

  def car_place(self, i):
    axis, way = self.lanes[i]
    p = np.zeros(2)
    p[axis] = way * self.along[i]
    p[1 - axis] = -way * T.LANE if axis == 0 else way * T.LANE
    return p

  def step(self, dt, robot_xy):
    self.time += dt
    axis_green, _ = self.green()
    for i, (axis, way) in enumerate(self.lanes):
      here, s = self.car_place(i), self.along[i]
      ahead = np.zeros(2)
      ahead[axis] = way
      go = True
      if axis != axis_green and -STOP - 0.02 < s + 0.14 - 0.0 < -STOP + 0.16:
        go = False                                       # Red light.
      others = [robot_xy] + [p.pos + p.aside for p in self.people] + [self.car_place(j) for j in range(4) if j != i]
      for o in others:                                   # Brake for what is in front.
        gap = o - here
        forward, side = gap @ ahead, abs(gap[0] * ahead[1] - gap[1] * ahead[0])
        if 0 < forward < 0.30 and side < 0.13:
          go = False
      if go:
        self.along[i] += 0.22 * dt
      if self.along[i] > T.HALF + 0.15:
        self.along[i] = -T.HALF - 0.15
      j = self.car_ids[i]
      self.d.mocap_pos[j][:2] = self.car_place(i)
      face = np.arctan2(ahead[1], ahead[0])
      self.d.mocap_quat[j] = [np.cos(face / 2), 0, 0, np.sin(face / 2)]
    for p, j in zip(self.people, self.man_ids):
      face = None
      if p.rest > 0:
        p.rest -= dt
      elif (stop := p.next_stop()) is not None:
        way = np.array(T.NODES[stop]) - p.pos
        far = np.linalg.norm(way)
        street = T.crossing(p.at, stop)
        waiting = street is not None and far > 0.95 * 2 * T.WALK and not self.may_cross(street)
        if far < 0.02:
          p.arrive()
          if not p.path:
            p.rest = self.rng.uniform(1, 5)
        elif not waiting:
          ahead = way / far
          gap = robot_xy - (p.pos + p.aside)
          left = np.array([-ahead[1], ahead[0]])
          want = np.zeros(2)
          if np.linalg.norm(gap) < 0.45 and gap @ ahead > -0.05:  # Go round Tripp.
            want = left * (-0.2 if gap @ left > 0 else 0.2)
          p.aside += np.clip(want - p.aside, -0.12 * dt, 0.12 * dt)
          if not (np.linalg.norm(gap) < 0.19 and gap @ ahead > 0):
            p.pos += ahead * 0.09 * dt
          face = np.arctan2(way[1], way[0])
      self.d.mocap_pos[j][:2] = p.pos + p.aside
      if face is not None:
        self.d.mocap_quat[j] = [np.cos(face / 2), 0, 0, np.sin(face / 2)]
    for name, j in self.doors.items():
      sx, sy = T.SHOPS[name][0]
      mid = np.array([sx * 1.45, sy * 1.05])
      near = any(np.linalg.norm(o - mid) < 0.40 for o in [robot_xy] + [p.pos for p in self.people])
      self.open[name] = np.clip(self.open[name] + (dt if near else -dt) / 0.8, 0, 1)
      self.d.mocap_pos[j][0] = mid[0] + self.open[name] * T.DOOR * 0.98
    for street, g in enumerate(self.lights):
      go = self.may_cross(street)
      self.m.geom_rgba[g] = [0.1, 0.9, 0.2, 1] if go else [0.9, 0.12, 0.1, 1]
