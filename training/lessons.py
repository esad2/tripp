"""The three-legged robot's lessons, simulated on an ordinary processor.

Each lesson runs thousands of robots at once with plain MuJoCo.
"""

import os

import mujoco
import numpy as np
from mujoco import rollout

HERE = os.path.dirname(os.path.abspath(__file__))
FEET = ("BL", "BR", "F")
MIRROR = np.array([3, 4, 5, 0, 1, 2, 6, 7, 8, 11, 12, 9, 10])
SIGNS = np.array([-1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1.])
SUB = 5  # Physics steps per decision.
DT = 0.02


class Lesson:
  """Many robots, each built a little differently."""
  actions, clock, episode = 13, 0, 1000

  def __init__(self, n, seed=0, vary=True, kinds=64):
    self.n, self.rng = n, np.random.default_rng(seed)
    path = os.path.join(HERE, "tripod_full.xml")
    base = mujoco.MjModel.from_xml_path(path)
    self.m = base
    kinds_list = []
    for _ in range(kinds):
      m = mujoco.MjModel.from_xml_path(path)
      if vary:
        self.vary(m)
      kinds_list.append(m)
    self.models = [kinds_list[i % kinds] for i in range(n)]
    self.threads = os.cpu_count()
    self.datas = [mujoco.MjData(base) for _ in range(self.threads)]
    self.pool = rollout.Rollout(nthread=self.threads)
    self.nq, self.nv, self.nu = base.nq, base.nv, base.nu
    self.home = base.key("home").qpos.copy()
    self.rest = self.home[7:]
    self.low, self.high = base.jnt_range[1:].T
    self.adr = {base.sensor(i).name: slice(base.sensor_adr[i], base.sensor_adr[i] + base.sensor_dim[i])
                for i in range(base.nsensor)}
    self.force0 = self.adr["BL_hip_yaw_f"].start
    self.radius = base.geom("foot_F").size[0]
    self.state = np.zeros((n, 1 + self.nq + self.nv))
    self.sens = np.zeros((n, base.nsensordata))
    self.age = np.zeros(n, int)
    self.setup()
    self.reset(np.arange(n))
    self.age[:] = self.rng.integers(0, self.episode, n)  # So they don't all restart together.

  def vary(self, m):
    r = self.rng
    m.geom_friction[0, 0] = r.uniform(0.6, 1.1)
    m.body_mass[:] *= r.uniform(0.9, 1.1, m.nbody)
    m.body_ipos[1] += r.uniform(-0.006, 0.006, 3)
    m.dof_damping[6:] *= r.uniform(0.8, 1.2, m.nu)
    m.dof_armature[6:] *= r.uniform(0.8, 1.2, m.nu)
    kp = r.uniform(0.85, 1.15, m.nu)
    m.actuator_gainprm[:, 0] *= kp
    m.actuator_biasprm[:, 1] *= kp

  def setup(self):
    pass

  # Views into the simulation state.
  qpos = property(lambda s: s.state[:, 1:1 + s.nq])
  qvel = property(lambda s: s.state[:, 1 + s.nq:])
  joints = property(lambda s: s.qpos[:, 7:] - s.rest)
  force = property(lambda s: s.sens[:, s.force0:s.force0 + s.nu])

  def s(self, name):
    return self.sens[:, self.adr[name]]

  @property
  def foot_z(self):
    return np.stack([self.s(f + "_pos")[:, 2] for f in FEET], 1) - self.radius

  @property
  def contact(self):
    return np.concatenate([self.s(f + "_floor_found") for f in FEET], 1) > 0

  def simulate(self, target, steps=SUB):
    ctrl = np.repeat(np.clip(target, self.low, self.high)[:, None], steps, 1)
    state, sens = self.pool.rollout(self.models, self.datas, self.state, ctrl, skip_checks=False)
    self.state, self.sens = state[:, -1].copy(), sens[:, -1].copy()
    bad = ~np.isfinite(self.state).all(1)
    if bad.any():
      self.state[bad] = 0
      self.state[bad, 1:1 + self.nq] = self.home
      self.sens[bad] = 0
    return bad

  def senses(self, noise=True):
    parts = [(self.s("local_linvel"), 0.05), (self.s("gyro"), 0.2), (-self.s("down"), 0.03),
             (self.joints, 0.02), (self.qvel[:, 6:], 0.4)]
    u = lambda v, k: v + k * self.rng.uniform(-1, 1, v.shape) if noise else v
    return [u(v, k) for v, k in parts]


def yaw_quat(a):
  return np.stack([np.cos(a / 2), 0 * a, 0 * a, np.sin(a / 2)], -1)


class Walk(Lesson):
  """Follow the keyboard, one foot at a time: back left, front, back right."""
  actions, clock = 9, 1
  period, height = 0.45, 0.025
  top = np.array([0.35, 0.2, 1.0])
  swings = np.array([0, 1 / 3, 2 / 3])
  lift = np.array([1.0, 1.0, 1.0])
  scale = np.full(9, 0.4)
  meta = dict(max_command=[0.35, 0.2, 1.0], gait_period=0.45, mirror_beat=False,
              mirror_joints=MIRROR.tolist(), mirror_signs=SIGNS.astype(int).tolist())
  weights = dict(track=4.0, turn=1.5, off_command=-1.6, upright=2.0, bob=-1.0, wobble=-0.03,
                 level=-3.0, pose=0.3, still=-0.7, limits=-1.0, overload=-0.04, energy=-0.004,
                 jerk=-0.01, slip=-1.5, lift=3.0, stance=-0.5, miss=-1.5)

  def setup(self):
    n = self.n
    self.cmd, self.arms = np.zeros((n, 3)), np.zeros((n, 4))
    self.arm_goal, self.last = np.zeros((n, 4)), np.zeros((n, 9))
    self.phase = np.zeros(n)
    self.share = np.ones(3)  # How well each foot (as the brain sees them) has been stepping.
    self.t_cmd, self.t_kick = np.zeros(n, int), np.zeros(n, int)

  def new_goals(self, i):
    r, k = self.rng, len(i)
    c = r.uniform(-self.top, self.top, (k, 3)) * (r.random((k, 3)) < [0.9, 0.6, 0.6])
    # Often drive at full keys, as a person does.
    full = r.random(k) < 0.3
    c[full] = np.sign(c[full]) * self.top * r.choice([0.6, 1.0], (full.sum(), 1))
    straight = r.random(k) < 0.3  # Practise straight ahead and straight back too.
    c[straight] = np.where(r.random((straight.sum(), 1)) < 0.7, 1.0, -1.0) * [self.top[0], 0, 0] * r.choice([0.5, 1.0], (straight.sum(), 1))
    self.cmd[i] = c * (r.random((k, 1)) < 0.9)
    pose = r.uniform([-0.5, 0, -0.5, 0], [2.8, 1.4, 2.8, 1.4], (k, 4))
    self.arm_goal[i] = pose * np.repeat(r.random((k, 2)) < 0.5, 2, 1)
    self.t_cmd[i] = r.integers(100, 350, k)

  def reset(self, i):
    r, k = self.rng, len(i)
    q = np.tile(self.home, (k, 1))
    q[:, 3:7] = yaw_quat(r.uniform(-np.pi, np.pi, k))
    q[:, 7:16] += r.uniform(-0.1, 0.1, (k, 9))
    q[:, 2] += 0.01
    v = np.zeros((k, self.nv))
    v[:, :6] = r.uniform(-0.15, 0.15, (k, 6))
    self.state[i] = np.hstack([np.zeros((k, 1)), q, v])
    self.sens[i] = 0
    self.sens[i, self.adr["down"]] = [0, 0, 1]
    self.sens[i, self.adr["upvector"]] = [0, 0, 1]
    self.new_goals(i)
    self.arms[i], self.last[i] = 0, 0
    self.phase[i], self.age[i] = 0, 0
    self.t_kick[i] = r.integers(100, 300, k)

  @property
  def flip(self):
    c = self.cmd
    return np.where(np.abs(c[:, 1]) > 0.01, c[:, 1] < 0, c[:, 2] < 0)

  def step(self, action):
    r, c = self.rng, self.cmd
    f = self.flip
    action = np.where(f[:, None], action[:, MIRROR[:9]] * SIGNS[:9], action)
    kick = np.flatnonzero(self.t_kick <= 0)
    if len(kick):
      self.state[kick, 1 + self.nq:1 + self.nq + 2] += r.uniform(-0.25, 0.25, (len(kick), 2))
      self.t_kick[kick] = r.integers(100, 300, len(kick))
    self.t_kick -= 1
    self.arms += np.clip(self.arm_goal - self.arms, -0.08, 0.08)
    bad = self.simulate(self.rest + np.hstack([action * self.scale, self.arms]))
    moving = np.linalg.norm(c, axis=1) > 0.01
    self.phase = np.where(moving, (self.phase + DT / self.period) % 1, 0)

    vel, gyro, up = self.s("local_linvel"), self.s("gyro"), self.s("upvector")
    legs, rate, force = self.joints[:, :9], self.qvel[:, 6:15], self.force[:, :9]
    z, touch = self.foot_z, self.contact
    into = np.clip(((self.phase[:, None] - self.swings) % 1) * 3, 0, 1)
    want = self.height * self.lift * np.sin(np.pi * into)
    want = np.where(f[:, None], want[:, [1, 0, 2]], want)
    want[want < 1e-9] = 0
    foot_v = np.stack([np.linalg.norm(self.s(x + "_vel")[:, :2], axis=1) for x in FEET], 1)
    # A foot that lags behind the others counts for more until it catches up.
    seen = lambda x: np.where(f[:, None], x[:, [1, 0, 2]], x)
    swinging = seen(want > 0.01) & moving[:, None]
    good = seen(np.clip(z / np.maximum(want, 1e-3), 0, 1))
    now = (good * swinging).sum(0) / np.maximum(swinging.sum(0), 1)
    self.share += 0.02 * np.where(swinging.any(0), now - self.share, 0)
    fair = np.clip((self.share.max() + 0.1) / (self.share + 0.1), 1, 4)
    worth = np.where(f[:, None], fair[[1, 0, 2]], fair)
    done = (up[:, 2] < 0.6) | (self.qpos[:, 2] < -0.07) | bad
    err = c - np.stack([vel[:, 0], vel[:, 1], gyro[:, 2]], 1)
    low, high = self.low[:9] * 0.95, self.high[:9] * 0.95
    terms = dict(
        track=np.exp(-np.sum((err[:, :2] / self.top[:2])**2, 1) / 0.33),
        turn=np.exp(-err[:, 2]**2 / 0.2),
        off_command=np.sum(np.abs(err) / self.top, 1),
        upright=1.0 - done, bob=vel[:, 2]**2, wobble=np.sum(gyro[:, :2]**2, 1),
        level=np.sum(up[:, :2]**2, 1), pose=np.exp(-np.sum(legs**2, 1)),
        still=np.abs(legs).sum(1) * ~moving,
        limits=(np.maximum(low - legs, 0) + np.maximum(legs - high, 0)).sum(1),
        overload=np.sum(np.maximum(np.abs(force) - 0.98, 0)**2, 1),
        energy=np.abs(force * rate).sum(1), jerk=np.sum((action - self.last)**2, 1),
        slip=np.sum(foot_v * touch, 1) * moving,
        lift=np.sum(worth * np.clip(np.minimum(z, want), 0, None), 1) / self.height * moving,
        stance=np.sum(~touch & (want <= 0), 1) * moving,
        # Every foot has to do its share: one that stays down costs more than it saves.
        miss=np.sum(worth * (np.clip(want - np.clip(z, 0, None), 0, None) / self.height)**2, 1) * moving)
    self.terms = {k: v * self.weights[k] for k, v in terms.items()}
    reward = np.clip(sum(self.terms.values()) * DT, 0, None)
    self.last = action
    self.t_cmd -= 1
    new = np.flatnonzero(self.t_cmd <= 0)
    if len(new):
      self.new_goals(new)
    self.age += 1
    return reward, done

  def obs(self):
    f = self.flip[:, None]
    vec, turned = np.array([1, -1, 1.]), np.array([1, -1, -1.])
    beat = 2 * np.pi * self.phase
    clock = np.stack([np.sin(beat), np.cos(beat)], 1) * (np.linalg.norm(self.cmd, axis=1) > 0.01)[:, None]

    def view(p):
      v, g, d, j, w = p
      m = lambda x: np.where(f, x[:, MIRROR[:x.shape[1]]] * SIGNS[:x.shape[1]], x)
      return [np.where(f, v * vec, v), np.where(f, -g * vec, g), np.where(f, d * vec, d), m(j), m(w)]

    m = lambda x: np.where(f, x[:, MIRROR[:x.shape[1]]] * SIGNS[:x.shape[1]], x)
    o = np.hstack(view(self.senses()) + [m(self.last), np.where(f, self.cmd * turned, self.cmd), clock])
    feet = lambda x: np.where(f, x[:, [1, 0, 2]], x)
    extra = np.hstack(view(self.senses(False)) + [
        m(self.force), feet(self.contact), feet(self.foot_z) * 20, self.qpos[:, 2:3] * 10,
        np.where(f, self.arm_goal[:, [2, 3, 0, 1]], self.arm_goal)])
    return o.astype(np.float32), np.hstack([o, extra]).astype(np.float32)


class GetUp(Lesson):
  """Dropped in a random heap, get back to the standing pose. Arms may help."""
  actions, episode = 13, 250
  scale = np.array([0.45, 0.9, 1.05] * 3 + [3.3, 2.0] * 2)
  meta = dict(max_command=[0.0, 0.0, 0.0])
  weights = dict(legs=2.0, stand=2.0, up=2.0, tall=1.5, pose=2.0, calm=0.5, spin=-0.02, jerk=-0.02,
                 speed=-0.002, effort=-0.01, limits=-0.5)

  def setup(self):
    self.last = np.zeros((self.n, 13))
    self.heaps = self.fall(self.n * 2)

  def fall(self, k):
    """Drops limp robots at every angle and remembers how they land."""
    r, found = self.rng, []
    for _ in range(k // self.n):
      n = self.n
      q = np.tile(self.home, (n, 1))
      quat = r.normal(size=(n, 4))
      q[:, 3:7] = quat / np.linalg.norm(quat, axis=1, keepdims=True)
      q[:, 2] = 0.25
      goal = r.uniform(self.low, self.high, (n, self.nu)) * r.uniform(0, 1, (n, 1))
      q[:, 7:] = goal
      v = np.zeros((n, self.nv))
      v[:, :6] = r.normal(size=(n, 6))
      self.state = np.hstack([np.zeros((n, 1)), q, v])
      self.simulate(goal, 250)
      ok = np.abs(self.qvel).max(1) < 20
      found.append(self.state[ok])
    return np.vstack(found)

  def reset(self, i):
    r, k = self.rng, len(i)
    self.state[i] = self.heaps[r.integers(0, len(self.heaps), k)]
    stand = i[r.random(k) < 0.1]
    self.state[stand] = 0
    self.state[stand, 1:1 + self.nq] = self.home
    # Some start part-way there: upright, with the legs out of place.
    near = i[(r.random(k) < 0.2) & ~np.isin(i, stand)]
    q = np.tile(self.home, (len(near), 1))
    q[:, 2] += 0.03
    q[:, 3:7] = yaw_quat(r.uniform(-np.pi, np.pi, len(near)))
    tilt = r.normal(0, 0.25, (len(near), 2))
    q[:, 4:6] += tilt / 2
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[:, 7:] = np.clip(r.normal(0, 0.6, (len(near), self.nu)), self.low, self.high)
    self.state[near] = 0
    self.state[near, 1:1 + self.nq] = q
    self.last[i], self.age[i] = 0, 0
    # One tiny step gives these robots fresh sensor readings.
    if k:
      models = [self.models[j] for j in i]
      d = self.datas
      _, sens = self.pool.rollout(models, d, self.state[i], np.clip(
          self.state[i, 8:8 + self.nu], self.low, self.high)[:, None], skip_checks=False)
      self.sens[i] = sens[:, -1]

  def step(self, action):
    bad = self.simulate(self.rest + action * self.scale)
    up, gyro = self.s("upvector")[:, 2], self.s("gyro")
    j, w = self.joints, self.qvel[:, 6:]
    tall = np.clip((self.qpos[:, 2] + 0.18 * up) / 0.18, 0, 1)
    stood = np.clip((up - 0.7) / 0.25, 0, 1) * tall
    terms = dict(
        legs=np.clip(up, 0, 1) * np.exp(-np.sum(j[:, :9]**2, 1) / 2.0),
        stand=((up > 0.95) & (np.abs(j[:, :9]).max(1) < 0.25)).astype(float),
        up=((up + 1) / 2)**2, tall=tall * np.clip(up, 0, 1), pose=stood * np.exp(-np.sum(j**2, 1) / 0.6),
        calm=stood * np.exp(-np.sum(self.qvel[:, :6]**2, 1)),
        spin=np.sum(gyro**2, 1), jerk=np.sum((action - self.last)**2, 1),
        speed=np.sum(w**2, 1), effort=np.sum(self.force**2, 1),
        limits=(np.maximum(self.low * 0.97 - j, 0) + np.maximum(j - self.high * 0.97, 0)).sum(1))
    self.terms = {k: v * self.weights[k] for k, v in terms.items()}
    self.terms["standing"] = (up > 0.95) & (np.abs(j).max(1) < 0.25)
    reward = np.clip(sum(v for k, v in self.terms.items() if k != "standing") * DT, 0, None)
    self.last = action.copy()
    self.age += 1
    return reward, bad

  def obs(self):
    o = np.hstack(self.senses() + [self.last, np.zeros((self.n, 3))])
    extra = np.hstack(self.senses(False) + [self.force, self.contact, self.foot_z * 10, self.qpos[:, 2:3] * 10])
    return o.astype(np.float32), np.hstack([o, extra]).astype(np.float32)


class Dance(Lesson):
  """Follow the choreography in dance.npy while staying balanced."""
  actions, episode = 13, 10**9
  scale = np.array([0.3] * 9 + [0.3] * 4)
  weights = dict(legs=1.5, arms=0.8, tilt=1.5, twist=0.8, place=1.0, tap=2.0, upright=0.5,
                 slip=-0.5, jerk=-0.03, spin=-0.0, effort=-0.004, grounded=-0.4)

  def setup(self):
    self.ref = np.load(os.path.join(HERE, "dance.npy"))
    self.end = len(self.ref) - 1
    self.tick = np.zeros(self.n, int)
    self.last = np.zeros((self.n, 13))
    self.origin, self.yaw0 = np.zeros((self.n, 2)), np.zeros(self.n)
    q = self.ref[:, 3:7]
    self.ref_up = np.stack([2 * (q[:, 1] * q[:, 3] + q[:, 0] * q[:, 2]),
                            2 * (q[:, 2] * q[:, 3] - q[:, 0] * q[:, 1]),
                            1 - 2 * (q[:, 1]**2 + q[:, 2]**2)], 1)
    self.ref_yaw = 2 * np.arctan2(q[:, 3], q[:, 0])
    self.meta = dict(max_command=[0.0, 0.0, 0.0], routine=np.round(self.ref[:, 7:20], 4).tolist())

  def reset(self, i):
    r, k = self.rng, len(i)
    t = np.where(r.random(k) < 0.15, 0, r.integers(0, self.end - 50, k))
    self.tick[i] = t
    ref = self.ref[t]
    q = np.hstack([ref[:, :20]])
    q[:, 2] += 0.002
    q[:, 7:] += r.uniform(-0.04, 0.04, (k, 13))
    v = np.zeros((k, self.nv))
    v[:, 6:] = (self.ref[t + 1, 7:20] - ref[:, 7:20]) / DT
    self.state[i] = np.hstack([np.zeros((k, 1)), q, v])
    self.last[i], self.age[i], self.origin[i], self.yaw0[i] = 0, 0, 0, 0
    if k:
      _, sens = self.pool.rollout([self.models[j] for j in i], self.datas, self.state[i],
                                  self.ref[t, 7:20][:, None], skip_checks=False)
      self.sens[i] = sens[:, -1]

  def step(self, action):
    r = self.rng
    kick = np.flatnonzero(r.random(self.n) < 0.004)
    self.state[kick, 1 + self.nq:3 + self.nq] += r.uniform(-0.12, 0.12, (len(kick), 2))
    bad = self.simulate(self.ref[self.tick, 7:20] + action * self.scale)
    self.tick += 1
    ref, z, touch = self.ref[self.tick], self.foot_z, self.contact
    up, q = self.s("upvector"), self.qpos
    yaw = np.arctan2(2 * (q[:, 3] * q[:, 6] + q[:, 4] * q[:, 5]), 1 - 2 * (q[:, 5]**2 + q[:, 6]**2))
    # Judge the tilt in the robot's own heading, not the room's.
    c, s = np.cos(yaw), np.sin(yaw)
    ry = self.ref_yaw[self.tick]
    rc, rs = np.cos(ry), np.sin(ry)
    ru = self.ref_up[self.tick]
    tilt = np.stack([c * up[:, 0] + s * up[:, 1] - rc * ru[:, 0] - rs * ru[:, 1],
                     -s * up[:, 0] + c * up[:, 1] + rs * ru[:, 0] - rc * ru[:, 1]], 1)
    want = ref[:, 20:23]
    foot_v = np.stack([np.linalg.norm(self.s(x + "_vel")[:, :2], axis=1) for x in FEET], 1)
    done = (up[:, 2] < 0.75) | bad
    turn = np.angle(np.exp(1j * (yaw - ry)))
    terms = dict(
        legs=np.exp(-np.sum((q[:, 7:16] - ref[:, 7:16])**2, 1) / 0.15),
        arms=np.exp(-np.sum((q[:, 16:20] - ref[:, 16:20])**2, 1) / 0.3),
        tilt=np.exp(-np.sum(tilt**2, 1) / 0.006), twist=np.exp(-turn**2 / 0.03),
        place=np.exp(-np.sum((q[:, :2] - ref[:, :2])**2, 1) / 0.002),
        tap=np.sum(np.clip(np.minimum(z, want), 0, None), 1) / 0.03,
        upright=1.0 - done, slip=np.sum(foot_v * touch, 1),
        jerk=np.sum((action - self.last)**2, 1), spin=0 * yaw,
        effort=np.sum(self.force[:, :9]**2, 1), grounded=np.sum(~touch & (want < 0.002), 1))
    self.terms = {k: v * self.weights[k] for k, v in terms.items()}
    reward = np.clip(sum(self.terms.values()) * DT, 0, None)
    self.last = action.copy()
    # The routine ending counts as time running out, not as a fall.
    self.age[:] = np.where(self.tick >= self.end, self.episode, 0)
    return reward, done

  def ahead(self, n=0):
    return self.ref[np.minimum(self.tick + n, self.end), 7:20]

  def obs(self):
    now, soon = self.ahead(), self.ahead(6)
    o = np.hstack(self.senses() + [self.last, np.zeros((self.n, 3)), now, soon])
    q = self.qpos
    extra = np.hstack(self.senses(False) + [
        self.force, self.contact, self.foot_z * 20, self.ref[self.tick, 20:23] * 30,
        (q[:, :2] - self.ref[self.tick, :2]) * 20, q[:, 3:7], self.ref[self.tick, 3:7],
        self.tick[:, None] / self.end])
    return o.astype(np.float32), np.hstack([o, extra]).astype(np.float32)
