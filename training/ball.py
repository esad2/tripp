"""A second brain that steers the walking brain to push a ball towards a chosen direction.

It decides five times a second what the walking brain should be told to do.
"""
import os

import mujoco
import numpy as np
from mujoco import rollout

import lessons
from robot import Brain
from steer import HOLD, RADIUS, Steer, senses, yaw_of

BALL = (f'<body name="ball" pos="0.4 0 {RADIUS}"><freejoint/><geom type="sphere" size="{RADIUS}" mass="0.05" '
        'rgba=".9 .2 .1 1" contype="1" conaffinity="1" condim="6" friction="0.8 0.005 0.0006"/></body>')


class Push:
  """For the lesson runner: many robots, each with a ball."""
  actions, episode = 3, 100
  scale = np.array([0.35, 0.2, 1.0])
  meta = dict(max_command=[0.35, 0.2, 1.0], hold=HOLD)

  def __init__(self, n, seed=0):
    walk = np.load(os.path.join(lessons.HERE, "walker.npz"), allow_pickle=False)
    self.walker = Brain({k: walk[k] for k in walk.files})
    self.w = Walker(n, seed)
    self.m, self.n, self.rng = self.w.m, n, np.random.default_rng(seed + 1)
    self.aim, self.last = np.zeros((n, 2)), np.zeros((n, 3))
    self.age = np.zeros(n, int)
    self.terms = {}
    self.reset(np.arange(n))
    self.age[:] = self.rng.integers(0, self.episode, n)

  def reset(self, i):
    r, k, w = self.rng, len(i), self.w
    w.reset(i)
    d, a = r.uniform(0.25, 0.7, k), r.uniform(-np.pi, np.pi, k)
    q = w.state[i, 1:1 + w.nq]
    q[:, 20:23] = np.stack([d * np.cos(a), d * np.sin(a), np.full(k, RADIUS)], 1)
    q[:, 23:27] = [1, 0, 0, 0]
    w.state[i, 1:1 + w.nq] = q
    b = r.uniform(-np.pi, np.pi, k)
    self.aim[i] = np.stack([np.cos(b), np.sin(b)], 1)
    self.last[i], self.age[i] = 0, 0

  def parts(self):
    w = self.w
    q, v = w.qpos, w.qvel
    return q[:, :2].copy(), yaw_of(q[:, 3:7]), v[:, :2].copy(), v[:, 5].copy(), q[:, 20:22].copy(), v[:, 19:21].copy()

  def obs(self):
    o = senses(*self.parts(), self.aim, self.last)
    return o, o

  def step(self, action):
    w = self.w
    pos, _, _, _, ball, _ = self.parts()
    behind = lambda p, b: np.linalg.norm(b - 0.12 * self.aim - p, axis=1)
    before = behind(pos, ball)
    w.cmd[:] = action * self.scale
    w.cmd[np.abs(w.cmd) < 0.02] = 0
    fell = np.zeros(self.n, bool)
    for _ in range(HOLD):
      x = w.obs()[0]
      x = np.clip((x - self.walker.mean) / self.walker.std, -10, 10)
      for a, b in self.walker.layers[:-1]:
        x = x @ a + b
        x = x / (1 + np.exp(-np.clip(x, -60, 60)))
      a, b = self.walker.layers[-1]
      _, done = w.step(np.tanh(x @ a + b)[:, :9].astype(float))
      fell |= done
    pos2, _, _, _, ball2, _ = self.parts()
    moved = np.sum((ball2 - ball) * self.aim, 1)
    wasted = np.linalg.norm(ball2 - ball, axis=1) - np.abs(moved)
    near = before - behind(pos2, ball)  # Compared against where the ball was.
    self.terms = dict(push=12 * moved, stray=-2 * wasted, approach=3 * near, fall=-2.0 * fell,
                      effort=-0.01 * np.sum(action**2, 1), moved=moved)
    reward = sum(v for k, v in self.terms.items() if k != "moved")
    self.last = action.copy()
    self.age += 1
    return reward, fell


class Walker(lessons.Walk):
  """The walking lesson with a ball in the room and nobody else giving orders."""

  def __init__(self, n, seed=0, kinds=16):
    with open(os.path.join(lessons.HERE, "tripod_full.xml")) as f:
      xml = f.read()
    a, b = xml.index("<keyframe>"), xml.index("</keyframe>") + len("</keyframe>")
    xml = (xml[:a] + xml[b:]).replace("</worldbody>", BALL + "</worldbody>")
    self.n, self.rng = n, np.random.default_rng(seed)
    self.m = base = mujoco.MjModel.from_xml_string(xml)
    built = [mujoco.MjModel.from_xml_string(xml) for _ in range(kinds)]
    for m in built:
      self.vary(m)
    self.models = [built[i % kinds] for i in range(n)]
    self.threads = os.cpu_count()
    self.datas = [mujoco.MjData(base) for _ in range(self.threads)]
    self.pool = rollout.Rollout(nthread=self.threads)
    self.nq, self.nv, self.nu = base.nq, base.nv, base.nu
    self.home = base.qpos0.copy()
    self.rest = self.home[7:20]
    self.low, self.high = base.jnt_range[1:14].T
    self.adr = {base.sensor(i).name: slice(base.sensor_adr[i], base.sensor_adr[i] + base.sensor_dim[i])
                for i in range(base.nsensor)}
    self.force0 = self.adr["BL_hip_yaw_f"].start
    self.radius = base.geom("foot_F").size[0]
    self.state = np.zeros((n, 1 + self.nq + self.nv))
    self.sens = np.zeros((n, base.nsensordata))
    self.age = np.zeros(n, int)
    self.setup()
    self.reset(np.arange(n))

  def vary(self, m):
    r = self.rng
    m.geom_friction[0, 0] = r.uniform(0.6, 1.1)
    m.body_mass[:] *= r.uniform(0.9, 1.1, m.nbody)
    m.body_ipos[1] += r.uniform(-0.006, 0.006, 3)
    m.dof_damping[6:19] *= r.uniform(0.8, 1.2, m.nu)
    m.dof_armature[6:19] *= r.uniform(0.8, 1.2, m.nu)
    kp = r.uniform(0.85, 1.15, m.nu)
    m.actuator_gainprm[:, 0] *= kp
    m.actuator_biasprm[:, 1] *= kp

  joints = property(lambda s: s.qpos[:, 7:20] - s.rest)

  def senses(self, noise=True):
    parts = [(self.s("local_linvel"), 0.05), (self.s("gyro"), 0.2), (-self.s("down"), 0.03),
             (self.joints, 0.02), (self.qvel[:, 6:19], 0.4)]
    u = lambda v, k: v + k * self.rng.uniform(-1, 1, v.shape) if noise else v
    return [u(v, k) for v, k in parts]

  def reset(self, i):
    super().reset(i)
    self.t_cmd[i], self.t_kick[i] = 10**9, 10**9
    self.arm_goal[i] = 0

  def new_goals(self, i):
    self.cmd[i] = 0
    self.t_cmd[i] = 10**9


