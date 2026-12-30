"""Loads a trained robot "brain" file and runs it in the MuJoCo simulator.

A brain file holds everything needed: the robot model, its motor settings and
the trained neural network. Nothing in here assumes a number of legs.
"""

import json
import os

import mujoco
import numpy as np


def save_brain(path, *, xml, assets, meta, arrays, mean, std, layers):
  """Writes a brain file. `layers` is a list of (weights, bias)."""
  data = {f"asset:{k}": np.frombuffer(v, np.uint8) for k, v in assets.items()}
  data.update({f"model:{k}": np.asarray(v) for k, v in arrays.items()})
  for i, (w, b) in enumerate(layers):
    data[f"w{i}"] = np.asarray(w, np.float32)
    data[f"b{i}"] = np.asarray(b, np.float32)
  data["mean"] = np.asarray(mean, np.float32)
  data["std"] = np.asarray(std, np.float32)
  data["xml"] = np.array(xml)
  data["meta"] = np.array(json.dumps(meta))
  with open(path, "wb") as f:
    np.savez_compressed(f, **data)


class Brain:
  """One trained skill: senses in, motor targets out."""

  def __init__(self, z):
    self.meta = json.loads(str(z["meta"]))
    self.mean, self.std = z["mean"], z["std"]
    n = sum(k[0] == "w" and k[1:].isdigit() for k in z)
    self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]
    self.num_actions = self.layers[-1][1].size // 2
    self.scale = np.array(self.meta["action_scale"])
    self.routine = np.array(self.meta["routine"]) if "routine" in self.meta else None
    self.start()

  def start(self):
    self.last_action = np.zeros(self.num_actions, np.float32)
    self.phase, self.tick = 0.0, 0

  @property
  def finished(self):
    return self.routine is not None and self.tick >= len(self.routine) - 1

  def think(self, obs):
    """Runs the neural network."""
    x = (obs - self.mean) / self.std
    if self.meta.get("clip_senses"):
      x = np.clip(x, -10, 10)
    for w, b in self.layers[:-1]:
      x = x @ w + b
      x = x / (1 + np.exp(-np.clip(x, -60, 60)))  # "swish"
    w, b = self.layers[-1]
    return np.tanh((x @ w + b)[: self.num_actions])

  def mirrored(self, command):
    """Some brains only know moves to the left. Moves to the right are mirrored."""
    if "mirror_joints" not in self.meta:
      return False
    return command[1] < 0 if abs(command[1]) > 0.01 else command[2] < 0

  def mirror(self, x):
    n = len(x)
    return x[self.meta["mirror_joints"][:n]] * np.array(self.meta["mirror_signs"][:n])

  def sense(self, robot, command):
    d = robot.data
    down = d.site_xmat[robot.imu].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    clock = []
    if self.meta.get("gait_period"):  # Some brains walk to a steady beat.
      turn = 2 * np.pi * self.phase
      clock = np.array([np.sin(turn), np.cos(turn)]) * (np.linalg.norm(command) > 0.01)
    if self.routine is not None:  # A dancer knows the next steps.
      end = len(self.routine) - 1
      clock = np.concatenate([self.routine[min(self.tick + n, end)] for n in (0, 6)])
    speed, spin = d.sensor("local_linvel").data, d.sensor("gyro").data
    pose, rates, last = d.qpos[7:7 + robot.joints] - robot.default_pose, d.qvel[6:6 + robot.joints], self.last_action
    if self.mirrored(command):
      side, turned = np.array([1, -1, 1]), np.array([1, -1, -1])
      speed, spin, down = speed * side, spin * -side, down * side
      pose, rates, last = self.mirror(pose), self.mirror(rates), self.mirror(last)
      command = command * turned
      if self.meta.get("mirror_beat", True):  # Left and right half a cycle apart.
        clock = -np.asarray(clock)
    return np.concatenate([
        speed, spin, down, pose, rates, last, command, clock,
    ]).astype(np.float32)

  def targets(self, robot, command):
    """Where each motor should go next."""
    action = self.think(self.sense(robot, command))
    if self.mirrored(command):
      action = self.mirror(action)
    self.last_action = action
    if self.meta.get("gait_period"):
      moving = np.linalg.norm(command) > 0.01
      self.phase = (self.phase + robot.dt / self.meta["gait_period"]) % 1 if moving else 0.0
    base = robot.default_pose
    if self.routine is not None:
      base = self.routine[min(self.tick, len(self.routine) - 1)]
      self.tick += 1
    move = action * self.scale
    if move.size < base.size:
      move = np.concatenate([move, robot.arms])
    return base + move


SKILLS = ("getup", "dance")


class Robot:
  """The simulated robot, its walking brain and any extra skills it has learned."""

  def __init__(self, path, scenery=None):
    """`scenery` can add furniture and toys to the world before it is built."""
    z = self._read(path)
    self.walk = Brain(z)
    self.meta, self.think = self.walk.meta, self.walk.think
    self.mean = self.walk.mean
    # A brain trained on a plain stick figure gets its good looks from here.
    here = os.path.dirname(os.path.abspath(__file__))
    look = os.path.join(here, f"{self.meta.get('robot')}_look.npz")
    body = self._read(look) if os.path.exists(look) else z
    assets = {k[6:]: v.tobytes() for k, v in body.items() if k.startswith("asset:")}
    if scenery:
      spec = mujoco.MjSpec.from_string(str(body["xml"]), assets=assets)
      for key in list(spec.keys):  # Its pose is read below, from the plain robot.
        spec.delete(key)
      scenery(spec)
      self.model = spec.compile()
    else:
      self.model = mujoco.MjModel.from_xml_string(str(body["xml"]), assets)
    plain = mujoco.MjModel.from_xml_string(str(body["xml"]), assets) if scenery else self.model
    # Use exactly the motor settings the brain was trained with. The robot comes
    # first in the model, so anything added after it is left alone.
    for k, v in z.items():
      if k.startswith("model:"):
        getattr(self.model, k[6:])[:len(v)] = v
    self.model.opt.timestep = self.meta["sim_dt"]
    self.dt = self.meta["ctrl_dt"]
    self.substeps = round(self.dt / self.meta["sim_dt"])
    self.max_command = np.array(self.meta["max_command"])
    # Extra skills sit next to the walking brain, such as tripod_dance.npz.
    self.skills = {}
    for name in SKILLS:
      file = os.path.join(os.path.dirname(os.path.abspath(path)),
                          f"{self.meta.get('robot')}_{name}.npz")
      if os.path.exists(file):
        self.skills[name] = Brain(self._read(file))

    self.data = mujoco.MjData(self.model)
    home = plain.keyframe(self.meta["home_key"])
    self.home_qpos = home.qpos.copy()
    self.default_pose = self.home_qpos[7:].copy()
    self.joints = self.default_pose.size
    self.imu = self.model.site("imu").id
    self.num_actions = self.walk.num_actions
    self.arms = np.zeros(self.model.nu - self.num_actions)  # Joints the brain leaves alone.
    self.body = self.model.body(self.meta["root_body"]).id
    self.reset()

  @staticmethod
  def _read(path):
    with np.load(path, allow_pickle=False) as z:
      return {k: z[k] for k in z.files}

  def reset(self, x=0.0, y=0.0):
    mujoco.mj_resetData(self.model, self.data)
    self.data.qpos[:self.home_qpos.size] = self.home_qpos
    self.data.qpos[:2] = x, y
    self.data.ctrl[:] = self.default_pose
    self.use("walk")
    mujoco.mj_forward(self.model, self.data)

  def use(self, name):
    """Switches to a skill, or back to "walk"."""
    self.doing = name
    self.brain = self.walk if name == "walk" else self.skills[name]
    if name == "walk" and self.arms.size:  # Carry on from wherever the arms are.
      self.arms[:] = (self.data.ctrl - self.default_pose)[-self.arms.size:]
    self.brain.start()

  def sense(self, command):
    return self.brain.sense(self, command)

  def step(self, command):
    """Moves time forward by one decision.

    command = [forward m/s, left m/s, turn left rad/s].
    """
    command = np.clip(command, -self.max_command, self.max_command)
    if self.doing != "walk":
      command = np.zeros(3)
    self.data.ctrl[:] = self.brain.targets(self, command)
    for _ in range(self.substeps):
      mujoco.mj_step(self.model, self.data)

  @property
  def standing(self):
    """Upright and close to the pose that walking starts from."""
    legs = self.data.qpos[7:16] - self.default_pose[:9]
    return self.upright > 0.95 and np.abs(legs).max() < 0.25

  @property
  def upright(self):
    """1 when level, 0 when on its side, -1 when upside down."""
    return self.data.xmat[self.body][8]

  @property
  def speed(self):
    return float(np.hypot(*self.data.qvel[:2]))
