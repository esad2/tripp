"""Walking lessons for the three-legged, two-armed robot.

The brain moves the nine leg motors. The arms are posed at random during the
lessons, so the robot learns to keep its balance while somebody waves them.
"""

import os

import jax
import jax.numpy as jp
import mujoco
from ml_collections import config_dict
from mujoco import mjx
from mujoco_playground._src import mjx_env

HERE = os.path.dirname(os.path.abspath(__file__))
FEET = ("FL", "FR", "B")
LEGS, ARMS = 9, 4
# The walking rhythm: front left, back, front right. Lifting a foot tips the
# robot towards it, so each foot swings once and the tipping evens out.
SWINGS = jp.array([0.0, 2 / 3, 1 / 3])  # When in the cycle each foot starts.
LIFT = jp.array([1.0, 1.0, 0.7])  # The back foot is harder to lift.
# The robot is the same left and right, so the brain only learns one side.
# For the other side it sees the world in a mirror, and its moves are mirrored.
# These say which joint each joint swaps with, and whether it changes direction.
MIRROR_JOINTS = (3, 4, 5, 0, 1, 2, 6, 7, 8, 11, 12, 9, 10)
MIRROR_SIGNS = (-1, 1, 1, -1, 1, 1, -1, 1, 1, 1, 1, 1, 1)


def swing_height(phase, height):
  """How high each foot should be at this moment of the rhythm (0 to 1)."""
  into = ((phase - SWINGS) % 1) * 3  # 0 to 1 while the foot swings.
  return height * LIFT * jp.sin(jp.pi * jp.clip(into, 0, 1))


def default_config():
  return config_dict.create(
      ctrl_dt=0.02, sim_dt=0.004, episode_length=1000, action_repeat=1,
      action_scale=0.4,
      command_config=config_dict.create(a=[0.35, 0.2, 1.0], b=[0.9, 0.6, 0.6]),
      noise=config_dict.create(linvel=0.05, gyro=0.2, gravity=0.05,
                               joint_pos=0.03, joint_vel=0.5),
      kick=0.25,  # m/s
      scales=config_dict.create(
          tracking_lin_vel=3.0, tracking_ang_vel=1.5, off_command=-1.0, upright=2.0, lin_vel_z=-1.0,
          ang_vel_xy=-0.03, orientation=-3.0, pose=0.3, stand_still=-0.7,
          termination=-1.0, joint_limits=-1.0, overload=-0.04, energy=-0.004,
          action_rate=-0.01, feet_slip=-1.5, lift=3.0, stance=-0.5),
      foot_height=0.025, gait_period=0.45,
      impl="warp", naconmax=4 * 8192, njmax=48,
  )


class Tripod(mjx_env.MjxEnv):

  def __init__(self, config, config_overrides=None):
    super().__init__(config, config_overrides)
    self._xml_path = os.path.join(HERE, "tripod.xml")
    m = mujoco.MjModel.from_xml_path(self._xml_path)
    m.opt.timestep = config.sim_dt
    self._mj_model = m
    self._mjx_model = mjx_env.put_model(m, impl=config.impl) if hasattr(
        mjx_env, "put_model") else mjx.put_model(m, impl=config.impl)
    self._home = jp.array(m.keyframe("home").qpos)
    self._rest = self._home[7:]
    self._low, self._high = jp.array(m.jnt_range[1:].T)
    self._imu = m.site("imu").id
    self._feet = jp.array([m.geom(f"foot_{f}").id for f in FEET])
    self._radius = float(m.geom("foot_B").size[0])
    self._cmd_a = jp.array(config.command_config.a)
    self._cmd_b = jp.array(config.command_config.b)

  xml_path = property(lambda self: self._xml_path)
  action_size = property(lambda self: LEGS)
  mj_model = property(lambda self: self._mj_model)
  mjx_model = property(lambda self: self._mjx_model)

  def _sensor(self, data, name):
    return mjx_env.get_sensor_data(self._mj_model, data, name)

  def _mirrored(self, command):
    """Is this a move to the right? Those are done as mirrored moves to the left."""
    sideways = jp.abs(command[1]) > 0.01
    return jp.where(sideways, command[1] < 0, command[2] < 0)

  def _mirror_joints(self, x):
    n = x.shape[0]
    return x[jp.array(MIRROR_JOINTS[:n])] * jp.array(MIRROR_SIGNS[:n])

  def _new_command(self, rng):
    k1, k2, k3 = jax.random.split(rng, 3)
    cmd = jax.random.uniform(k1, (3,), minval=-self._cmd_a, maxval=self._cmd_a)
    cmd *= jax.random.bernoulli(k2, self._cmd_b, (3,))
    return cmd * jax.random.bernoulli(k3, 0.9)

  def _new_arms(self, rng):
    k1, k2 = jax.random.split(rng)
    pose = jax.random.uniform(k1, (ARMS,), minval=jp.array([-0.5, 0.0] * 2),
                              maxval=jp.array([2.8, 1.4] * 2))
    return pose * jax.random.bernoulli(k2, 0.5, (2,)).repeat(2)

  def reset(self, rng):
    rng, k1, k2, k3, k4, k5 = jax.random.split(rng, 6)
    yaw = jax.random.uniform(k1, minval=-jp.pi, maxval=jp.pi)
    qpos = self._home.at[3:7].set(
        jp.array([jp.cos(yaw / 2), 0, 0, jp.sin(yaw / 2)]))
    qpos = qpos.at[7:7 + LEGS].add(
        jax.random.uniform(k2, (LEGS,), minval=-0.1, maxval=0.1))
    qpos = qpos.at[2].add(0.01)
    qvel = jp.zeros(self._mj_model.nv).at[:6].set(
        jax.random.uniform(k3, (6,), minval=-0.15, maxval=0.15))
    data = mjx_env.make_data(
        self._mj_model, qpos=qpos, qvel=qvel, ctrl=qpos[7:],
        impl=self._mjx_model.impl.value, naconmax=self._config.naconmax,
        njmax=self._config.njmax)
    data = mjx.forward(self._mjx_model, data)
    info = {
        "rng": rng, "command": self._new_command(k4),
        "arm_goal": self._new_arms(k5), "arms": jp.zeros(ARMS),
        "until_command": jp.array(150), "until_kick": jp.array(200),
        "last_act": jp.zeros(LEGS), "phase": jp.zeros(()),
        "last_contact": jp.zeros(3, bool),
    }
    metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.scales}
    zero = jp.zeros(())
    return mjx_env.State(data, self._obs(data, info), zero, zero, metrics, info)

  def step(self, state, action):
    cfg, info = self._config, state.info
    info["rng"], k1, k2, k3, k4, k5 = jax.random.split(info["rng"], 6)

    action = jp.where(self._mirrored(info["command"]), self._mirror_joints(action), action)

    # Now and then something bumps into the robot.
    kicked = info["until_kick"] <= 0
    push = jax.random.uniform(k1, (2,), minval=-cfg.kick, maxval=cfg.kick)
    data = state.data
    data = data.replace(qvel=data.qvel.at[:2].add(push * kicked))
    info["until_kick"] = jp.where(
        kicked, jax.random.randint(k2, (), 100, 300), info["until_kick"] - 1)

    info["arms"] += jp.clip(info["arm_goal"] - info["arms"], -0.06, 0.06)
    target = self._rest + jp.concatenate([action * cfg.action_scale, info["arms"]])
    data = mjx_env.step(self._mjx_model, data, target, self.n_substeps)

    contact = jp.array([self._sensor(data, f"{f}_floor_found")[0] > 0 for f in FEET])
    moving = jp.linalg.norm(info["command"]) > 0.01
    info["phase"] = jp.where(moving, (info["phase"] + self.dt / cfg.gait_period) % 1, 0.0)

    up = self._sensor(data, "upvector")
    done = (up[2] < 0.6) | (data.site_xpos[self._imu, 2] < 0.11)
    terms = self._rewards(data, action, info, up, done, contact)
    terms = {k: v * cfg.scales[k] for k, v in terms.items()}
    reward = jp.clip(sum(terms.values()) * self.dt, 0.0, 1e4)

    info["last_act"] = action
    info["last_contact"] = contact
    change = info["until_command"] <= 0
    info["command"] = jp.where(change, self._new_command(k3), info["command"])
    info["arm_goal"] = jp.where(change, self._new_arms(k4), info["arm_goal"])
    info["until_command"] = jp.where(
        change, jax.random.randint(k5, (), 100, 350), info["until_command"] - 1)
    for k, v in terms.items():
      state.metrics[f"reward/{k}"] = v
    return state.replace(data=data, obs=self._obs(data, info), reward=reward,
                         done=done.astype(reward.dtype))

  def _obs(self, data, info):
    noise = self._config.noise
    clean = {
        "linvel": self._sensor(data, "local_linvel"),
        "gyro": self._sensor(data, "gyro"),
        "gravity": data.site_xmat[self._imu].T @ jp.array([0.0, 0.0, -1.0]),
        "joint_pos": data.qpos[7:] - self._rest,
        "joint_vel": data.qvel[6:],
    }
    noisy = {}
    for k, v in clean.items():
      info["rng"], key = jax.random.split(info["rng"])
      noisy[k] = v + noise[k] * jax.random.uniform(key, v.shape, minval=-1, maxval=1)
    turn = 2 * jp.pi * info["phase"]
    clock = jp.array([jp.sin(turn), jp.cos(turn)]) * (jp.linalg.norm(info["command"]) > 0.01)
    foot_z = data.geom_xpos[self._feet, 2]

    def view(flip):
      vec = jp.array([1.0, -1.0, 1.0]) if flip else jp.ones(3)
      joints = self._mirror_joints if flip else (lambda x: x)
      feet = jp.array([1, 0, 2]) if flip else jp.arange(3)
      arms = jp.array([2, 3, 0, 1]) if flip else jp.arange(4)
      senses = lambda s: [s["linvel"] * vec, s["gyro"] * (-vec if flip else vec),
                          s["gravity"] * vec, joints(s["joint_pos"]), joints(s["joint_vel"])]
      turned = jp.array([1.0, -1.0, -1.0]) if flip else jp.ones(3)
      state = jp.hstack(senses(noisy) + [
          joints(info["last_act"]), info["command"] * turned, clock])
      extra = jp.hstack(senses(clean) + [
          joints(data.actuator_force), info["last_contact"][feet], foot_z[feet],
          data.site_xpos[self._imu, 2], info["arm_goal"][arms]])
      return {"state": state, "privileged_state": jp.hstack([state, extra])}

    return jax.tree_util.tree_map(
        lambda a, b: jp.where(self._mirrored(info["command"]), a, b), view(True), view(False))

  def _rewards(self, data, action, info, up, done, contact):
    cmd = info["command"]
    moving = jp.linalg.norm(cmd) > 0.01
    vel, gyro = self._sensor(data, "local_linvel"), self._sensor(data, "gyro")
    legs, leg_vel = data.qpos[7:7 + LEGS], data.qvel[6:6 + LEGS]
    force = data.actuator_force[:LEGS]
    foot_vel = jp.stack([self._sensor(data, f"{f}_vel") for f in FEET])
    foot_z = data.geom_xpos[self._feet, 2] - self._radius
    want_z = swing_height(info["phase"], self._config.foot_height)
    want_z = jp.where(self._mirrored(cmd), want_z[jp.array([1, 0, 2])], want_z)
    low, high = self._low[:LEGS] * 0.95, self._high[:LEGS] * 0.95
    return {
        "tracking_lin_vel": jp.exp(-jp.sum(((cmd[:2] - vel[:2]) / self._cmd_a[:2]) ** 2) / 0.33),
        "tracking_ang_vel": jp.exp(-(cmd[2] - gyro[2]) ** 2 / 0.2),
        # Ignoring any part of the command always costs something.
        "off_command": jp.sum(jp.abs(cmd - jp.array([vel[0], vel[1], gyro[2]])) / self._cmd_a),
        "upright": 1.0 - done,
        "lin_vel_z": vel[2] ** 2,
        "ang_vel_xy": jp.sum(gyro[:2] ** 2),
        "orientation": jp.sum(up[:2] ** 2),
        "pose": jp.exp(-jp.sum(legs ** 2)),
        "stand_still": jp.sum(jp.abs(legs)) * ~moving,
        "termination": done,
        "joint_limits": jp.sum(jp.maximum(low - legs, 0) + jp.maximum(legs - high, 0)),
        # The motors can only hold about 0.98 N m for long.
        "overload": jp.sum(jp.maximum(jp.abs(force) - 0.98, 0) ** 2),
        "energy": jp.sum(jp.abs(force * leg_vel)),
        "action_rate": jp.sum((action - info["last_act"]) ** 2),
        "feet_slip": jp.sum(jp.sqrt(jp.sum(foot_vel[:, :2] ** 2, -1) + 1e-6) * contact) * moving,
        # Standing still earns nothing here: only a foot lifted on the beat counts.
        "lift": jp.sum(jp.clip(jp.minimum(foot_z, want_z), 0)) / self._config.foot_height * moving,
        "stance": jp.sum(~contact & (want_z <= 0)) * moving,
    }


def randomize(model, rng):
  """Every simulated robot is built a little differently."""
  @jax.vmap
  def one(rng):
    keys = jax.random.split(rng, 8)
    u = lambda k, shape, lo, hi: jax.random.uniform(k, shape, minval=lo, maxval=hi)
    kp = u(keys[0], (model.nu,), 0.75, 1.25)
    return {
        "geom_friction": model.geom_friction.at[0, 0].set(u(keys[1], (), 0.5, 1.1)),
        "body_mass": model.body_mass * u(keys[2], (model.nbody,), 0.85, 1.15),
        "body_ipos": model.body_ipos.at[1].add(u(keys[3], (3,), -0.008, 0.008)),
        "dof_damping": model.dof_damping.at[6:].multiply(u(keys[4], (model.nu,), 0.75, 1.3)),
        "dof_armature": model.dof_armature.at[6:].multiply(u(keys[5], (model.nu,), 0.7, 1.3)),
        "dof_frictionloss": model.dof_frictionloss.at[6:].multiply(u(keys[6], (model.nu,), 0.5, 2.0)),
        "actuator_gainprm": model.actuator_gainprm.at[:, 0].multiply(kp),
        "actuator_biasprm": model.actuator_biasprm.at[:, 1].multiply(kp),
    }

  new = one(rng)
  axes = jax.tree_util.tree_map(lambda _: None, model)
  return model.tree_replace(new), axes.tree_replace({k: 0 for k in new})
