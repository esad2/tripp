"""Teaches the robot to walk, saving its brain at every progress check."""

import argparse
import functools
import os
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

import jax
import mujoco
import numpy as np
import warp
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import registry, wrapper
from mujoco_playground._src.locomotion.go1.base import get_assets
from mujoco_playground.config import locomotion_params

from robot import save_brain

GO1 = "Go1JoystickFlatTerrain"


def load_env(robot, impl, num_envs):
  if robot == "go1":
    cfg = registry.get_default_config(GO1)
  else:
    import tripod
    cfg = tripod.default_config()
  cfg.impl = impl
  cfg.naconmax = 4 * num_envs
  warp.config.quiet = True
  env = registry.load(GO1, config=cfg) if robot == "go1" else tripod.Tripod(cfg)
  if impl == "warp":
    # The solver is meant to stop early here; silence the warning about it.
    from mujoco.mjx.warp import mujoco_warp as mjw
    quiet = ~(mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS)
    env._mjx_model = env._mjx_model.tree_replace(
        {"opt._impl.warn_overflow": env._mjx_model.opt._impl.warn_overflow & quiet})
  return env


def flat_model(env):
  """The robot and its floor as one XML text plus the mesh files it uses."""
  if env.action_size != env.mj_model.nu:  # The tripod is a single file already.
    with open(env.xml_path) as f:
      return f.read(), {}
  assets = get_assets()
  with open(env.xml_path) as f:
    spec = mujoco.MjSpec.from_string(f.read(), include=assets, assets=assets)
  for tex in spec.textures:
    if tex.name == "groundplane":
      tex.rgb1, tex.rgb2 = [0.16, 0.19, 0.24], [0.20, 0.23, 0.29]
      tex.markrgb = [0.36, 0.42, 0.52]
    elif tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
      tex.rgb1, tex.rgb2 = [0.45, 0.55, 0.68], [0.10, 0.12, 0.16]
  for mat in spec.materials:
    if mat.name == "dark":  # The robot itself: make it stand out.
      mat.rgba = [0.80, 0.46, 0.22, 1]
  spec.compile()
  xml = spec.to_xml()
  meshes = {os.path.basename(m.file) for m in spec.meshes}
  return xml, {k: assets[k] for k in meshes}


def export(path, env, mean, std, layers):
  robot = "go1" if env.mj_model.nkey > 1 else "tripod"
  m, cfg = env.mj_model, env._config
  xml, assets = flat_model(env)
  mirror = {}
  if robot == "tripod":
    from tripod import MIRROR_JOINTS, MIRROR_SIGNS
    mirror = dict(mirror_joints=MIRROR_JOINTS, mirror_signs=MIRROR_SIGNS, mirror_beat=False)
  save_brain(
      path, xml=xml, assets=assets, mean=mean, std=std, layers=layers,
      arrays={k: getattr(m, k) for k in
              ("dof_damping", "actuator_gainprm", "actuator_biasprm")},
      meta=dict(robot=robot, ctrl_dt=cfg.ctrl_dt, sim_dt=cfg.sim_dt,
                action_scale=cfg.action_scale, home_key="home",
                root_body=m.body(1).name, gait_period=cfg.get("gait_period"),
                **mirror, max_command=list(cfg.command_config.a)))


def export_brax(path, env, params):
  norm, policy = params[0], params[1]["params"]
  if "MLP_0" in policy:
    policy = policy["MLP_0"]
  layers = [(policy[f"hidden_{i}"]["kernel"], policy[f"hidden_{i}"]["bias"])
            for i in range(len(policy))]
  export(path, env, norm.mean["state"], norm.std["state"], layers)


def warp_works(robot):
  """Tries the fast physics engine in a separate process, in case it crashes."""
  code = (f"import jax, train; e = train.load_env({robot!r}, 'warp', 8);"
          "s = jax.jit(jax.vmap(e.reset))(jax.random.split(jax.random.PRNGKey(0), 8));"
          "s = jax.jit(jax.vmap(e.step))(s, jax.numpy.zeros((8, e.action_size)));"
          "assert not bool(jax.numpy.isnan(s.reward).any())")
  here = os.path.dirname(os.path.abspath(__file__))
  result = subprocess.run([sys.executable, "-c", code], cwd=here,
                          capture_output=True, text=True)
  if result.returncode:
    print("Fast engine not available, using the standard one. Reason:",
          (result.stderr.strip() or "unknown").splitlines()[-1][:200])
  return result.returncode == 0


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--robot", choices=("go1", "tripod"), default="go1")
  p.add_argument("--steps", type=float, default=100e6)
  p.add_argument("--out", default="my_brain.npz")
  p.add_argument("--impl", choices=("auto", "warp", "jax"), default="auto")
  p.add_argument("--checks", type=int, default=10)
  p.add_argument("--small", action="store_true", help="tiny run, for testing")
  p.add_argument("--details", action="store_true", help="show each part of the score")
  p.add_argument("--allow-cpu", action="store_true")
  args = p.parse_args()

  if jax.default_backend() != "gpu" and not args.allow_cpu:
    sys.exit("No GPU found. In Colab choose Runtime > Change runtime type > "
             "T4 GPU, then run every step again from the top.")
  if args.impl == "auto":
    args.impl = "warp" if warp_works(args.robot) else "jax"

  cfg = dict(locomotion_params.brax_ppo_config(GO1))
  cfg.update(num_timesteps=int(args.steps), num_evals=args.checks + 1)
  if args.small:
    cfg.update(num_envs=256, batch_size=64, num_minibatches=8,
               num_eval_envs=16, num_resets_per_eval=1)
  nets = functools.partial(ppo_networks.make_ppo_networks,
                           **cfg.pop("network_factory"))
  env = load_env(args.robot, args.impl, cfg["num_envs"])
  if args.robot == "go1":
    randomizer = registry.get_domain_randomizer(GO1)
  else:
    from tripod import randomize as randomizer
  start = {}

  def progress(step, metrics):
    now = time.time()
    if step == 0:
      start["t"] = now
      print("Ready. The first check is the slowest. Scores start near 0.\n", flush=True)
    score = float(metrics["eval/episode_reward"])
    alive = float(metrics["eval/avg_episode_length"]) * env.dt
    line = f"{step / 1e6:7.1f}M steps   score {score:6.2f}   stays up {alive:4.1f} of 20 s"
    if step:
      left = (now - start["t"]) / step * max(cfg["num_timesteps"] - step, 0) / 60
      line += f"   about {left:.0f} min left"
    print(line, flush=True)
    if args.details:
      print("   ", {k.split("/")[-1]: round(float(v), 2) for k, v in metrics.items()
                    if k.startswith("eval/episode_reward/") and not k.endswith("_std")}, flush=True)

  def checkpoint(step, make_policy, params):
    if step:
      export_brax(args.out + ".tmp", env, jax.device_get(params))
      os.replace(args.out + ".tmp", args.out)
      print(f"          brain saved to {args.out}", flush=True)

  print(f"Training on {jax.devices()[0].device_kind}, {args.impl} physics, "
        f"{cfg['num_envs']} robots at once. Setting up takes a few minutes...", flush=True)
  make_policy, params, _ = ppo.train(
      environment=env, eval_env=load_env(args.robot, args.impl, cfg.get("num_eval_envs", 128)),
      wrap_env_fn=wrapper.wrap_for_brax_training, network_factory=nets,
      randomization_fn=randomizer,
      progress_fn=progress, policy_params_fn=checkpoint, **cfg)

  # Check the saved brain gives the same answers as the network just trained.
  from robot import Robot
  export_brax(args.out, env, jax.device_get(params))
  bot = Robot(args.out)
  obs = np.random.default_rng(0).normal(size=bot.mean.shape).astype(np.float32)
  batch = {"state": obs, "privileged_state":
           np.zeros(env.observation_size["privileged_state"], np.float32)}
  want, _ = make_policy(params, deterministic=True)(batch, jax.random.PRNGKey(0))
  gap = float(np.abs(np.asarray(want) - bot.think(obs)).max())
  assert gap < 1e-3, f"saved brain differs from the trained one by {gap}"
  print("\nDone. The saved brain matches the trained one.")


if __name__ == "__main__":
  main()
