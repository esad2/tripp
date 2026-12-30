"""Trains the three-legged robot on an ordinary processor (no graphics card).

python practice.py walk --minutes 40 --out tripod_brain.npz
Stops cleanly at any time and carries on from the last save with --resume.
"""

import argparse
import os
import pickle
import time

import jax
import jax.numpy as jp
import numpy as np
import optax

import lessons
import more
import ball
from robot import save_brain

GAE, CLIP = 0.95, 0.2


def init_net(rng, sizes, last):
  layers = []
  for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
    w = np.linalg.qr(rng.normal(size=(max(a, b), min(a, b))))[0]
    w = w if a >= b else w.T
    layers.append((jp.array(w * (last if i == len(sizes) - 2 else 1.4), jp.float32), jp.zeros(b)))
  return layers


def net(layers, x):
  for w, b in layers[:-1]:
    x = jax.nn.swish(x @ w + b)
  return x @ layers[-1][0] + layers[-1][1]


def logp(raw, mean, logstd):
  return jp.sum(-0.5 * ((raw - mean) / jp.exp(logstd))**2 - logstd - 0.919, -1)


@jax.jit
def act(p, o, key):
  mean = net(p["pi"], o)
  raw = mean + jp.exp(p["std"]) * jax.random.normal(key, mean.shape)
  return raw, mean, logp(raw, mean, p["std"])


value = jax.jit(lambda p, x: net(p["v"], x)[:, 0])


def loss_fn(p, b, entropy):
  mean = net(p["pi"], b["o"])
  std = jp.clip(p["std"], -3.0, 0.0)
  lp = logp(b["raw"], mean, std)
  ratio = jp.exp(lp - b["lp"])
  gain = jp.minimum(ratio * b["adv"], jp.clip(ratio, 1 - CLIP, 1 + CLIP) * b["adv"])
  v = net(p["v"], b["x"])[:, 0]
  kl = jp.mean(jp.sum(std - b["std"] + (jp.exp(2 * b["std"]) + (b["mean"] - mean)**2)
                      / (2 * jp.exp(2 * std)) - 0.5, -1))
  # Keep raw outputs in tanh's useful range.
  wide = jp.mean(jp.clip(jp.abs(mean) - 2.0, 0)**2)
  return (-jp.mean(gain) + 0.5 * jp.mean((v - b["ret"])**2) - entropy * jp.sum(std)
          + 0.01 * wide), kl


tx = optax.chain(optax.clip_by_global_norm(1.0), optax.inject_hyperparams(optax.adam)(learning_rate=3e-4))


@jax.jit
def update(p, opt, b, entropy, lr):
  opt[1].hyperparams["learning_rate"] = lr
  (_, kl), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b, entropy)
  up, opt = tx.update(g, opt)
  p = optax.apply_updates(p, up)
  p["std"] = jp.clip(p["std"], -3.0, 0.0)
  return p, opt, kl


class Norm:
  def __init__(self, n):
    self.mean, self.var, self.count = np.zeros(n), np.ones(n), 1e-3

  def add(self, x):
    m, v, n = x.mean(0), x.var(0), len(x)
    d, t = m - self.mean, self.count + n
    self.var = (self.var * self.count + v * n + d**2 * self.count * n / t) / t
    self.mean, self.count = self.mean + d * n / t, t

  def __call__(self, x):
    return np.clip((x - self.mean) / np.sqrt(self.var + 1e-6), -10, 10).astype(np.float32)


def export(path, env, p, norm):
  layers = [(np.asarray(w), np.asarray(b)) for w, b in p["pi"]]
  w, b = layers[-1]  # The file format keeps room for the spread, which driving ignores.
  layers[-1] = (np.hstack([w, 0 * w]), np.hstack([b, 0 * b]))
  m = env.m
  with open(os.path.join(lessons.HERE, "tripod_full.xml")) as f:
    xml = f.read()
  save_brain(path + ".tmp", xml=xml, assets={}, mean=norm.mean, std=np.sqrt(norm.var + 1e-6),
             layers=layers, arrays={k: getattr(m, k) for k in
                                    ("dof_damping", "actuator_gainprm", "actuator_biasprm")},
             meta=dict(robot="tripod", ctrl_dt=lessons.DT, sim_dt=m.opt.timestep,
                       action_scale=np.asarray(env.scale).tolist(), home_key="home",
                       root_body="Body", clip_senses=True, **env.meta))
  os.replace(path + ".tmp", path)


def main():
  a = argparse.ArgumentParser()
  a.add_argument("lesson")
  a.add_argument("--minutes", type=float, default=30)
  a.add_argument("--out", required=True)
  a.add_argument("--resume", action="store_true")
  a.add_argument("--envs", type=int, default=2048)
  a.add_argument("--unroll", type=int, default=24)
  a.add_argument("--gamma", type=float, default=0.97)
  a.add_argument("--entropy", type=float, default=0.003)
  a.add_argument("--epochs", type=int, default=4)
  a.add_argument("--std", type=float, default=-0.7)
  a = a.parse_args()
  env = getattr(ball, a.lesson, None) or getattr(more, a.lesson, None) or getattr(lessons, a.lesson)
  env = env(a.envs, seed=int(time.time()) % 9999)
  o, x = env.obs()
  save = a.out + ".progress"
  if a.resume and os.path.exists(save):
    with open(save, "rb") as f:
      p, opt, on, xn, lr, total = pickle.load(f)
    p, opt = jax.tree_util.tree_map(jp.asarray, (p, opt))
  else:
    rng = np.random.default_rng(0)
    p = {"pi": init_net(rng, [o.shape[1], 256, 128, 128, env.actions], 0.01),
         "v": init_net(rng, [x.shape[1], 256, 128, 128, 1], 1.0),
         "std": jp.full(env.actions, a.std)}
    opt, on, xn, lr, total = tx.init(p), Norm(o.shape[1]), Norm(x.shape[1]), 3e-4, 0
    on.add(o), xn.add(x)
  key = jax.random.PRNGKey(int(time.time()))
  start = shown = time.time()
  T, N = a.unroll, a.envs
  tally, falls, seen, length = {}, 0, 0, 0
  rng = np.random.default_rng()

  def keep():
    with open(save + ".tmp", "wb") as f:
      pickle.dump((jax.device_get(p), jax.device_get(opt), on, xn, lr, total), f)
    os.replace(save + ".tmp", save)
    export(a.out, env, jax.device_get(p), on)

  while time.time() - start < a.minutes * 60:
    B = {k: [] for k in ("o", "x", "raw", "mean", "lp", "r", "d", "v")}
    rawo, rawx = [], []
    for _ in range(T):
      no, nx = on(o), xn(x)
      key, k = jax.random.split(key)
      raw, mean, lp = (np.asarray(q) for q in act(p, no, k))
      v = np.asarray(value(p, nx))
      r, done = env.step(np.tanh(raw).astype(float))
      late = env.age >= env.episode
      rawo.append(o), rawx.append(x)
      o2, x2 = env.obs()
      if late.any():  # Time ran out, which is not the robot's fault.
        r = r + a.gamma * np.where(late & ~done, np.asarray(value(p, xn(x2))), 0)
      over = done | late
      if over.any():
        env.reset(np.flatnonzero(over))
        o2, x2 = env.obs()
      for n, q in zip(B, (no, nx, raw, mean, lp, r, over, v)):
        B[n].append(q)
      o, x = o2, x2
      falls += done.sum()
      seen += N
      for n, q in env.terms.items():
        tally[n] = tally.get(n, 0) + q.mean()
    tally["_n"] = tally.get("_n", 0) + T
    B = {k: np.stack(v).astype(np.float32) for k, v in B.items()}
    last, adv = np.asarray(value(p, xn(x))), np.zeros((T, N), np.float32)
    g = 0
    for t in reversed(range(T)):
      nxt = last if t == T - 1 else B["v"][t + 1]
      d = B["r"][t] + a.gamma * nxt * (1 - B["d"][t]) - B["v"][t]
      adv[t] = g = d + a.gamma * GAE * (1 - B["d"][t]) * g
    flat = {k: B[k].reshape(T * N, *B[k].shape[2:]) for k in ("o", "x", "raw", "mean", "lp")}
    flat["ret"] = (adv + B["v"]).reshape(-1)
    flat["adv"] = ((adv - adv.mean()) / (adv.std() + 1e-8)).reshape(-1)
    std = np.asarray(p["std"])
    size = T * N // 8
    for _ in range(a.epochs):
      order = rng.permutation(T * N)
      for i in range(8):
        j = order[i * size:(i + 1) * size]
        b = {k: v[j] for k, v in flat.items()}
        b["std"] = std
        p, opt, kl = update(p, opt, b, a.entropy, lr)
      kl = float(kl)
      lr = float(np.clip(lr / 1.3 if kl > 0.02 else lr * 1.3 if kl < 0.007 else lr, 5e-5, 1e-3))
    total += T * N
    # Keep early versions, so the clumsy first tries can be filmed later.
    name = os.path.basename(a.out)[:-4]
    step = next((m for m in (0.3e6, 0.5e6, 0.9e6, 1.5e6, 2.6e6) if total - T * N < m <= total), None)
    if step or total // 8_000_000 != (total - T * N) // 8_000_000:
      os.makedirs("early", exist_ok=True)
      export(f"early/{name}_{total / 1e6:06.1f}M.npz", env, jax.device_get(p), on)
    for z in rawo[::4]:
      on.add(z)
    for z in rawx[::4]:
      xn.add(z)
    if time.time() - shown > 45:
      shown = time.time()
      n = tally.pop("_n")
      print(f"{(shown - start) / 60:5.1f} min {total / 1e6:6.1f}M  reward/s {B['r'].mean() * 50:5.2f}  "
            f"falls/robot-min {falls / seen * 3000:5.2f}  std {np.exp(std).mean():.2f} lr {lr:.0e}  "
            + " ".join(f"{k}={v / n:.2f}" for k, v in tally.items()), flush=True)
      tally, falls, seen = {}, 0, 0
      keep()
  keep()
  print("Done.")


if __name__ == "__main__":
  main()
