"""Practice for the steering brain: a flat, fast copy of the town.

Tripp is a circle that answers commands the way the real walking brain does
(measured in MuJoCo), among moving people and cars that do NOT stop for it.
Learns by trial and error (PPO). Needs: pip install jax optax
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

import town_map as T
from navigator import BEAMS, EVERY, MEMORY, RANGE, SMOOTH, command, senses

N, STEPS, DT, BODY = 512, 64, 0.02 * EVERY, 0.11
# How fast the real walking brain goes for each command, measured in MuJoCo.
_R = np.load("walk_response.npz")
FWD, TURN, TABLE = _R["F"], _R["W"], _R["T"]


def response(forward, turn):
  i = np.clip(np.searchsorted(FWD, forward) - 1, 0, len(FWD) - 2)
  j = np.clip(np.searchsorted(TURN, turn) - 1, 0, len(TURN) - 2)
  a = ((forward - FWD[i]) / (FWD[i + 1] - FWD[i]))[:, None]
  b = ((turn - TURN[j]) / (TURN[j + 1] - TURN[j]))[:, None]
  return ((1 - a) * (1 - b) * TABLE[i, j] + a * (1 - b) * TABLE[i + 1, j]
          + (1 - a) * b * TABLE[i, j + 1] + a * b * TABLE[i + 1, j + 1])
MOVERS = 8  # per practice town: 5 people and 3 cars (a car is 2 circles).
W = np.array(T.WALLS, np.float32)
P = np.array(T.POSTS, np.float32)
A, AB = W[:, :2], W[:, 2:] - W[:, :2]
NODE_NAMES = list(T.NODES)
NODE_XY = np.array([T.NODES[n] for n in NODE_NAMES])
NEXT = [[NODE_NAMES.index(m) for m in T.LINKS[n]] for n in NODE_NAMES]


class Practice:

  def __init__(self, n, seed=0):
    self.n, self.rng = n, np.random.default_rng(seed)
    self.pos, self.heading = np.zeros((n, 2)), np.zeros(n)
    self.vel = np.zeros((n, 3))          # forward, sideways, turn
    self.gain = np.zeros((n, 3))
    self.goal, self.prev = np.zeros(n, int), np.zeros(n, int)
    self.age = np.zeros(n, int)
    self.people, self.pv = np.zeros((n, 5, 2)), np.zeros((n, 5, 2))
    self.cars, self.cv = np.zeros((n, 3, 2)), np.zeros((n, 3, 2))
    self.memory = np.zeros((n, MEMORY + 1, len(BEAMS)))
    self.last = np.zeros((n, 2))
    self.count = dict(arrived=0, person=0, car=0, wall=0, late=0)
    self.reset(np.arange(n))

  def spawn_people(self, rows, which):
    k = len(rows)
    r = self.rng
    ang, far = r.uniform(0, 2 * np.pi, k), r.uniform(0.45, 1.4, k)
    at = self.pos[rows] + far[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)
    aim = self.pos[rows] + r.normal(0, 0.25, (k, 2)) - at
    aim /= np.linalg.norm(aim, axis=1, keepdims=True)
    self.people[rows, which] = at
    self.pv[rows, which] = aim * (r.uniform(0, 0.12, (k, 1)) * (r.random((k, 1)) > 0.2))

  def spawn_cars(self, rows, which, anywhere=False):
    k, r = len(rows), self.rng
    axis, way = r.integers(0, 2, k), r.choice([-1.0, 1.0], k)
    at, v = np.zeros((k, 2)), np.zeros((k, 2))
    i = np.arange(k)
    at[i, axis] = -way * (r.uniform(-1.5, 2.2, k) if anywhere else 2.2)
    at[i, 1 - axis] = np.where(axis == 1, way, -way) * T.LANE
    v[i, axis] = way * r.uniform(0.08, 0.25, k)
    bad = np.linalg.norm(at - self.pos[rows], axis=1) < 0.5
    at[bad] = at[bad] - np.sign(v[bad]) * 1.0
    self.cars[rows, which], self.cv[rows, which] = at, v

  def reset(self, rows):
    r, k = self.rng, len(rows)
    node = r.integers(0, len(NODE_XY), k)
    self.pos[rows] = NODE_XY[node] + r.normal(0, 0.04, (k, 2))
    self.prev[rows] = node
    self.goal[rows] = [r.choice(NEXT[i]) for i in node]
    self.heading[rows] = r.uniform(-np.pi, np.pi, k)
    self.vel[rows], self.last[rows], self.age[rows] = 0, 0, 0
    self.gain[rows] = r.uniform(0.75, 1.3, (k, 3))
    for i in range(5):
      self.spawn_people(rows, i)
    for i in range(3):
      self.spawn_cars(rows, i, anywhere=True)
    self.memory[rows] = self.look(rows)[:, None]

  def circles(self, rows):
    """Everything round: (k, m, 2) centres and (m,) radii."""
    k = len(rows)
    step = np.where(np.abs(self.cv[rows]) > 0, 0.07, 0) * np.sign(self.cv[rows])
    posts = np.broadcast_to(P[:, :2], (k, len(P), 2))
    xy = np.concatenate([self.people[rows], self.cars[rows] + step,
                         self.cars[rows] - step, posts], 1)
    return xy, np.concatenate([np.full(5, 0.055), np.full(6, 0.08), P[:, 2]])

  def look(self, rows):
    pos = self.pos[rows]
    ang = self.heading[rows][:, None] + BEAMS
    d = np.stack([np.cos(ang), np.sin(ang)], -1)                  # (k, beams, 2)
    # Walls.
    cross = d[..., None, 0] * AB[:, 1] - d[..., None, 1] * AB[:, 0]
    cross = np.where(np.abs(cross) < 1e-9, 1e-9, cross)
    off = (A - pos[:, None])[:, None]                             # (k, 1, walls, 2)
    t = (off[..., 0] * AB[:, 1] - off[..., 1] * AB[:, 0]) / cross
    u = (off[..., 0] * d[..., None, 1] - off[..., 1] * d[..., None, 0]) / cross
    seen = np.where((t > 0) & (u >= 0) & (u <= 1), t, RANGE).min(-1)
    # Round things.
    xy, rad = self.circles(rows)
    off = (xy - pos[:, None])[:, None]                            # (k, 1, m, 2)
    along = (off * d[:, :, None]).sum(-1)
    miss = (off**2).sum(-1) - along**2
    hit = along - np.sqrt(np.clip(rad**2 - miss, 0, None))
    ok = (miss < rad**2) & (hit > 0)
    return np.minimum(seen, np.where(ok, hit, RANGE).min(-1)).clip(0, RANGE)

  def gaps(self):
    """Free space between Tripp and the nearest wall-or-post, person and car."""
    off = self.pos[:, None] - A
    t = np.clip((off * AB).sum(-1) / (AB**2).sum(-1), 0, 1)
    wall = np.linalg.norm(off - t[..., None] * AB, axis=-1).min(1) - BODY * 0.9
    post = (np.linalg.norm(self.pos[:, None] - P[:, :2], axis=-1) - P[:, 2]).min(1) - BODY * 0.9
    xy, rad = self.circles(np.arange(self.n))
    all_gaps = np.linalg.norm(xy - self.pos[:, None], axis=-1) - rad - BODY
    return np.minimum(wall, post), all_gaps[:, :5].min(1), all_gaps[:, 5:11].min(1)

  def observe(self):
    way = NODE_XY[self.goal] - self.pos
    to = np.arctan2(way[:, 1], way[:, 0]) - self.heading
    return senses(to, np.linalg.norm(way, axis=1), self.memory[:, -1],
                  self.memory[:, 0], self.last)

  def step(self, action):
    used = self.last + SMOOTH * (np.clip(action, -1, 1) - self.last)
    jerk = np.abs(np.clip(action, -1, 1) - self.last).sum(1)
    want = command(used)
    target = response(want[:, 0], want[:, 2]) * self.gain
    self.vel += (target - self.vel) * 0.35 + self.rng.normal(0, [0.008, 0.008, 0.05], (self.n, 3))
    action = used
    before = np.linalg.norm(NODE_XY[self.goal] - self.pos, axis=1)
    c, s = np.cos(self.heading), np.sin(self.heading)
    self.pos[:, 0] += (c * self.vel[:, 0] - s * self.vel[:, 1]) * DT
    self.pos[:, 1] += (s * self.vel[:, 0] + c * self.vel[:, 1]) * DT
    self.heading += self.vel[:, 2] * DT
    self.people += self.pv * DT
    self.cars += self.cv * DT
    self.age += 1
    self.last = action.copy()

    after = np.linalg.norm(NODE_XY[self.goal] - self.pos, axis=1)
    wall, person, car = self.gaps()
    reward = 8 * (before - after) - 0.01
    reward -= 0.12 * np.clip((0.12 - np.minimum(person, car)) / 0.12, 0, 1)
    reward -= 0.02 * np.clip((0.06 - wall) / 0.06, 0, 1)
    reward -= 0.004 * np.abs(action).sum(1) * 0.5 + 0.008 * jerk
    hit_person, hit_car, hit_wall = person < 0, car < 0, wall < 0
    crash = hit_person | hit_car | hit_wall
    reward -= np.where(crash, 4.0, 0.0)
    arrived = (after < 0.13) & ~crash
    reward += np.where(arrived, 2.0, 0.0)
    for i in np.flatnonzero(arrived):  # Carry on to the next point.
      node = self.goal[i]
      choices = [n for n in NEXT[node] if n != self.prev[i]] or NEXT[node]
      self.prev[i], self.goal[i] = node, self.rng.choice(choices)
    late = self.age > 600
    done = crash | late
    self.count["arrived"] += arrived.sum()
    self.count["person"] += hit_person.sum()
    self.count["car"] += (hit_car & ~hit_person).sum()
    self.count["wall"] += (hit_wall & ~hit_person & ~hit_car).sum()

    far = np.linalg.norm(self.people - self.pos[:, None], axis=-1) > 1.7
    for i in range(5):
      rows = np.flatnonzero(far[:, i])
      if rows.size:
        self.spawn_people(rows, i)
    for i in range(3):
      rows = np.flatnonzero(np.abs(self.cars[:, i]).max(1) > 2.25)
      if rows.size:
        self.spawn_cars(rows, i)
    self.memory = np.roll(self.memory, -1, 1)
    self.memory[:, -1] = self.look(np.arange(self.n))
    rows = np.flatnonzero(done)
    if rows.size:
      self.reset(rows)
    return reward.astype(np.float32), done, late & ~crash


def init(key, sizes, last):
  out = []
  for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
    key, k = jax.random.split(key)
    scale = last if i == len(sizes) - 2 else 1.0
    out.append((jax.random.orthogonal(k, max(a, b))[:a, :b] * scale, jnp.zeros(b)))
  return out


def net(layers, x):
  for w, b in layers[:-1]:
    x = jnp.tanh(x @ w + b)
  return x @ layers[-1][0] + layers[-1][1]


def export(path, actor):
  data = {}
  for i, (w, b) in enumerate(actor):
    data[f"w{i}"], data[f"b{i}"] = np.asarray(w), np.asarray(b)
  np.savez_compressed(path, **data)


def logp(mean, std_log, a):
  return (-0.5 * ((a - mean) / jnp.exp(std_log))**2 - std_log).sum(-1)


def main(minutes, out, resume=None):
  env = Practice(N)
  obs = env.observe()
  size = obs.shape[1]
  params = dict(actor=init(jax.random.PRNGKey(1), [size, 96, 96, 2], 0.01),
                critic=init(jax.random.PRNGKey(2), [size, 128, 128, 1], 1.0),
                std=jnp.full(2, -0.6))
  params["actor"][-1] = (params["actor"][-1][0], jnp.array([0.5, 0.0]))
  if resume:
    with np.load(resume) as z:
      params["actor"] = [(jnp.array(z[f"w{i}"]), jnp.array(z[f"b{i}"])) for i in range(3)]
    params["std"] = jnp.full(2, -1.0)
  opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(5e-4))
  state = opt.init(params)

  act = jax.jit(lambda p, o: (net(p["actor"], o), net(p["critic"], o)[:, 0]))

  @jax.jit
  def update(params, state, o, a, lp, adv, ret):
    def loss(p):
      new = logp(net(p["actor"], o), p["std"], a)
      ratio = jnp.exp(new - lp)
      norm = (adv - adv.mean()) / (adv.std() + 1e-6)
      pi = -jnp.minimum(ratio * norm, jnp.clip(ratio, 0.8, 1.2) * norm).mean()
      v = ((net(p["critic"], o)[:, 0] - ret)**2).mean()
      return pi + 0.5 * v - 0.004 * p["std"].sum()
    g = jax.grad(loss)(params)
    u, state = opt.update(g, state, params)
    params = optax.apply_updates(params, u)
    params["std"] = jnp.clip(params["std"], -1.6, 0.0)
    return params, state

  rng = np.random.default_rng(1)
  start, total, it, early = time.time(), 0, 0, 100_000
  export(f"{out}_early0.npz", params["actor"])
  O = np.zeros((STEPS, N, size), np.float32)
  Act = np.zeros((STEPS, N, 2), np.float32)
  LP, V, R = (np.zeros((STEPS, N), np.float32) for _ in range(3))
  D = np.zeros((STEPS, N), bool)
  while time.time() - start < minutes * 60:
    std = np.asarray(params["std"])
    for t in range(STEPS):
      mean, value = act(params, obs)
      mean = np.asarray(mean)
      a = mean + np.exp(std) * rng.standard_normal(mean.shape).astype(np.float32)
      O[t], Act[t], V[t] = obs, a, value
      LP[t] = (-0.5 * ((a - mean) / np.exp(std))**2 - std).sum(-1)
      R[t], D[t], late = env.step(a)
      R[t] += 0.99 * late * V[t]
      obs = env.observe()
    next_v = np.asarray(act(params, obs)[1])
    adv = np.zeros((STEPS, N), np.float32)
    g = 0
    for t in reversed(range(STEPS)):
      live = 1 - D[t]
      delta = R[t] + 0.99 * next_v * live - V[t]
      g = delta + 0.99 * 0.95 * live * g
      adv[t], next_v = g, V[t]
    flat = [x.reshape(STEPS * N, *x.shape[2:]) for x in (O, Act, LP, adv, adv + V)]
    for _ in range(4):
      for idx in np.array_split(rng.permutation(STEPS * N), 16):
        params, state = update(params, state, *[x[idx] for x in flat])
    total += STEPS * N
    it += 1
    if total >= early and early < 8e6:
      export(f"{out}_early{total // 1000}k.npz", params["actor"])
      early *= 3
    if it % 20 == 0:
      c = env.count
      hits = c["person"] + c["car"] + c["wall"]
      print(f"{total / 1e6:.1f}M {time.time() - start:.0f}s std {np.exp(std).round(2)} "
            f"reached per bump {c['arrived'] / max(hits, 1):.2f} {c}", flush=True)
      env.count = dict.fromkeys(c, 0)
      export(f"{out}.npz", params["actor"])
  export(f"{out}.npz", params["actor"])
  print("done", total)


if __name__ == "__main__":
  main(float(sys.argv[1]), sys.argv[2], *sys.argv[3:])
