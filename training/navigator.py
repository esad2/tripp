"""Tripp's steering brain: distance sensor and destination in, walking command out.

The same code is used to practise (train_navigator.py) and to run in the town.
"""

import numpy as np

BEAMS = np.radians(np.linspace(-105, 105, 15))
RANGE = 1.0
EVERY = 5           # It decides every 5 walking steps (10 times a second).
MEMORY = 4          # It compares with what it saw 4 decisions (0.4 s) ago.


def senses(to_goal, far, beams, before, command):
  """to_goal: angle to the destination, seen from Tripp. Works on one or many."""
  near, was = 1 - beams / RANGE, 1 - before / RANGE
  return np.concatenate([
      np.stack([np.cos(to_goal), np.sin(to_goal), np.minimum(far, 2) / 2], -1),
      near, (near - was) * 4, command], -1).astype(np.float32)


SMOOTH = 0.3        # How fast the command follows the network. Jerks trip up the walk.


def command(action):
  """Network output (-1..1) to [forward m/s, sideways m/s, turn rad/s]."""
  forward = np.where(action[..., 0] > 0, 0.35, 0.2) * action[..., 0]
  return np.stack([forward, np.zeros_like(forward), action[..., 1]], -1)


class Navigator:

  def __init__(self, path):
    with np.load(path) as z:
      n = sum(k.startswith("w") for k in z.files)
      self.layers = [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)]
    self.restart()

  def restart(self):
    self.seen = []
    self.last = np.zeros(2, np.float32)

  def decide(self, to_goal, far, beams):
    self.seen = (self.seen + [beams.copy()])[-(MEMORY + 1):]
    x = senses(to_goal, far, beams, self.seen[0], self.last)
    for w, b in self.layers[:-1]:
      x = np.tanh(x @ w + b)
    w, b = self.layers[-1]
    self.last = self.last + SMOOTH * (np.clip(x @ w + b, -1, 1) - self.last)
    return command(self.last)
