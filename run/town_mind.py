"""Where Tripp goes in town.

Picking a place, following the footpaths and waiting at the lights are programmed
rules. Getting there without bumping into things is the trained steering brain.
"""

import mujoco
import numpy as np

import town_map as T
from navigator import BEAMS, EVERY, RANGE, Navigator

SEES = np.array([1, 0, 0, 0, 0, 0], np.uint8)
WORDS = {"bakery": "Off to the bakery", "library": "Off to the library",
         "toy shop": "To the toy shop!", "home": "Heading home"}


def wrap(a):
  return (a + np.pi) % (2 * np.pi) - np.pi


class TownMind:

  def __init__(self, robot, town, brain, seed=None):
    self.robot, self.town = robot, town
    self.nav = Navigator(brain)
    self.rng = np.random.default_rng(seed)
    self.restart()

  def restart(self):
    self.nav.restart()
    self.at, self.path, self.place = T.nearest(self.position), [], None
    self.thought, self.wait, self.tick = "What a busy town!", 2.0, 0
    self.command = np.zeros(3)
    self.eye, self.seen = np.zeros(3), np.full(len(BEAMS), RANGE)
    self.visits = 0
    self.back, self.back_turn, self.mark = 0, 0.0, None

  @property
  def position(self):
    return self.robot.data.xpos[self.robot.body][:2].copy()

  @property
  def heading(self):
    r = self.robot.data.xmat[self.robot.body]
    return np.arctan2(r[3], r[0])

  def look(self):
    r = self.robot
    self.eye = np.array([*self.position, 0.07])
    hit = np.zeros(1, np.int32)
    for i, a in enumerate(BEAMS + self.heading):
      ray = np.array([np.cos(a), np.sin(a), 0.0])
      far = mujoco.mj_ray(r.model, r.data, self.eye, ray, SEES, 1, r.body, hit)
      self.seen[i] = far if 0 <= far < RANGE else RANGE

  def choose(self):
    goals = [n for n in [*T.SHOPS, *T.PARKS] if n != self.at]
    goal = str(self.rng.choice(goals))
    self.path = T.route(self.at, goal)[1:]
    self.place = goal
    self.thought = WORDS.get(goal, "A walk up the street")

  def think(self):
    """Returns the walking command."""
    r = self.robot
    self.town.step(r.dt, self.position)
    self.tick += 1
    if self.tick % EVERY != 1:
      return self.command
    self.look()
    self.command = np.zeros(3)
    if r.doing != "walk":
      self.thought, self.wait = "Oops! Getting back up", 1.0
      self.nav.restart()
      return self.command
    if self.wait > 0:
      self.wait -= r.dt * EVERY
      return self.command
    if not self.path:
      if self.place:
        self.visits += 1
      self.choose()
      return self.command
    stop = self.path[0]
    way = np.array(T.NODES[stop]) - self.position
    far = np.linalg.norm(way)
    if far < 0.17:
      self.at = self.path.pop(0)
      if not self.path:
        self.thought = f"Here I am: {self.place}" if self.place in T.SHOPS else "Nice spot"
        self.wait = 3.0
      return self.command
    street = T.crossing(self.at, stop)
    if street is not None and far > 0.93 * 2 * T.WALK and not self.town.may_cross(street):
      self.thought = "Red light. Waiting..."
      return self.command
    if street is not None:
      self.thought = "Green! Crossing the street"
    elif self.thought.startswith(("Green", "Red")):
      self.thought = WORDS.get(self.place, "A walk up the street")
    # A programmed reflex: wedged for 3 seconds means step back and turn away.
    now = r.data.time
    if self.back > now:
      self.command = np.array([-0.3, 0.0, self.back_turn])
      return self.command
    if self.mark is None or now - self.mark[0] > 3.0:
      if self.mark and np.linalg.norm(self.position - self.mark[1]) < 0.09 and now - self.mark[0] < 3.3:
        left, right = self.seen[BEAMS > 0].mean(), self.seen[BEAMS < 0].mean()
        self.back, self.back_turn = now + 1.5, 0.7 if left > right else -0.7
        self.nav.restart()
      self.mark = (now, self.position)
    self.command = self.nav.decide(wrap(np.arctan2(way[1], way[0]) - self.heading), far, self.seen)
    return self.command
