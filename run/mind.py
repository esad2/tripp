"""Decides what Tripp does when nobody is at the keyboard.

This part is ordinary programmed rules, not a trained brain. The trained brains
do the walking, the getting up and the dancing; this only says where to go next.
"""

import mujoco
import numpy as np

import world
from steer import HOLD, Steer

# name: (words shown on screen, how fast Tripp gets bored of not doing it)
PLANS = {
    "ball": ("I want to push the red ball", 1.3),
    "box": ("What happens if I push the box?", 1.0),
    "block": ("That blue block is in a new place", 0.9),
    "mug": ("Careful... what is in that mug?", 0.8),
    "car": ("A little car! I want to say hello", 1.1),
    "chair": ("Going to look around the chair", 0.6),
    "mat": ("Time to dance", 0.7),
    "bed": ("I need a rest", 0.0),
}
LOOSE = ("ball", "box", "block")


# The distance sensor: a fan of 15 beams across the front, 7 cm off the floor.
BEAMS = np.radians(np.linspace(-105, 105, 15))
RANGE = 0.7
SEES = np.array([1, 0, 0, 0, 0, 0], np.uint8)  # The room, never Tripp itself.


def wrap(angle):
  return (angle + np.pi) % (2 * np.pi) - np.pi


class Mind:

  def __init__(self, robot, seed=None, push=None):
    self.push = Steer(push) if push else None   # The trained ball pusher.
    self.direct = False                         # True while it is steering.
    self.robot = robot
    m = robot.model
    self.ids = {n: m.body(n).id for n in ("ball", "box", "block", "mug", "car")}
    self.car = m.body_mocapid[self.ids["car"]]
    self.rng = np.random.default_rng(seed)
    self.restart()

  def restart(self):
    self.boredom = {n: self.rng.uniform(5, 30) * PLANS[n][1] for n in PLANS}
    self.energy = 100.0
    self.car_angle = 0.0
    self.plan, self.since, self.acting = None, 0.0, None
    self.thought = "Hello! What is in here?"
    self.wait = 2.0
    self.history = []
    self.escape = 0.0
    self.mark = None
    self.seen = np.full(len(BEAMS), RANGE)
    self.eye = np.zeros(3)

  # ---- What Tripp knows -------------------------------------------------

  @property
  def position(self):
    return self.robot.data.xpos[self.robot.body][:2].copy()

  @property
  def heading(self):
    r = self.robot.data.xmat[self.robot.body]
    return np.arctan2(r[3], r[0])

  def where(self, name):
    if name in self.ids:
      return self.robot.data.xpos[self.ids[name]][:2].copy()
    return dict(chair=world.CHAIR - [0.3, 0.3], mat=world.MAT, bed=world.BED)[name]

  def look(self):
    """Measures how far away things are, like a small laser sensor would."""
    d, m = self.robot.data, self.robot.model
    self.eye = np.array([*self.position, 0.07])
    hit = np.zeros(1, np.int32)
    for i, angle in enumerate(BEAMS + self.heading):
      ray = np.array([np.cos(angle), np.sin(angle), 0.0])
      far = mujoco.mj_ray(m, d, self.eye, ray, SEES, 1, self.robot.body, hit)
      self.seen[i] = far if 0 <= far < RANGE else RANGE

  # ---- The toy car ------------------------------------------------------

  def drive_car(self):
    """It waits politely while Tripp is in front of it."""
    d, dt = self.robot.data, self.robot.dt
    step = self.car_angle + 0.25 * dt
    place = world.CAR_CENTRE + world.CAR_RADIUS * np.array([np.cos(step), np.sin(step)])
    if np.linalg.norm(place - self.position) > 0.19:
      self.car_angle = step
      d.mocap_pos[self.car][:2] = place
      face = step + np.pi / 2
      d.mocap_quat[self.car] = [np.cos(face / 2), 0, 0, np.sin(face / 2)]

  # ---- Choosing ---------------------------------------------------------

  def choose(self):
    for n in PLANS:
      self.boredom[n] += 8 * PLANS[n][1]
    if self.energy < 30:
      name = "bed"
    else:
      def appeal(n):
        far = np.linalg.norm(self.where(n) - self.position)
        return self.boredom[n] - 12 * far + self.rng.uniform(0, 15)
      name = max((n for n in PLANS if n != "bed" and n != self.plan), key=appeal)
    self.plan, self.since, self.acting = name, self.robot.data.time, None
    self.thought = PLANS[name][0]
    self.history.append(name)

  def finish(self, words, pause=1.5):
    self.boredom[self.plan] = 0
    self.thought, self.wait, self.acting = words, pause, None

  # ---- Moving -----------------------------------------------------------

  def steer(self, goal, ignore=()):
    """A walking command that heads for `goal` and bends around other things."""
    here = self.position
    way = goal - here
    way /= max(np.linalg.norm(way), 1e-6)
    # What the sensor sees: bend away from it, towards the clearer side.
    if np.linalg.norm(goal - here) > self.seen.min():
      close = np.clip((0.42 - self.seen) / 0.42, 0, None)
      if close.any():
        angles = BEAMS + self.heading
        rays = np.stack([np.cos(angles), np.sin(angles)], 1)
        push = -(close[:, None] * rays).sum(0) / 3
        ahead = close * np.cos(BEAMS).clip(0)
        left, right = close[BEAMS > 0].sum(), close[BEAMS < 0].sum()
        turn_to = self.heading + (np.pi / 2 if left <= right else -np.pi / 2)
        way += push + 2.0 * ahead.max() * np.array([np.cos(turn_to), np.sin(turn_to)])
    # Small toys are below the beams, so it goes round the ones it remembers.
    for name in LOOSE:
      if name in ignore:
        continue
      gap = here - self.where(name)
      far = np.linalg.norm(gap)
      if far < 0.22 and way @ gap < 0:
        away = gap / far
        side = np.array([-away[1], away[0]])
        way += (0.22 - far) / 0.22 * 3 * (side if side @ way >= 0 else -side)
    error = wrap(np.arctan2(way[1], way[0]) - self.heading)
    turn = np.clip(2.5 * error, -1, 1)
    forward = 0.35 * max(0.0, 1 - abs(error) / 0.9)
    return np.array([forward, 0.0, turn])

  def face(self, thing):
    way = thing - self.position
    error = wrap(np.arctan2(way[1], way[0]) - self.heading)
    return np.array([0.0, 0.0, np.clip(2.5 * error, -1, 1)]), abs(error)

  def arms_to(self, goal):
    self.robot.arms += np.clip(goal - self.robot.arms, -0.08, 0.08)

  def stuck(self, command):
    """True after several seconds of trying to walk and getting nowhere."""
    now = self.robot.data.time
    if command[0] < 0.1:
      self.mark = None
      return False
    if self.mark is None or np.linalg.norm(self.position - self.mark[1]) > 0.06:
      self.mark = (now, self.position)
    return now - self.mark[0] > 4.0

  # ---- One moment of thought --------------------------------------------

  def pick_aim(self, ball):
    """Towards the open middle, or along the wall if the ball is up against it."""
    aim = -ball
    for axis in (0, 1):
      if abs(ball[axis]) > world.HALF - 0.2:
        aim[axis] = 0
    if np.linalg.norm(aim) < 0.3:
      aim = self.position * 0 + ball - self.position
    return aim / max(np.linalg.norm(aim), 1e-6)

  def push_ball(self, t):
    """The trained pusher takes over until the ball has travelled a good way."""
    r, ball = self.robot, self.where("ball")
    if self.aim is None:
      self.aim, self.ball_start = self.pick_aim(ball), ball
    if (ball - self.ball_start) @ self.aim > 0.4:
      self.finish("Look at it go!")
    elif t > 30:
      self.finish("That ball is being difficult")
    else:
      self.direct = True
      if self.tick % HOLD == 0:
        dof = r.model.joint(r.model.body("ball").jntadr[0]).dofadr[0]
        self.held = self.push.command(
            self.position, self.heading, r.data.qvel[:2], r.data.qvel[5], ball,
            r.data.qvel[dof:dof + 2], self.aim)
        self.thought = "Pushing the red ball"
      self.tick += 1
      return self.held, np.zeros(4)
    self.plan_done()
    return np.zeros(3), np.zeros(4)

  def think(self):
    """Returns the walking command, and moves the arms and skills as needed."""
    r, now, dt = self.robot, self.robot.data.time, self.robot.dt
    still = np.zeros(3)
    self.direct = False
    self.drive_car()
    self.look()
    if r.doing == "getup":
      self.thought, self.acting, self.plan, self.wait = "Oops! Getting back up", None, None, 1.0
      return still
    if r.doing == "dance":
      return still
    arms = np.zeros(4)
    command = still

    if self.wait > 0:
      self.wait -= dt
    elif self.escape > now:
      command = np.array([-0.25, 0.0, self.turn_away])
    elif self.plan is None:
      self.choose()
    elif self.acting is not None:
      command, arms = self.act(now - self.acting)
    else:
      goal = self.where(self.plan)
      far = np.linalg.norm(goal - self.position)
      close = dict(ball=0.3, box=0.28, block=0.28, mug=0.3, car=0.36, mat=0.12,
                   bed=0.12, chair=0.18)[self.plan]
      if far < (0.45 if self.plan == "ball" and self.push else close):
        self.acting = now
        self.tick, self.held, self.aim = 0, np.zeros(3), None
        if self.push:
          self.push.last = np.zeros(3)
      elif now - self.since > 40:
        self.finish("Too hard to get there. Something else!")
        self.plan_done()
      else:
        command = self.steer(goal, ignore=(self.plan,))
        swing = 0.35 * np.sin(2 * np.pi * now / 0.9)  # A jaunty walk.
        arms = np.array([0.2 + swing, 0.3, 0.2 - swing, 0.3])
        if self.stuck(command):
          self.thought = "Something is in my way"
          self.escape, self.mark = now + 1.8, None
          self.turn_away = self.rng.choice([-1.0, 1.0])
    if r.doing == "walk":
      self.arms_to(arms)
    self.energy = np.clip(self.energy - dt * (0.45 if np.any(command) else 0.05), 0, 100)
    return command

  def plan_done(self):
    self.mark = None
    self.last, self.plan = self.plan, None

  def act(self, t):
    """What Tripp does once it gets there. Returns (command, arm pose)."""
    name, r = self.plan, self.robot
    still, down = np.zeros(3), np.zeros(4)
    if name == "ball" and self.push:
      return self.push_ball(t)
    goal = self.where(name)
    wave = np.array([0, 0, 2.6, 0.7 + 0.6 * np.sin(9 * r.data.time)])
    cheer = np.array([2.8, 0.3, 2.8, 0.3])
    if name in LOOSE:
      turn, error = self.face(goal)
      if t < 4 and error > 0.2:
        return turn, down
      if t < 8 and np.linalg.norm(goal - self.position) < 0.45:
        return np.array([0.35, 0, turn[2]]), down
      if t < 9.5:
        self.thought = "Ha! Did you see it move?"
        return still, cheer
      self.finish("That was fun")
    elif name in ("mug", "car"):
      if t < 4.5:
        turn, _ = self.face(goal)
        if name == "car":
          self.thought = "Hello, little car!"
          return turn, wave
        self.thought = "A mug. Better not touch it"
        return turn, down
      self.finish("Bye!" if name == "car" else "Leaving it where it is")
    elif name == "chair":
      if t < 4:
        return np.array([0, 0, 0.8]), down
      self.finish("Nothing under here but legs")
    elif name == "mat":
      if t < 1:
        return still, down
      if "dance" in r.skills and r.standing and not np.any(np.abs(r.arms) > 0.1):
        self.finish("Phew, good dance", pause=2.0)
        r.use("dance")
        self.thought = "Chicken Dance!"
        self.energy -= 10
      elif t > 4:
        self.finish("Maybe I will dance later")
    elif name == "bed":
      self.thought = "Resting..."
      self.energy = min(100, self.energy + 6 * r.dt)
      if self.energy < 100 and t < 25:
        return still, down
      self.finish("Rested. Off I go")
    self.plan_done()
    return still, down
