"""Steers Tripp so that it pushes a ball towards a chosen direction.

Needs only robot.py and the trained file tripod_ball.npz.
"""
import numpy as np

from robot import Brain, Robot

HOLD = 10  # Walking decisions per steering decision (0.2 s).
RADIUS = 0.04  # Trained with a ball of this radius (metres) and 50 g.


def senses(pos, yaw, vel, spin, ball, ball_vel, aim, last):
  """What the steering brain is told. Everything is turned to the robot's own heading."""
  c, s = np.cos(yaw), np.sin(yaw)
  turn = lambda v: np.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1]], 1)
  to = turn(ball - pos)
  far = np.linalg.norm(to, axis=1, keepdims=True)
  goal = turn(aim)
  behind = turn(ball - 0.12 * aim - pos)
  return np.hstack([to * 3, to / np.maximum(far, 0.05), far, turn(ball_vel) * 3, goal, behind * 3,
                    turn(vel) * 4, spin[:, None], last]).astype(np.float32)


def yaw_of(q):
  return np.arctan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2]**2 + q[:, 3]**2))


class Steer:
  """For the driving program: give it what it sees, get back a walking command."""

  def __init__(self, path):
    self.brain = Brain(Robot._read(path))
    self.last = np.zeros(3)

  def command(self, robot_pos, yaw, robot_vel, yaw_rate, ball_pos, ball_vel, aim):
    """All positions are world x, y. aim is a unit vector: where the ball should go.

    Call every 0.2 s and hold the answer. Returns [forward, left, turn] for Robot.step.
    """
    row = lambda v: np.array(v, float)[None]
    o = senses(row(robot_pos), np.array([yaw]), row(robot_vel), np.array([yaw_rate]),
               row(ball_pos), row(ball_vel), row(aim), row(self.last))[0]
    self.last = self.brain.think(o)
    want = self.last * self.brain.scale
    want[np.abs(want) < 0.02] = 0
    return want
