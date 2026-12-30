"""Tripp on its own in a toy town. Start it with "Let Tripp explore town.bat"."""

import os
import sys

import glfw
import mujoco
import numpy as np

import explore
import town_world
from navigator import BEAMS, RANGE
from robot import Robot
from town_mind import TownMind

HERE = os.path.dirname(os.path.abspath(__file__))
START = (-1.45, -0.52)


class Visitor(explore.Explorer):

  def load(self):
    glfw.set_window_title(self.window, "Tripp in town")
    self.robot_name = "Tripp"
    self.robot = Robot(self.brains[0], scenery=town_world.furnish)
    m = self.robot.model
    m.vis.quality.shadowsize = 2048
    m.vis.map.shadowclip = 1
    m.stat.extent, m.stat.center[:] = 2.6, (0, 0, 0.1)
    self.scene = mujoco.MjvScene(m, maxgeom=3000)
    self.ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    self.cam.distance, self.cam.elevation, self.cam.azimuth = 4.2, -48, 90
    self.robot.reset(*START)
    self.town = town_world.Town(m, self.robot.data)
    self.mind = TownMind(self.robot, self.town, os.path.join(HERE, "tripod_street.npz"))
    self.command, self.shove, self.down_since, self.steady = np.zeros(3), 0, None, 0

  def restart(self):
    self.command = np.zeros(3)
    self.shove, self.down_since, self.steady = 0, None, 0
    self.robot.reset(*START)
    self.town.restart()
    self.mind.restart()

  def read_command(self):
    self.command = self.mind.think()
    return self.command

  def draw(self):
    r = self.robot
    if self.follow:
      self.cam.lookat[:] += (0.7 * r.data.xpos[r.body] - self.cam.lookat) * 0.03
    view = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
    mujoco.mjv_updateScene(r.model, r.data, self.opt, None, self.cam,
                           mujoco.mjtCatBit.mjCAT_ALL, self.scene)
    if self.beams:
      self.draw_beams(RANGE)
    mujoco.mjr_render(view, self.scene, self.ctx)
    font, grid = mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos
    mujoco.mjr_overlay(font, grid.mjGRID_TOPLEFT, view,
                       "Mouse drag / wheel\nC\nV\nK\nR\nEsc",
                       "look around / zoom\ncamera follows / stays\nshow what it sees\n"
                       "knock it over\nstart again\nquit", self.ctx)
    mujoco.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, view, "Tripp thinks\nPlaces visited",
                       f"{self.mind.thought}\n{self.mind.visits}", self.ctx)
    glfw.swap_buffers(self.window)


if __name__ == "__main__":
  Visitor(sys.argv[1:] or [os.path.join(HERE, "tripod_brain.npz")]).run()
