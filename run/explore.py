"""Tripp on its own in a room. Start it with "Let Tripp explore.bat"."""

import os
import sys

import glfw
import mujoco
import numpy as np

import drive
import world
from mind import BEAMS, RANGE, Mind
from robot import Robot

HERE = os.path.dirname(os.path.abspath(__file__))


class Explorer(drive.App):
  """The same window as the driving program, but Tripp holds the controls."""

  beams = True

  def load(self):
    glfw.set_window_title(self.window, "Tripp explores")
    self.robot_name = "Tripp"
    self.robot = Robot(self.brains[0], scenery=world.furnish)
    m = self.robot.model
    m.vis.quality.shadowsize = 2048
    m.stat.extent, m.stat.center[:] = 1.6, (0, 0, 0.1)
    self.scene = mujoco.MjvScene(m, maxgeom=2000)
    self.ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    self.cam.distance, self.cam.elevation, self.cam.azimuth = 3.2, -42, 100
    self.robot.reset(-0.2, -0.2)
    self.mind = Mind(self.robot, push=os.path.join(HERE, "tripod_ball.npz"))
    self.command, self.shove, self.down_since, self.steady = np.zeros(3), 0, None, 0

  def restart(self):
    super().restart()
    self.robot.reset(-0.2, -0.2)
    self.mind.restart()

  def read_command(self):
    want = self.mind.think()
    if self.robot.doing != "walk" or self.mind.direct:
      self.command = want
    else:  # Ease into each new idea, so that it is not a jolt.
      self.command = self.command + (want - self.command) * 0.15
      self.command[abs(self.command) < 0.01] = 0
    return self.command

  def move_arms(self):
    pass  # The mind does this.

  def watch_over(self):
    if self.robot.doing == "dance" and self.robot.brain.finished:
      self.robot.use("walk")
    elif self.robot.doing != "dance" or self.robot.upright < 0.5:
      super().watch_over()

  def on_key(self, window, key, scancode, action, mods):
    if action == glfw.PRESS and key in (glfw.KEY_ESCAPE, glfw.KEY_R, glfw.KEY_C,
                                        glfw.KEY_F, glfw.KEY_K):
      super().on_key(window, key, scancode, action, mods)
    elif action == glfw.PRESS and key == glfw.KEY_V:
      self.beams = not self.beams

  def draw_beams(self, reach=RANGE):
    """Shows what the distance sensor sees: red is near, green is far."""
    mind = self.mind
    for angle, far in zip(BEAMS + mind.heading, mind.seen):
      if self.scene.ngeom >= self.scene.maxgeom:
        return
      end = mind.eye + far * np.array([np.cos(angle), np.sin(angle), 0])
      line = self.scene.geoms[self.scene.ngeom]
      near = 1 - far / reach
      mujoco.mjv_initGeom(line, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                          np.eye(3).ravel(), np.array([near, 1 - near, 0.2, 0.8], np.float32))
      mujoco.mjv_connector(line, mujoco.mjtGeom.mjGEOM_LINE, 2, mind.eye, end)
      self.scene.ngeom += 1

  def draw(self):
    r = self.robot
    if self.follow:  # Drift gently after Tripp, keeping most of the room in view.
      self.cam.lookat[:] += (0.4 * r.data.xpos[r.body] - self.cam.lookat) * 0.03
    view = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
    mujoco.mjv_updateScene(r.model, r.data, self.opt, None, self.cam,
                           mujoco.mjtCatBit.mjCAT_ALL, self.scene)
    if self.beams:
      self.draw_beams()
    mujoco.mjr_render(view, self.scene, self.ctx)
    font, grid = mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos
    mujoco.mjr_overlay(font, grid.mjGRID_TOPLEFT, view,
                       "Mouse drag / wheel\nC\nV\nK\nR\nEsc",
                       "look around / zoom\ncamera follows / stays\nshow what it sees\nknock it over\n"
                       "start again\nquit", self.ctx)
    mujoco.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, view, "Tripp thinks\nEnergy",
                       f"{self.mind.thought}\n{self.mind.energy:.0f}%", self.ctx)
    glfw.swap_buffers(self.window)


if __name__ == "__main__":
  Explorer(sys.argv[1:] or [os.path.join(HERE, "tripod_brain.npz")]).run()
