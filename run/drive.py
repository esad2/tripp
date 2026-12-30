"""Drive the robot with your keyboard. Start it with "Drive the robot.bat"."""

import os
import sys
import time

import glfw
import mujoco
import numpy as np

from robot import Robot

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = (
    "W / S\nA / D\nQ / E\nShift\nH / G\nB\nF / K\nR\nC\nTab\nMouse drag / wheel\nEsc",
    "forward / back\nturn left / right\nstep sideways\ngo faster\n"
    "wave / both arms up\ndance\nshove it / knock it over\nstart again\n"
    "camera follows / stays\nnext robot\nlook around / zoom\nquit",
)

NAMES = {"tripod_brain.npz": "Tripp", "dog_brain.npz": "Robot dog (trained by you)",
         "starter_brain.npz": "Robot dog (trained by DeepMind)"}


def find_brains():
  """Every brain in this folder, the ones you trained first."""
  if len(sys.argv) > 1:
    return sys.argv[1:]
  names = [f for f in os.listdir(HERE)
           if f.endswith(".npz") and not f.endswith(("_look.npz", "_getup.npz", "_dance.npz", "_street.npz", "_ball.npz"))]
  names.sort(key=lambda f: (f.startswith("starter"), "tripod" not in f, f))
  if not names:
    raise RuntimeError("No brain file (.npz) found next to this program.")
  return [os.path.join(HERE, f) for f in names]


class App:

  def __init__(self, brains):
    self.brains, self.current = brains, 0
    if not glfw.init():
      raise RuntimeError("Could not open a window on this computer.")
    glfw.window_hint(glfw.SAMPLES, 4)
    self.window = glfw.create_window(1200, 750, "Robot driver", None, None)
    if not self.window:
      raise RuntimeError("Could not open a 3D window. Try updating your graphics driver.")
    glfw.make_context_current(self.window)
    glfw.swap_interval(1)

    self.cam = mujoco.MjvCamera()
    self.cam.elevation, self.cam.azimuth = -20, 150
    self.opt = mujoco.MjvOption()
    self.ctx = None
    self.load()

    self.follow = True
    self.mouse = None
    self.rng = np.random.default_rng()
    glfw.set_key_callback(self.window, self.on_key)
    glfw.set_cursor_pos_callback(self.window, self.on_mouse)
    glfw.set_scroll_callback(self.window, self.on_scroll)

  def load(self):
    """Puts the current robot on the stage."""
    brain = self.brains[self.current]
    file = os.path.basename(brain)
    self.robot_name = NAMES.get(file, file)
    glfw.set_window_title(self.window, f"Robot driver: {self.robot_name}")
    self.robot = Robot(brain)
    m = self.robot.model
    m.vis.quality.shadowsize = 2048  # Gentle on built-in graphics.
    if self.ctx:
      self.ctx.free()
    self.scene = mujoco.MjvScene(m, maxgeom=2000)
    self.ctx = mujoco.MjrContext(m, mujoco.mjtFontScale.mjFONTSCALE_150)
    self.cam.distance = 2.2 if m.stat.extent > 0.6 else 1.1
    self.command, self.shove, self.down_since = np.zeros(3), 0, None
    self.steady = 0

  def held(self, *keys):
    return any(glfw.get_key(self.window, k) == glfw.PRESS for k in keys)

  def on_key(self, window, key, scancode, action, mods):
    if action != glfw.PRESS:
      return
    if key == glfw.KEY_ESCAPE:
      glfw.set_window_should_close(window, True)
    elif key == glfw.KEY_R:
      self.restart()
    elif key == glfw.KEY_TAB:
      self.current = (self.current + 1) % len(self.brains)
      self.load()
    elif key == glfw.KEY_C:
      self.follow = not self.follow
    elif key == glfw.KEY_B:
      if "dance" in self.robot.skills and self.robot.doing == "walk" and self.robot.standing:
        self.command[:] = 0
        self.robot.use("dance")
    elif key in (glfw.KEY_F, glfw.KEY_K):
      angle = self.rng.uniform(0, 2 * np.pi)
      mass = self.robot.model.body_subtreemass[self.robot.body]
      kick = 0.6 * self.robot.max_command[0]  # m/s, given over 0.1 s.
      if key == glfw.KEY_K:
        kick = 1.0 + kick
      push = mass * kick / (5 * self.robot.dt)
      self.robot.data.xfrc_applied[self.robot.body, :2] = (
          push * np.cos(angle), push * np.sin(angle))
      self.shove = 5

  def on_mouse(self, window, x, y):
    if glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS:
      if self.mouse:
        self.cam.azimuth -= 0.3 * (x - self.mouse[0])
        self.cam.elevation = np.clip(
            self.cam.elevation - 0.3 * (y - self.mouse[1]), -89, -2)
      self.mouse = (x, y)
    else:
      self.mouse = None

  def on_scroll(self, window, dx, dy):
    self.cam.distance = np.clip(self.cam.distance * 0.9**dy, 0.7, 15)

  def restart(self):
    self.command[:] = 0
    self.shove = 0
    self.down_since = None
    self.steady = 0
    self.robot.reset()

  def read_command(self):
    top = self.robot.max_command
    gear = 1.0 if self.held(glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT) else 0.6
    axis = lambda plus, minus: self.held(*plus) - self.held(*minus)
    want = np.array([
        gear * axis((glfw.KEY_W, glfw.KEY_UP), (glfw.KEY_S, glfw.KEY_DOWN)),
        gear * axis((glfw.KEY_Q,), (glfw.KEY_E,)),
        axis((glfw.KEY_A, glfw.KEY_LEFT), (glfw.KEY_D, glfw.KEY_RIGHT)),
    ]) * top
    # Ease towards the new command so that a key press is not a jolt.
    self.command += (want - self.command) * 0.15
    self.command[np.abs(self.command) < 0.01] = 0
    return self.command

  def move_arms(self):
    """Arm joints in order: left shoulder, left elbow, right shoulder, right elbow."""
    arms = self.robot.arms
    if arms.size != 4 or self.robot.doing != "walk":
      return
    goal = np.zeros(4)
    if self.held(glfw.KEY_G):
      goal[:] = 2.8, 0.3, 2.8, 0.3
    elif self.held(glfw.KEY_H):
      goal[2:] = 2.6, 0.7 + 0.6 * np.sin(9 * self.robot.data.time)
    arms += np.clip(goal - arms, -0.08, 0.08)

  def tick(self):
    self.move_arms()
    self.robot.step(self.read_command())
    if self.shove:
      self.shove -= 1
      if not self.shove:
        self.robot.data.xfrc_applied[:] = 0
    self.watch_over()

  def watch_over(self):
    """Moves between walking, dancing and getting back up."""
    r, now = self.robot, self.robot.data.time
    if r.doing == "dance" and (r.brain.finished or np.any(self.command)):
      r.use("walk")
    if r.doing == "getup":
      self.steady = self.steady + 1 if r.standing else 0
      if self.steady > 10:
        self.down_since = None
        r.use("walk")
      elif now - self.down_since > 10:  # Truly stuck.
        self.restart()
    elif r.upright > 0.5:
      self.down_since = None
    elif self.down_since is None:
      self.down_since = now
    elif now - self.down_since > (0.4 if "getup" in r.skills else 1.0):
      if "getup" in r.skills:
        self.down_since, self.steady = now, 0
        r.use("getup")
      else:
        self.restart()

  def draw(self):
    r = self.robot
    if self.follow:
      self.cam.lookat[:] += (r.data.xpos[r.body] - self.cam.lookat) * 0.1
    view = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(self.window))
    mujoco.mjv_updateScene(r.model, r.data, self.opt, None, self.cam,
                           mujoco.mjtCatBit.mjCAT_ALL, self.scene)
    mujoco.mjr_render(view, self.scene, self.ctx)
    font, grid = mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos
    mujoco.mjr_overlay(font, grid.mjGRID_TOPLEFT, view, *KEYS, self.ctx)
    mujoco.mjr_overlay(font, grid.mjGRID_BOTTOMLEFT, view, "Robot\nSpeed\nDoing",
                       f"{self.robot_name}\n{r.speed:.1f} m/s\n"
                       + dict(walk="walking", dance="dancing", getup="getting up")[r.doing], self.ctx)
    glfw.swap_buffers(self.window)

  def run(self):
    clock = time.perf_counter()
    while not glfw.window_should_close(self.window):
      glfw.poll_events()
      now = time.perf_counter()
      if now - clock > 0.2:  # The computer paused; do not try to catch up.
        clock = now - self.robot.dt
      while clock + self.robot.dt <= now:
        self.tick()
        clock += self.robot.dt
      self.draw()
      if glfw.get_window_attrib(self.window, glfw.ICONIFIED):
        time.sleep(0.05)
    glfw.terminate()


if __name__ == "__main__":
  App(find_brains()).run()
