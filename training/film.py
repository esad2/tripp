"""Films the trained robot on a short test drive."""

import sys

import mediapy
import mujoco
import numpy as np

from robot import Robot

DRIVE = [  # seconds, [forward, left, turn] as a share of top speed
    (1, [0, 0, 0]), (4, [0.8, 0, 0]), (3, [0.5, 0, 0.8]),
    (3, [0, 0.8, 0]), (3, [-0.6, 0, 0]), (3, [0, 0, 1]), (1, [0, 0, 0]),
]


def film(brain, out):
  bot = Robot(brain)
  bot.model.vis.quality.shadowsize = 2048
  cam = mujoco.MjvCamera()
  size = bot.model.stat.extent
  cam.distance = 2.2 if size > 0.6 else 1.1
  cam.elevation, cam.azimuth = -20, 150
  frames, falls = [], 0
  with mujoco.Renderer(bot.model, 480, 640) as renderer:
    for seconds, share in DRIVE:
      command = np.array(share) * bot.max_command
      got = []
      for i in range(round(seconds / bot.dt)):
        bot.step(command)
        got.append([*bot.data.sensor("local_linvel").data[:2],
                    bot.data.sensor("gyro").data[2]])
        if bot.upright < 0.3:
          falls += 1
          bot.reset()
        if i % 2 == 0:
          cam.lookat[:] = bot.data.xpos[bot.body]
          renderer.update_scene(bot.data, cam)
          frames.append(renderer.render())
      got = np.mean(got[len(got) // 2:], axis=0)
      print("forward, left, turn: asked", np.round(command, 2), "got", np.round(got, 2))
  print(f"Falls: {falls}")
  mediapy.write_video(out, frames, fps=1 / bot.dt / 2)


if __name__ == "__main__":
  film(sys.argv[1], sys.argv[2])
