"""Chicken Dance for Tripp: the move list, and a preview GIF of it.
This poses the model from a script. It is NOT the trained robot.
Run: python chicken.py   (needs mujoco, numpy, pillow)
"""
import os, sys
import numpy as np, mujoco
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "training"))
import choreo

DT, BEAT, tau = 0.02, 0.5, 2*np.pi
def moves(b):
  body, arms = np.zeros(6), np.zeros(4)
  part, k = int(b//4), b % 4
  hop = 0.5 - 0.5*np.cos(tau*k)
  d = np.radians
  if part == 0:    # beak: hands out front, snap apart and back on each beat
    body[2] = -0.008*hop
    arms[:] = 1.5, 0.55*hop, 1.5, 0.55*hop
  elif part == 1:  # wings: elbows flap out
    body[2] = -0.012*hop
    arms[:] = 0.15, 1.6*hop, 0.15, 1.6*hop
  elif part == 2:  # tail wiggle, sinking down
    s = np.sin(tau*k)
    body[5], body[3], body[2] = d(14)*s, d(5)*s, -0.032*min(k/3.5, 1)
    arms[:] = -0.5, 0.7, -0.5, 0.7
  elif part == 3:  # "claps": both arms punch up, since the hands cannot meet
    arms[:] = 1.6 + 1.2*hop, 0.25, 1.6 + 1.2*hop, 0.25
    body[2] = -0.016*hop
  else:            # swing: body circles with arms up, in place of the partner spin
    a = np.pi*k/2
    body[3], body[4], body[2] = d(9)*np.sin(a), d(9)*np.cos(a), -0.012
    arms[:] = 2.6, 0.7 + 0.4*np.sin(tau*k/2), 2.6, 0.7 - 0.4*np.sin(tau*k/2)
  return np.concatenate([body, arms, np.zeros(3)])

PARTS = 6  # four moves, then two bars of swing

def score():
  n = round(PARTS*4*BEAT/DT)
  raw = np.array([moves(i*DT/BEAT) for i in range(n)])
  pad = np.pad(raw, ((8, 8), (0, 0)), "wrap")  # wraps so the GIF loops
  win = np.hanning(13); win /= win.sum()
  out = np.stack([np.convolve(pad[:, i], win, "same")[8:-8] for i in range(13)], 1)
  for _ in range(2):  # motor speed limit, twice so the loop point agrees
    for i in range(len(out)):
      out[i, 6:10] = np.clip(out[i, 6:10], out[i-1, 6:10]-0.085, out[i-1, 6:10]+0.085)
  return out

choreo.score = score
ref, worst = choreo.solve()
print("seconds", len(ref)*DT, "worst foot error mm", round(worst*1e3, 2))

folder = os.path.join(ROOT, "robot", "robot")
xml = open(os.path.join(folder, "scene.xml")).read()
for a, b in [('rgb1=".93 .95 .98" rgb2=".75 .82 .9"', 'rgb1=".0235 .0196 .0157" rgb2=".0235 .0196 .0157"'),
             ('rgb1=".80 .84 .88" rgb2=".74 .79 .84"', 'rgb1=".075 .064 .053" rgb2=".098 .084 .070"'),
             ('<visual>', '<visual><rgba haze=".0235 .0196 .0157 1"/>')]:
  xml = xml.replace(a, b)
os.chdir(folder)
m = mujoco.MjModel.from_xml_string(xml.replace('file="tripod.xml"', f'file="{folder}/tripod.xml"'))
d = mujoco.MjData(m)
names = [f"{f}_{j}" for f in ("FL","FR","B") for j in ("hip_yaw","hip_pitch","knee")] + ["L_shoulder","L_elbow","R_shoulder","R_elbow"]
adr = [m.jnt_qposadr[m.joint(n).id] for n in names]
cam = mujoco.MjvCamera(); cam.azimuth, cam.elevation, cam.distance = 200, -12, .75; cam.lookat[:] = 0, 0, .17
labels = ["beak", "wings", "wiggle", "claps", "swing", "swing"]
frames = []
with mujoco.Renderer(m, 480, 480) as r:
  for i in range(0, len(ref), 3):
    d.qpos[:7] = ref[i, :7]; d.qpos[adr] = ref[i, 7:20]
    mujoco.mj_forward(m, d); r.update_scene(d, cam); frames.append(Image.fromarray(r.render()))
out = os.path.join(ROOT, "dance", "tripp-chicken-dance.gif")
frames[0].save(out, save_all=True, append_images=frames[1:], duration=60, loop=0, optimize=True)
sheet = Image.new("RGB", (1440, 960))
for n, t in enumerate([0.75, 2.75, 5.6, 6.75, 8.5, 10.5]):
  sheet.paste(frames[int(t/0.06)], ((n % 3)*480, (n//3)*480))
sheet.save(os.path.join(ROOT, "dance", "sheet.png"))
print(os.path.getsize(out)/1e6, "MB")
