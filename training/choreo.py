"""The Chicken Dance at 120 beats a minute, written as body moves on the beat
and turned into joint angles.
"""

import os

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DT, BEAT = 0.02, 0.5
FEET = ("BL", "BR", "F")
tau = 2 * np.pi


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

BARS = 6  # beak, wings, wiggle, claps, then two bars of swing


def score():
  """Every tick of the dance, with changes between moves blended smoothly."""
  n = round(BARS * 4 * BEAT / DT)
  raw = np.array([moves(i * DT / BEAT) for i in range(n)])
  raw = np.vstack([np.zeros((25, 13)), raw, np.repeat(raw[-1:], 25, 0), np.zeros((35, 13))])
  pad = np.pad(raw, ((8, 8), (0, 0)), "edge")
  win = np.hanning(13)
  win /= win.sum()
  out = np.stack([np.convolve(pad[:, i], win, "same")[8:-8] for i in range(13)], 1)
  out[:, 10:] = raw[:, 10:]
  for i in range(1, len(out)):  # The arm motors can only turn so fast.
    out[i, 6:10] = np.clip(out[i, 6:10], out[i - 1, 6:10] - 0.085, out[i - 1, 6:10] + 0.085)
  return out


def solve():
  """Leg angles that put the body where the dance wants it, feet on the floor."""
  m = mujoco.MjModel.from_xml_path(os.path.join(HERE, "tripod_full.xml"))
  d = mujoco.MjData(m)
  mujoco.mj_resetDataKeyframe(m, d, 0)
  mujoco.mj_forward(m, d)
  ids = [m.geom("foot_" + f).id for f in FEET]
  plant = d.geom_xpos[ids].copy()
  low, high = m.jnt_range[1:10].T
  plan, out, worst = score(), [], 0
  legs = np.zeros(9)
  pivot = np.array([0, 0, 0.13])  # The body tilts about its hips.
  for row in plan:
    x, y, z, roll, pitch, yaw = row[:6]
    q = np.zeros(4)
    mujoco.mju_euler2Quat(q, np.array([roll, pitch, yaw]), "XYZ")
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    base = np.array([x, y, z]) + pivot - R.reshape(3, 3) @ pivot
    goal = plant + np.outer(row[10:], [0, 0, 1])
    for _ in range(30):
      d.qpos[:3], d.qpos[3:7], d.qpos[7:16] = base, q, legs
      mujoco.mj_kinematics(m, d)
      mujoco.mj_comPos(m, d)
      err = (goal - d.geom_xpos[ids]).reshape(-1)
      if np.abs(err).max() < 1e-5:
        break
      J = np.vstack([_jac(m, d, i)[:, 6:15] for i in ids])
      legs = np.clip(legs + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(9), err),
                     low * 0.97, high * 0.97)
    worst = max(worst, np.abs(err).max())
    out.append(np.concatenate([base, q, legs, row[6:10], row[10:]]))
  return np.array(out), worst


def _jac(m, d, geom):
  j = np.zeros((3, m.nv))
  mujoco.mj_jacGeom(m, d, j, None, geom)
  return j


if __name__ == "__main__":
  ref, worst = solve()
  np.save(os.path.join(HERE, "dance.npy"), ref)
  v = np.abs(np.diff(ref[:, 7:20], axis=0)).max(0) / DT
  print("ticks", len(ref), "seconds", len(ref) * DT, "worst foot error mm", round(worst * 1e3, 2))
  print("fastest joint rad/s", np.round(v, 1))
  print("range used", np.round(np.degrees(ref[:, 7:16].min(0))), np.round(np.degrees(ref[:, 7:16].max(0))))
