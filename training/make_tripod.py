"""Turns the design thread's model into a training scene and a good-looking driving scene."""
import re, json, numpy as np, mujoco, pathlib
HERE = pathlib.Path(__file__).resolve().parent
D = HERE.parent / 'robot' / 'robot'; x = (D / 'tripod.xml').read_text()
x = x.replace('<option timestep="0.002" integrator="implicitfast"/>',
  '<option timestep="0.004" integrator="Euler" iterations="3" ls_iterations="6"><flag eulerdamp="disable"/></option>')
# Only the floor is solid to the robot; the body parts pass through each other.
x = x.replace('<default class="col"><geom group="3" mass="0" friction="0.6"/>', '<default class="col"><geom group="3" mass="0" contype="0" conaffinity="COL"/>')
x = x.replace('<geom group="3" mass="0" friction="1 0.02 0.001" condim="4" solref="0.006 1"/>', '<geom group="3" mass="0" contype="0" conaffinity="1" condim="3" solref="0.01 1"/>')
x = re.sub(r'<contact>.*?</contact>|<keyframe>.*?</keyframe>', '', x, flags=re.S)
x = re.sub(r'<sensor>.*?</sensor>', '''<sensor>
    <gyro name="gyro" site="imu"/><velocimeter name="local_linvel" site="imu"/>
    <framezaxis name="upvector" objtype="site" objname="imu"/>
''' + ''.join(f'    <framelinvel name="{f}_vel" objtype="geom" objname="foot_{f}"/><contact name="{f}_floor_found" geom1="foot_{f}" geom2="floor" reduce="mindist" num="1" data="found"/>\n' for f in ('BL', 'BR', 'F')) + '''  </sensor>
  <keyframe><key name="home" qpos="0 0 0.001 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0"/></keyframe>''', x, flags=re.S)
floor = '<geom name="floor" type="plane" size="0 0 .05" material="grid" contype="1" conaffinity="0" priority="1" condim="3" friction="0.8"/>'
look = '''<statistic center="0 0 .16" extent=".45"/>
  <visual><headlight diffuse=".45 .45 .45" ambient=".35 .35 .35" specular=".1 .1 .1"/><map znear="0.02" shadowclip="2"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1=".45 .55 .68" rgb2=".10 .12 .16" width="256" height="256"/>
    <texture name="grid" type="2d" builtin="checker" mark="edge" rgb1=".20 .24 .31" rgb2=".25 .30 .38" markrgb=".42 .5 .62" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" texuniform="true"/>
  </asset>'''
x = x.replace('<worldbody>', look + '\n  <worldbody>\n    ' + floor + '', 1)
x = x.replace('<site name="imu" pos="0 0 .18"/>', '<site name="imu" pos="0 0 .18"/>\n      <light mode="trackcom" pos=".5 -.5 1.5" dir="-.35 .35 -1" directional="true"/>', 1)
train = x.replace('conaffinity="COL"', 'conaffinity="0"')
train = re.sub(r'\s*<geom class="vis".*?/>', '', train); train = re.sub(r'\s*<mesh .*?/>', '', train)
(HERE / 'tripod.xml').write_text(train)
# Driving, and training on a normal computer: every part is solid, to the floor and to each other.
drive = x.replace('contype="0" conaffinity="COL"', 'contype="2" conaffinity="3"').replace('contype="0" conaffinity="1" condim="3" solref', 'contype="2" conaffinity="3" condim="3" solref')
drive = drive.replace('meshdir="meshes"', '').replace('iterations="3" ls_iterations="6"', 'iterations="10" ls_iterations="20"')
drive = drive.replace('</actuator>', '</actuator>\n  <contact>' + ''.join(f'<exclude body1="Body" body2="{b}"/>' for b in ('Thigh_BL', 'Thigh_BR', 'Thigh_F', 'Upper_arm_L', 'Upper_arm_R')) + '</contact>', 1)
full = re.sub(r'\s*<geom class="vis".*?/>', '', drive); full = re.sub(r'\s*<mesh .*?/>', '', full)
full = full.replace('</sensor>', """  <framezaxis name="down" objtype="xbody" objname="world" reftype="site" refname="imu"/>
""" + ''.join(f'    <framepos name="{f}_pos" objtype="geom" objname="foot_{f}"/>\n' for f in ('BL', 'BR', 'F')) + ''.join(f'    <actuatorfrc name="{j}_f" actuator="{j}"/>\n' for j in re.findall(r'<position name="(.*?)"', full)) + '  </sensor>')
(HERE / 'tripod_full.xml').write_text(full); mujoco.MjModel.from_xml_string(full)
files = sorted(set(re.findall(r'file="(.*?)"', drive)))
assets = {f: (D / 'meshes' / f).read_bytes() for f in files}
a = mujoco.MjModel.from_xml_string(train); b = mujoco.MjModel.from_xml_string(drive, assets)
for k in ('body_mass', 'body_inertia', 'dof_damping', 'dof_armature', 'actuator_gainprm', 'jnt_range', 'actuator_ctrlrange'): assert np.allclose(getattr(a, k), getattr(b, k)), k
np.savez_compressed(HERE / 'tripod_look.npz', xml=np.array(drive), **{'asset:' + k: np.frombuffer(v, np.uint8) for k, v in assets.items()})
d = mujoco.MjData(a); mujoco.mj_resetDataKeyframe(a, d, 0)
for _ in range(1000): mujoco.mj_step(a, d)
print('stand: z', d.qpos[2], 'up', d.sensor('upvector').data[2], 'imu z', d.site('imu').xpos[2], 'mass', a.body_mass.sum(), 'legs', np.round(d.qpos[7:16], 3), 'torque', np.abs(d.actuator_force).max(), 'found', [d.sensor(f + '_floor_found').data[0] for f in ('BL', 'BR', 'F')])
