import sys, onnx, numpy as np
from onnx import numpy_helper
import onnxruntime as ort
import train; from robot import Robot
g = {i.name: numpy_helper.to_array(i) for i in onnx.load(sys.argv[1]).graph.initializer}
mean = next(v for k, v in g.items() if 'sub/' in k); rec = next(v for k, v in g.items() if 'recip' in k)
layers = [tuple(next(v for k, v in g.items() if f'hidden_{i}_1/{n}' in k) for n in ('Cast', 'BiasAdd')) for i in range(4)]
env = train.load_env('go1', 'jax', 8)
train.export(sys.argv[2], env, mean, 1 / rec, layers)
b = Robot(sys.argv[2]); s = ort.InferenceSession(sys.argv[1]); r = np.random.default_rng(0)
print('gap', max(np.abs(s.run(None, {'obs': o[None]})[0][0] - b.think(o)).max() for o in r.normal(size=(50, 48)).astype('f')))
