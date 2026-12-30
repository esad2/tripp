"""How often does Tripp get the ball 0.5 m in the asked direction within 20 s?"""
import sys, numpy as np, ball
env = ball.Push(256, seed=123)
env.reset(np.arange(256))
brain = ball.Steer(sys.argv[1]).brain
start = env.parts()[4].copy()
best, when, fell = np.zeros(256), np.full(256, np.nan), np.zeros(256, bool)
for t in range(100):
    o = env.obs()[0]
    a = np.array([brain.think(x) for x in o])
    _, done = env.step(a)
    ball_now = env.parts()[4]
    along = np.sum((ball_now - start) * env.aim, 1)
    along[fell] = -9
    best = np.maximum(best, along)
    when[np.isnan(when) & (best > 0.5)] = (t + 1) * 0.2
    fell |= done
print(f"reached 0.5 m: {np.mean(best > .5):.0%}  median time {np.nanmedian(when) if (best > .5).any() else 0:.1f} s  median push {np.median(best):.2f} m  falls {fell.mean():.0%}")
