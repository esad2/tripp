# Training Tripp

Tripp learns by trial and error (reinforcement learning, PPO) in the MuJoCo physics simulator.
Thousands of copies practise at once, each built slightly differently. No motion capture is used.

## Set up

You need Python 3.13. No graphics card is needed. Times below are for a 4-core Linux machine.

    cd training
    python -m venv .venv
    source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    export JAX_PLATFORMS=cpu           # Windows PowerShell: $env:JAX_PLATFORMS="cpu"
    mkdir out

Run every command from the `training` folder.

## Rebuild the training scene (only after changing the design)

    python make_tripod.py              # robot/ model -> tripod.xml, tripod_full.xml, tripod_look.npz
    python choreo.py                   # dance moves  -> dance.npy

## Lessons

Each run saves `NAME.npz` (the brain) and `NAME.npz.progress` (to carry on with `--resume`).
You can stop at any time.

### Walking

    python practice.py Walk --minutes 30 --out out/walk.npz
    python practice.py Walk --minutes 22 --out out/walk.npz --resume --std -1.6

Then make it faster and able to cross low things:

    python practice.py Fast  --minutes 9 --out out/walk.npz --resume
    python practice.py Rough --minutes 9 --out out/walk.npz --resume

### Getting up

    python practice.py GetUp --minutes 30 --out out/getup.npz --gamma 0.99 --entropy 0.008

### Chicken Dance

    python practice.py Dance --minutes 25 --out out/dance.npz --std -1.6

The dance is learned from the scripted moves in `choreo.py`.

### Pushing a ball

A second, smaller brain that gives orders to the walking brain. It practises with `walker.npz`;
replace that file to use your own walking brain.

    python practice.py Push --minutes 29 --out out/ball.npz
    python evalpush.py out/ball.npz

### Steering round things in town

Practised in a flat, fast copy of the town. The two arguments are minutes and a name for the output.

    python train_navigator.py 16 out/street

It writes `out/street.npz`. `walk_response.npz` records how fast the walking brain really goes for
each command, so measure it again if you change the walk a lot.

## Check a brain

    python judge.py out/walk.npz       # speed, foot lift, slipping, motor load
    python course.py out/walk.npz      # distance covered over cables, rugs and steps

## Use your brain in the programs

Copy it into `run/` under the matching name (keep a copy of the old one):

| Skill | File in `run/` |
|---|---|
| Walking | `tripod_brain.npz` |
| Getting up | `tripod_getup.npz` |
| Dance | `tripod_dance.npz` |
| Ball | `tripod_ball.npz` |
| Town steering | `tripod_street.npz` |

## The shipped brains

| Skill | Training | Result in simulation |
|---|---|---|
| Walking | about 52 min, then 9 min Fast and 9 min Rough | 0.19 m/s forward of 0.35 asked, no falls on the test courses without steps of 20 mm |
| Getting up | 30 min | stood up in 40 of 40 random falls (tested with the earlier walk) |
| Dance | 25 min | follows the moves to about 0.4 degrees |
| Ball | 29 min | ball moved 0.5 m the asked way in 40 of 40 tries |
| Town steering | about 16 min | about half the car bumps of no avoidance; still bumps |

More numbers are in [training/RESULTS.md](../training/RESULTS.md).

## Things learned the hard way

- Forward speed dropped when every foot was forced to step. Extra reward for the lagging foot fixed
  the dragging, and the later Fast lesson won some speed back.
- A fresh slow, high-stepping lesson (`Climb`) walks faster but stops stepping one back foot.
- The first layout, with two legs in front, dragged its single back foot because the balance point
  sat too far back. Moving the single leg to the front fixed it.
- `MjData` must be made from the model that has the extra objects, or MuJoCo crashes.

## Earlier method

The first walking brain was trained on a free Google Colab graphics card with MuJoCo Playground.
That notebook is in `history/colab/`. It is for the old leg layout.
