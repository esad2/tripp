"""The layout of the toy town: walls, posts, footpaths and road lanes. Plain numbers only."""

import heapq

import numpy as np

HALF = 2.2          # The town is 4.4 m square.
ROAD = 0.30         # Half the width of each street.
WALK = 0.52         # Middle of the footpaths, out from the middle of a street.
LANE = 0.15
DOOR = 0.36         # Width of a doorway.

SHOPS = {  # name: (which corner, wall colour, sign colour)
    "bakery": ((-1, 1), (0.93, 0.78, 0.55), (0.85, 0.35, 0.2)),
    "library": ((1, 1), (0.65, 0.75, 0.88), (0.2, 0.3, 0.7)),
    "toy shop": ((1, -1), (0.9, 0.62, 0.68), (0.75, 0.15, 0.45)),
    "home": ((-1, -1), (0.68, 0.85, 0.62), (0.2, 0.55, 0.3)),
}


def shop_walls(corner):
  """Five walls as (x1, y1, x2, y2). The doorway faces the east-west street."""
  sx, sy = corner
  left, right = sx * 1.45 - 0.42, sx * 1.45 + 0.42
  front, back = sy * 1.05, sy * 1.85
  mid = sx * 1.45
  return [(left, back, right, back), (left, front, left, back), (right, front, right, back),
          (left, front, mid - DOOR / 2, front), (mid + DOOR / 2, front, right, front)]


WALLS = [w for corner, _, _ in SHOPS.values() for w in shop_walls(corner)]
WALLS += [(-HALF, -HALF, HALF, -HALF), (-HALF, HALF, HALF, HALF),
          (-HALF, -HALF, -HALF, HALF), (HALF, -HALF, HALF, HALF)]
# Lamp posts and trees: (x, y, radius).
TREES = [(sx * 0.95, sy * 0.72, 0.045) for sx in (-1, 1) for sy in (-1, 1)]
LAMPS = [(sx * 0.37, sy * 0.95, 0.018) for sx in (-1, 1) for sy in (-1, 1)]
POSTS = TREES + LAMPS

# Footpath points and which ones join up.
NODES, LINKS = {}, {}


def _link(a, b):
  LINKS.setdefault(a, []).append(b)
  LINKS.setdefault(b, []).append(a)


for sx in (-1, 1):
  for sy in (-1, 1):
    NODES[f"corner{sx}{sy}"] = (sx * WALK, sy * WALK)
    NODES[f"east{sx}{sy}"] = (sx * 1.45, sy * WALK)
    NODES[f"north{sx}{sy}"] = (sx * WALK, sy * 1.45)
    _link(f"corner{sx}{sy}", f"east{sx}{sy}")
    _link(f"corner{sx}{sy}", f"north{sx}{sy}")
for name, (corner, _, _) in SHOPS.items():
  sx, sy = corner
  NODES[f"door:{name}"] = (sx * 1.45, sy * 0.86)
  NODES[name] = (sx * 1.45, sy * 1.45)
  _link(f"east{sx}{sy}", f"door:{name}")
  _link(f"door:{name}", name)
for s in (-1, 1):
  _link(f"corner-1{s}", f"corner1{s}")    # Crossing the north-south street.
  _link(f"corner{s}-1", f"corner{s}1")    # Crossing the east-west street.
PARKS = [n for n in NODES if n.startswith("north")]


def nearest(point):
  return min(NODES, key=lambda n: np.hypot(*(np.subtract(NODES[n], point))))


def route(start, goal):
  """The shortest way along the footpaths, as a list of node names."""
  queue, seen = [(0.0, start, [start])], set()
  while queue:
    far, node, path = heapq.heappop(queue)
    if node == goal:
      return path
    if node in seen:
      continue
    seen.add(node)
    for n in LINKS[node]:
      step = np.hypot(*np.subtract(NODES[n], NODES[node]))
      heapq.heappush(queue, (far + step, n, path + [n]))
  return [start]


def crossing(a, b):
  """0 if walking a to b crosses the north-south street, 1 if east-west, else None."""
  (x1, y1), (x2, y2) = NODES[a], NODES[b]
  if x1 * x2 < 0 and abs(y1) <= WALK and abs(y2) <= WALK:
    return 0
  if y1 * y2 < 0 and abs(x1) <= WALK and abs(x2) <= WALK:
    return 1
  return None
