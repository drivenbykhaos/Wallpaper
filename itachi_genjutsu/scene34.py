"""Scenes 3+4: wake bound to the cross, then look around the endless field of crosses (first person)."""
import numpy as np
from config import *
from fx import *
from domain import Domain, Cam

T0 = T2_END
LOOK = [  # t, yaw deg, pitch deg
    (T0, 0, -12), (17.8, -4, -20), (19.6, -76, -32), (21.4, -76, -32), (23.6, 76, -32), (25.4, 76, -32),
    (27.4, 0, -72), (28.8, 0, -72), (30.4, 0, 0), (31.2, 0, 0), (32.9, -72, 1), (33.7, -72, 1),
    (35.0, 70, 1), (T34_END - 0.9, 70, 1), (T34_END, 0, 3),
]
_dom = None
def domain():
    global _dom
    if _dom is None: _dom = Domain()
    return _dom

def lid_open(t):
    return float(np.interp(t, [T0, T0 + 0.8, 16.9, 17.1, 17.25, 18.4, 99], [0, 0, 0.55, 0.55, 0.08, 1.0, 1.0]))

def look(t):
    k = spline([(a, [b, c]) for a, b, c in LOOK], t)
    yaw = np.deg2rad(k[0] + 0.8 * np.sin(t * 0.5)); pitch = np.deg2rad(k[1] + 0.7 * np.sin(2 * np.pi * t / 4.2))
    roll = np.deg2rad(0.6 * np.sin(2 * np.pi * t / 5.3))
    return yaw, pitch, roll

def render(t):
    dom = domain(); yaw, pitch, roll = look(t)
    cam = Cam((0, 0, 0), yaw, pitch, roll)
    a = dom.frame(cam, t, g=1.0, fpv=True)
    return post(a, t)

def post(a, t):
    o = lid_open(t); foc = float(smoother((t - 15.9) / 2.9))
    a = blur(a, 16 * S * (1 - foc))
    a = a * vignette(H, W, 1.5, 0.55 - 0.1 * foc)
    a = a * (0.55 + 0.45 * foc)
    a = a * eyelids(H, W, o)
    return a
