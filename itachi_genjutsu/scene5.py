"""Scene 5 - the camera rises above the cross, reveals the endless field, rotates, and the field becomes the red pattern."""
import numpy as np
from config import *
from fx import *
from domain import *
import domain as dm
import sharingan as shm
import scene1, scene34

T0 = T34_END
U_DUR = T_END - T0
H_FINAL = F_PX * R_PAT / IRIS_R_END
TGT = np.array([0.0, -1.6, 0.0])
_cache = {}

def orbit(u):
    e = float(smoother(u)); dist = 4.0 * (H_FINAL / 4.0) ** (e ** 0.92)
    el = np.deg2rad(50 + 40 * float(smoother((u - 0.03) / 0.9)))
    psi = 2 * np.pi * 0.62 * float(smoother(u)) ** 1.3
    az = psi + np.pi
    pos = TGT + dist * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    if u >= 1.0: pos = np.array([0.0, WATER_Y + H_FINAL, 0.0])
    return pos, psi, -el

def final_cam():
    pos, psi, pit = orbit(1.0)
    return Cam((0, WATER_Y + H_FINAL, 0), psi, -np.pi / 2)

def calib():
    if 'c' in _cache: return _cache['c']
    c = final_cam()
    sx0, sy0, _ = c.project(np.array([100.0, WATER_Y, 0.0])); sx1, sy1, _ = c.project(np.array([0.0, WATER_Y, 100.0]))
    a0 = np.arctan2(sy0 - H / 2, sx0 - W / 2); a1 = np.arctan2(sy1 - H / 2, sx1 - W / 2)
    sig = 1.0 if np.sin(a1 - a0) > 0 else -1.0
    _cache['c'] = (sig, a0)
    return _cache['c']

def render(t):
    dom = scene34.domain(); u = float(np.clip((t - T0) / U_DUR, 0, 1))
    pos, psi, pit = orbit(u); w = float(smoothstep(0.0, 0.2, u))
    cam = Cam(w * pos, w * psi, 0.05 * (1 - w) + w * pit)
    hc = cam.pos[1] - WATER_Y
    g = max(1.0, hc / 22.0)
    sig, a0 = calib()
    red = float(smoothstep(0.60, 0.88, u))
    paint = dict(red=red, sig=sig, a0=a0, rot=scene1.A_END) if red > 0 else None
    redinfo = None
    if red > 0:
        P = dom.P; rho = np.hypot(P[:, 0], P[:, 1]) / R_PAT; phi = np.arctan2(P[:, 1], P[:, 0])
        a = shm.pattern_angle(sig * phi + a0, rho, scene1.A_END)
        blk = shm.pattern_black(rho, a, 40.0)
        redinfo = dict(w=np.where(rho < 1.0, red, 0.0) * np.ones(len(P)), blk=blk)
    a = dom.frame(cam, t, g=g, fpv=False, head=(hc < 60), paint=paint, redinfo=redinfo)
    a = a * (1 - 0.25 * float(smoothstep(0.3, 0.8, u)))
    a = a * vignette(H, W, 1.6, 0.45)
    fade_in = float(smoothstep(0.0, 0.02, u))
    a = scene1.finish(a, t, strong=red > 0.3)
    # crossfade to the exact opening composition (also the loop seam)
    f = float(smoothstep(0.90, 1.0, u))
    if f > 0:
        rgb, al = shm.sharingan(H, W, W / 2, H / 2, IRIS_R_END, scene1.A_END)
        pure = scene1.finish(rgb * al[..., None], t, strong=True)
        a = a * (1 - f) + pure * f
    return a
