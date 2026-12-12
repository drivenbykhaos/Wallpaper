"""Analytic Mangekyo Sharingan shader (Itachi's three-blade pattern). Resolution independent."""
import numpy as np
from fx import fbm_tile, sample_tile

SEG = 2 * np.pi / 4
TWIST = -1.9
_fib = fbm_tile(256, 8, 4, 77)

def pattern_black(rho, a, R):
    """Return 0..1 'black ink' coverage of the Mangekyo for normalized radius rho, pattern angle a."""
    px = R                                                  # px per unit rho
    u = np.mod(a + SEG / 2, SEG) - SEG / 2
    s = (rho - 0.175) / 0.77
    inside = (s > 0) & (s < 1)
    bump = np.maximum(np.sin(np.pi * np.clip(s, 0, 1)), 0) ** 0.72
    wid = 0.50 * bump
    blade = np.clip((wid - np.abs(u)) * rho * px + 0.5, 0, 1) * inside
    pupil = np.clip((0.100 - rho) * px + 0.5, 0, 1)
    ring = np.clip(np.minimum(rho - 0.138, 0.168 - rho) * px + 0.5, 0, 1)
    limbus = np.clip((rho - 0.955) * px + 0.5, 0, 1)
    return np.maximum.reduce([blade, pupil, ring, limbus])

def pattern_angle(theta, rho, rot, swirl=0.0):
    return theta + rot + TWIST * rho + swirl * (1.0 - np.clip(rho, 0, 1)) ** 2

def sharingan(h, w, cx, cy, R, rot, swirl=0.0, act=1.0, x0=0, y0=0):
    """Render iris into an (h,w) tile whose pixel (0,0) is at screen (x0,y0).
    Returns rgb float32 (h,w,3) and alpha (h,w) (1 inside the iris disc)."""
    xs = (np.arange(w, dtype=np.float32) + x0 - cx)[None, :]
    ys = (np.arange(h, dtype=np.float32) + y0 - cy)[:, None]
    r = np.sqrt(xs * xs + ys * ys); th = np.arctan2(ys, xs)
    rho = r / R
    black = pattern_black(rho, pattern_angle(th, rho, rot, swirl), R) * act
    # radial fibres + red gradient
    fib = sample_tile(_fib, th / (2 * np.pi) * 1.0 + 0.0 * rho, rho * 0.9)
    red_in = np.array([0.92, 0.05, 0.06], np.float32); red_out = np.array([0.50, 0.00, 0.035], np.float32)
    t = np.clip(rho, 0, 1)[..., None] ** 1.3
    base = red_in * (1 - t) + red_out * t
    base = base * (0.82 + 0.36 * fib[..., None])
    # slight inner glow hugging the ink edges
    dark_iris = np.array([0.045, 0.025, 0.025], np.float32)
    base = dark_iris * (1 - act) + base * act
    ink = np.array([0.012, 0.0, 0.008], np.float32)
    rgb = base * (1 - black[..., None]) + ink * black[..., None]
    if act < 1:    # unawakened eye still has a black pupil
        pup = np.clip((0.11 - rho) * R + 0.5, 0, 1)[..., None]
        rgb = rgb * (1 - pup) + ink * pup
    alpha = np.clip((1.0 - rho) * R + 0.5, 0, 1)
    return rgb.astype(np.float32), alpha.astype(np.float32)
