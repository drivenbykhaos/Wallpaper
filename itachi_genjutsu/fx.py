import numpy as np
from PIL import Image, ImageFilter
from config import W, H, S

def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, dtype=np.float32) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)

def smoother(x):
    t = np.clip(x, 0, 1)
    return t * t * t * (t * (t * 6 - 15) + 10)

def lerp(a, b, t):
    return a + (b - a) * t

def spline(keys, t):
    """Monotone cubic (PCHIP) through [(time, value|vector), ...] - holds stay flat."""
    ts = [k[0] for k in keys]
    vs = np.array([k[1] for k in keys], dtype=np.float64)
    if t <= ts[0]: return vs[0]
    if t >= ts[-1]: return vs[-1]
    i = max(j for j in range(len(ts)) if ts[j] <= t); i = min(i, len(ts) - 2)
    def slope(j):
        return (vs[j + 1] - vs[j]) / (ts[j + 1] - ts[j])
    def tang(j):
        if j <= 0 or j >= len(ts) - 1: return vs[j] * 0.0
        d0, d1 = slope(j - 1), slope(j)
        den = np.where(np.abs(d0 + d1) < 1e-12, 1.0, d0 + d1)
        return np.where(d0 * d1 > 0, 2 * d0 * d1 / den, 0.0)
    h = ts[i + 1] - ts[i]; s = (t - ts[i]) / h
    m0, m1 = tang(i) * h, tang(i + 1) * h
    return ((2*s**3-3*s**2+1) * vs[i] + (s**3-2*s**2+s) * m0 +
            (-2*s**3+3*s**2) * vs[i+1] + (s**3-s**2) * m1)

def fbm_tile(size, base, octs, seed, persistence=0.5):
    rng = np.random.default_rng(seed)
    out = np.zeros((size, size), np.float32); amp = 1.0; tot = 0.0; c = base
    for _ in range(octs):
        if c > size: break
        g = rng.random((c, c)).astype(np.float32)
        gp = np.pad(g, 2, mode='wrap'); sc = size // c
        im = Image.fromarray(gp).resize(((c + 4) * sc, (c + 4) * sc), Image.BICUBIC)
        out += amp * np.asarray(im)[2*sc:2*sc+size, 2*sc:2*sc+size]
        tot += amp; amp *= persistence; c *= 2
    out /= tot
    return (out - out.min()) / (out.max() - out.min() + 1e-9)

def sample_tile(tex, u, v):
    """Bilinear, wrapping sample of a square tile; u,v in tile units (1.0 = whole tile)."""
    n = tex.shape[0]
    x = u * n; y = v * n
    x0 = np.floor(x); y0 = np.floor(y); fx = (x - x0).astype(np.float32); fy = (y - y0).astype(np.float32)
    x0 = x0.astype(np.int64) % n; y0 = y0.astype(np.int64) % n
    x1 = (x0 + 1) % n; y1 = (y0 + 1) % n
    return ((tex[y0, x0] * (1 - fx) + tex[y0, x1] * fx) * (1 - fy) +
            (tex[y1, x0] * (1 - fx) + tex[y1, x1] * fx) * fy)

_vig = {}
def vignette(h, w, power=1.6, strength=0.55):
    k = (h, w, power, strength)
    if k not in _vig:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((x - w / 2) / (w / 2)) ** 2 + ((y - h / 2) / (h / 2)) ** 2) / 1.41
        _vig[k] = (1 - strength * np.clip(r, 0, 1) ** power)[..., None].astype(np.float32)
    return _vig[k]

def to_img(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))

def to_arr(im):
    return np.asarray(im, dtype=np.float32) / 255.0

def blur(a, radius):
    if radius < 0.3: return a
    return to_arr(to_img(a).filter(ImageFilter.GaussianBlur(radius)))

def bloom(a, thresh=0.55, strength=0.6, radius=18):
    h, w = a.shape[:2]
    sm = to_img(np.clip(a - thresh, 0, 1) * 2.2).resize((max(1, w // 4), max(1, h // 4)), Image.BILINEAR)
    sm = sm.filter(ImageFilter.GaussianBlur(radius * S / 4))
    up = to_arr(sm.resize((w, h), Image.BICUBIC))
    return a + up * strength

def grain(a, frame, amount=0.018):
    rng = np.random.default_rng(1000 + frame)
    n = rng.standard_normal((a.shape[0], a.shape[1], 1)).astype(np.float32)
    return a + n * amount

def eyelids(h, w, openness, droop=0.0):
    """Visibility mask (h,w,1) for a first-person blink. openness 0=closed 1=open."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (x / w - 0.5) * 2; yn = (y / h - 0.5) * 2
    o = float(openness)
    curve = 1 - 0.35 * xn ** 2                         # lids arch toward the center
    top = -1.25 * o * curve + (1 - o) * 0.18 * xn ** 2 + droop
    bot = 1.35 * o * curve - (1 - o) * 0.10 * xn ** 2
    feather = 0.10 + 0.20 * (1 - o)                    # softer edge while nearly closed
    m = smoothstep(top, top + feather, yn) * (1 - smoothstep(bot - feather, bot, yn))
    return m[..., None].astype(np.float32)
