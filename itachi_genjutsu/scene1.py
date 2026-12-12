"""Scene 1 - Itachi in the moonlit forest. Procedural forest (parallax layers) + vector Itachi."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from config import *
from fx import *
from sharingan import sharingan

# ---------------------------------------------------------------- timeline
T_HEAD0, T_HEAD1 = 4.6, 6.7          # head raises
T_ACT0, T_ACT1 = 6.5, 7.6            # Mangekyo activates
T_FILL = 10.35                       # pure iris fills screen from here

def _omega(u):                       # sharingan spin speed (rad/s)
    return 0.25 + 8.0 * smoothstep(7.2, 10.6, u) ** 2
_tt = np.linspace(0, T1_END, 4401)
_rot = np.concatenate([[0], np.cumsum((_omega(_tt[1:]) + _omega(_tt[:-1])) / 2 * np.diff(_tt))])
def iris_rot(t): return float(np.interp(t, _tt, _rot))
A_END = iris_rot(T1_END)

CAM_KEYS = [  # t, ln(s), focus x, focus y (figure units, y up negative), anchor y (frac of H)
    (0.0, [np.log(0.30), 0, -500, 0.60]),
    (4.0, [np.log(0.55), 0, -620, 0.57]),
    (6.8, [np.log(3.2), 0, -900, 0.52]),
    (8.4, [np.log(24.0), -23, -912, 0.50]),
    (9.5, [np.log(78.0), -23, -912, 0.50]),
    (T_FILL, [np.log(153.0), -23, -912, 0.50]),
]
def cam(t):
    v = spline(CAM_KEYS, t); return float(np.exp(v[0])), v[1], v[2], v[3]

# ---------------------------------------------------------------- forest
def _leaf(d, x, y, a, L, col):
    c, s = np.cos(a), np.sin(a); w = L * 0.45
    d.polygon([(x + c*L, y + s*L), (x - s*w, y + c*w), (x - c*L*0.6, y - s*L*0.6), (x + s*w, y - c*w)], fill=col)

def _branch(d, x, y, ang, L, wd, depth, rng, col, tips):
    x2 = x + np.cos(ang) * L; y2 = y + np.sin(ang) * L
    d.line([(x, y), (x2, y2)], fill=col, width=max(1, int(wd)))
    if depth == 0: tips.append((x2, y2)); return
    for _ in range(rng.integers(2, 4)):
        _branch(d, x2, y2, ang + rng.uniform(-0.9, 0.9), L * rng.uniform(0.55, 0.78), wd * 0.6, depth - 1, rng, col, tips)

def _tree_layer(seed, xs, wr, base, tone, leaf, leafsize, Wc, Hc, blur_r, roots=False):
    rng = np.random.default_rng(seed)
    im = Image.new('RGBA', (Wc, Hc), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    by = base * Hc
    tips_all = []
    for x in xs:
        w = rng.uniform(*wr) * S; bend = rng.uniform(-0.04, 0.04) * Wc
        ys = np.linspace(by, -40, 16); L = []; R = []
        for yy in ys:
            f = (by - yy) / by
            cx = x + bend * f * f; ww = w * (1 - 0.30 * f) * (1 + (0.9 * max(0, 0.08 - f) / 0.08 if roots else 0))
            L.append((cx - ww / 2, yy)); R.append((cx + ww / 2, yy))
        col = tuple(int(255 * c * rng.uniform(0.85, 1.15)) for c in tone) + (255,)
        d.polygon(L + R[::-1], fill=col)
        if roots:
            for sgn in (-1, 1):
                for _ in range(2):
                    ang = rng.uniform(0.05, 0.35); ln = w * rng.uniform(1.5, 3.0)
                    d.line([(x + sgn * w * 0.4, by - 4), (x + sgn * (w * 0.4 + ln), by + ln * ang)], fill=col, width=int(w * 0.28))
        bcol = tuple(int(255 * c * 0.9) for c in tone) + (255,)
        for _ in range(rng.integers(5, 9)):
            f = rng.uniform(0.25, 0.92); yb = by - f * by; cxb = x + bend * f * f
            side = rng.choice([-1, 1]); ang = (-np.pi / 2) + side * rng.uniform(0.5, 1.2)
            _branch(d, cxb, yb, ang, rng.uniform(0.07, 0.16) * Hc, max(2, w * 0.16), 3, rng, bcol, tips_all)
    greens = [(0.07, 0.17, 0.15), (0.10, 0.23, 0.19), (0.13, 0.28, 0.23), (0.05, 0.13, 0.13), (0.17, 0.33, 0.29)]
    for (tx, ty) in tips_all:
        for _ in range(int(leaf)):
            g = greens[rng.integers(len(greens))]
            col = tuple(int(255 * c * tone[0] / 0.1 ** 0 * 0 + 255 * c * rng.uniform(0.7, 1.15)) for c in g) + (255,)
            _leaf(d, tx + rng.normal(0, leafsize * 3), ty + rng.normal(0, leafsize * 2.4), rng.uniform(0, 6.28), leafsize * 0.5 * S * rng.uniform(0.7, 1.4), col)
    if blur_r > 0: im = im.filter(ImageFilter.GaussianBlur(blur_r * S))
    a = np.asarray(im, dtype=np.float32) / 255.0
    alpha = a[..., 3]
    bark = fbm_tile(512, 32, 3, seed)[:Hc if Hc < 512 else 512, :Wc if Wc < 512 else 512]
    # bark streaks & moon rim light (left edge)
    yy, xx = np.mgrid[0:Hc, 0:Wc]
    streak = sample_tile(fbm_tile(256, 4, 4, seed + 1), xx / (24.0 * S * 8), yy / (2000.0 * S))
    a[..., :3] *= (0.7 + 0.6 * streak)[..., None]
    rim = np.clip(alpha - np.roll(alpha, int(8 * S), axis=1), 0, 1)
    a[..., :3] += rim[..., None] * np.array([0.20, 0.34, 0.46], np.float32) * (0.6 + 0.4 * leaf / (leaf + 1))
    return to_img(np.dstack([np.clip(a[..., :3], 0, 1), alpha]).astype(np.float32)) if False else \
        Image.fromarray((np.dstack([np.clip(a[..., :3], 0, 1), alpha]) * 255).astype(np.uint8), 'RGBA')

class Forest:
    def __init__(self):
        Wc, Hc = int(W * 1.5), int(H * 1.5); self.Wc, self.Hc = Wc, Hc
        rng = np.random.default_rng(5)
        def xs(n, gap=0.17):
            out = []
            while len(out) < n:
                x = rng.uniform(0, Wc)
                if abs(x - Wc / 2) > gap * Wc: out.append(x)
            return out
        # (depth, base_y, builder)
        self.layers = []
        spec = [
            (4.0, 0.53, xs(12), (14, 26), (0.17, 0.25, 0.31), 14, 5, 2.5, False),
            (2.7, 0.56, xs(8), (26, 44), (0.11, 0.17, 0.21), 18, 7, 1.5, False),
            (1.8, 0.62, xs(6), (44, 80), (0.065, 0.10, 0.12), 22, 11, 0.7, True),
            (1.2, 0.76, [Wc * 0.12, Wc * 0.88, Wc * 0.30], (90, 150), (0.035, 0.055, 0.065), 26, 17, 0.0, True),
            (0.85, 1.0, [Wc * 0.02, Wc * 0.99], (170, 240), (0.015, 0.025, 0.03), 30, 24, 0.0, True),
        ]
        for i, (dep, base, xl, wr, tone, leaf, ls, br, roots) in enumerate(spec):
            self.layers.append((dep, _tree_layer(30 + i, xl, wr, base, tone, leaf, ls, Wc, Hc, br, roots)))
        # ground (covers y > horizon) in canvas coordinates
        g = np.zeros((Hc, Wc, 4), np.float32)
        hor = 0.5 * Hc
        yy, xx = np.mgrid[0:Hc, 0:Wc].astype(np.float32)
        n1 = sample_tile(fbm_tile(256, 4, 5, 8), xx / Wc * 2, yy / Hc * 2)
        t = np.clip((yy - hor) / (Hc - hor), 0, 1)
        base = (np.array([0.10, 0.14, 0.15]) * (1 - t[..., None]) + np.array([0.035, 0.05, 0.045]) * t[..., None])
        dirt = np.array([0.10, 0.075, 0.055]); moss = np.array([0.05, 0.11, 0.08])
        m = n1[..., None]
        col = base * (0.7 + 0.6 * m) + (dirt * np.clip(m - 0.5, 0, 1) + moss * np.clip(0.5 - m, 0, 1)) * (0.4 + 0.8 * t[..., None, None][..., 0])
        g[..., :3] = col; g[..., 3] = (yy > hor - 2)
        gi = to_img(g[..., :3]).convert('RGBA'); d = ImageDraw.Draw(gi)
        for _ in range(2600):   # fallen leaves, flattened by perspective
            y = hor + (Hc - hor) * rng.random() ** 1.7; f = (y - hor) / (Hc - hor)
            x = rng.uniform(0, Wc); L = (3 + 26 * f) * S
            c = [(0.20, 0.17, 0.08), (0.13, 0.20, 0.12), (0.25, 0.14, 0.07), (0.09, 0.12, 0.10)][rng.integers(4)]
            c = tuple(int(255 * v * (0.5 + 0.5 * (1 - f * 0.5)) * rng.uniform(0.7, 1.2)) for v in c) + (255,)
            a = rng.uniform(0, 3.14); cx, sx = np.cos(a), np.sin(a)
            d.polygon([(x + cx*L, y + sx*L*0.3), (x - sx*L*0.4, y + cx*L*0.15), (x - cx*L, y - sx*L*0.3), (x + sx*L*0.4, y - cx*L*0.15)], fill=c)
        gi = gi.filter(ImageFilter.GaussianBlur(0.8 * S))
        # clearing: moonlit pool
        pool = np.zeros((Hc, Wc), np.float32)
        pool = np.exp(-(((xx - Wc / 2) / (0.30 * Wc)) ** 2 + ((yy - 0.64 * Hc) / (0.06 * Hc)) ** 2))
        ga = np.asarray(gi, np.float32)[..., :3] / 255.0
        ga += pool[..., None] * np.array([0.10, 0.18, 0.22], np.float32)
        ga[..., :3] *= 1.0
        alpha = np.clip((yy - hor) / 6.0 + 0.5, 0, 1)
        self.ground = Image.fromarray((np.dstack([np.clip(ga, 0, 1), alpha]) * 255).astype(np.uint8), 'RGBA')
        # sky + moon glow + light shafts (screen space)
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        v = y / H
        sky = np.array([0.025, 0.055, 0.085]) * (1 - v[..., None]) + np.array([0.20, 0.30, 0.38]) * np.clip(1 - np.abs(v[..., None] - 0.5) * 3.2, 0, 1)
        mx, my = 0.68 * W, 0.17 * H
        glow = np.exp(-(((x - mx) / (0.22 * W)) ** 2 + ((y - my) / (0.12 * H)) ** 2))
        sky = sky + glow[..., None] * np.array([0.45, 0.58, 0.72])
        self.sky = np.clip(sky, 0, 1).astype(np.float32)
        ang = np.deg2rad(18); u = (x - mx) * np.cos(ang) - (y - my) * np.sin(ang)
        shaft = sample_tile(fbm_tile(256, 16, 3, 99), u / (0.9 * W) + 0.3, np.zeros_like(u) + 0.2)
        shaft = np.clip((shaft - 0.45) * 3.0, 0, 1) * np.clip((y - my) / (0.5 * H), 0, 1) * np.exp(-np.abs(u) / (0.55 * W))
        self.shafts = (to_arr(to_img(shaft[..., None].repeat(3, 2)).filter(ImageFilter.GaussianBlur(10 * S)))[..., 0] * np.clip(1.25 - v, 0, 1)).astype(np.float32)
        self.fogtex = [fbm_tile(256, 4, 5, 60 + i) for i in range(3)]
        self.leafp = np.random.default_rng(11).random((36, 6))
        self.dust = None

    def layer_img(self, im, scale, ox, oy, sway):
        Wc, Hc = im.size
        vw, vh = W / (scale * Wc / W), H / (scale * Hc / H)   # visible region in canvas px
        vw = W / scale; vh = H / scale
        cx = Wc / 2 + ox + sway; cy = Hc * 0.5 + oy
        box = (cx - vw / 2, cy - vh / 2, cx + vw / 2, cy + vh / 2)
        return im.resize((W, H), Image.BILINEAR, box=box)

    def render(self, t):
        dolly = 0.50 * smoother((t - 0.6) / 6.0)
        extra = 1.0 + 0.5 * smoother((t - 6.5) / 4.0)
        # moves with camera anchor (head rises toward centre)
        s, fx, fy, ay = cam(t)
        pan = (ay - 0.60) * H * 0.9
        base = Image.fromarray((self.sky * 255).astype(np.uint8)).convert('RGBA')
        layers = [self.ground] if False else []
        order = [(1.8, 'ground')] + [(d, im) for d, im in self.layers]
        order.sort(key=lambda z: -z[0])
        for i, (dep, im) in enumerate(order):
            img = self.ground if im == 'ground' else im
            sc = (dep / (dep - dolly)) * extra
            sway = np.sin(t * 0.55 + dep) * 3.0 * S * (2.0 / dep)
            base = Image.alpha_composite(base, self.layer_img(img, sc, 0, -pan * (1.0 / dep) * 0.0 + 0, sway))
            fa = self.fogtex[i % 3]
            f = sample_tile(fa, (np.arange(W // 8)[None, :] / (W / 8) * 0.9 + t * 0.006 * (i + 1)), (np.arange(H // 8)[:, None] / (H / 8) * 0.9) + 0 * t + 0.0 * np.zeros((1, W // 8)))
            band = np.exp(-(((np.arange(H // 8)[:, None] / (H / 8)) - 0.58) / 0.22) ** 2)
            a = np.clip((f - 0.30) * 1.6, 0, 1) * band * (0.42 - 0.04 * i)
            fog = np.dstack([np.full_like(a, 0.35), np.full_like(a, 0.47), np.full_like(a, 0.58), a])
            fim = Image.fromarray((fog * 255).astype(np.uint8), 'RGBA').resize((W, H), Image.BICUBIC)
            base = Image.alpha_composite(base, fim)
        arr = to_arr(base.convert('RGB'))
        shaft_i = 0.55 + 0.25 * np.sin(t * 0.7) + 0.1 * np.sin(t * 1.9)
        arr += self.shafts[..., None] * np.array([0.26, 0.38, 0.5], np.float32) * shaft_i
        return arr

    def particles(self, arr, t):
        im = to_img(arr); d = ImageDraw.Draw(im)
        for i, (a, b, c, e, f, g) in enumerate(self.leafp):
            x = ((a * 1.4 - 0.2) * W + 40 * S * (t + 20 * b) * (0.3 + c * 0.5)) % (W * 1.2) - 0.1 * W
            y = ((b * 1.2 - 0.1) * H + 22 * S * (t + 17 * a) * (0.4 + e * 0.5)) % (H * 1.1) - 0.05 * H
            x += np.sin(t * (0.8 + f) + g * 6) * 18 * S
            ang = t * (0.6 + f) + g * 6; L = (3 + 7 * c) * S
            col = (int(70 + 60 * e), int(100 + 60 * a), int(80 + 50 * b))
            cx, sx = np.cos(ang), np.sin(ang)
            d.polygon([(x + cx*L, y + sx*L*0.5), (x - sx*L*0.4, y + cx*L*0.25), (x - cx*L, y - sx*L*0.5), (x + sx*L*0.4, y - cx*L*0.25)], fill=col)
        return to_arr(im)

# ---------------------------------------------------------------- Itachi
SK = (0.90, 0.77, 0.70)

def chaikin(pts, n=3):
    p = np.array(pts, float)
    for _ in range(n):
        q = 0.75 * p[:-1] + 0.25 * p[1:]; r = 0.25 * p[:-1] + 0.75 * p[1:]
        p = np.empty((len(q) * 2, 2)); p[0::2] = q; p[1::2] = r
    return p

def _col(c, a=255): return tuple(int(255 * np.clip(v, 0, 1)) for v in c) + (a,)

def draw_itachi(t, pitch, act, wide, s, fx, fy, ay):
    """Returns (rgba float image HxWx4, eye info) rendered at screen scale."""
    SS = 2 if s < 60 else 1
    cw, ch = W * SS, H * SS
    im = Image.new('RGBA', (cw, ch), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    k = s * SS
    ox, oy = W / 2 * SS, ay * H * SS
    def P(x, y): return (ox + (x - fx) * k, oy + (y - fy) * k)
    def poly(pts, c, sm=0):
        pp = chaikin(pts, sm) if sm else np.array(pts, float)
        d.polygon([P(x, y) for x, y in pp], fill=c)
    def line(pts, c, w, sm=2):
        pp = chaikin(pts, sm) if sm else np.array(pts, float)
        d.line([P(x, y) for x, y in pp], fill=c, width=max(1, int(w * k)), joint='curve')
    sway = np.sin(t * 1.1); sway2 = np.sin(t * 0.8 + 1.3)
    cloak = (0.015, 0.016, 0.03); fold = (0.06, 0.07, 0.11); rim = (0.20, 0.32, 0.44)
    # ponytail
    line([(8, -930), (60, -880), (80, -780), (62 + 10 * sway, -640), (50 + 14 * sway, -560)], _col((0.01, 0.01, 0.02)), 34, 3)
    # cloak body
    hem = [(-165 + 6 * sway2 * (i % 2), -4 + 5 * np.sin(i * 1.7 + t * 1.3)) for i in range(0, 1)]
    body = [(-92, -800), (-120, -600), (-150 + 8 * sway, -300), (-176 + 12 * sway, 0)]
    for i in range(1, 12): body.append((-176 + 352 * i / 11 + 8 * np.sin(i * 1.4 + t * 1.5), -4 + 10 * np.sin(i * 2.1 + t * 1.1)))
    body += [(176 + 12 * sway, 0), (150 + 8 * sway, -300), (120, -600), (92, -800), (0, -812)]
    poly(body, _col(cloak))
    for fxp in (-110, -60, -15, 40, 95):   # fold highlights
        poly([(fxp * 0.5, -780), (fxp - 6, -30), (fxp + 6, -30), (fxp * 0.5 + 5, -780)], _col(fold, 130))
    line([(-92, -800), (-120, -600), (-150, -300), (-176, 0)], _col(rim, 200), 3, 1)
    # original crescent-moon motif (crimson) on the cloak
    for cx0, cy0, sz in [(-95, -420, 1.0), (85, -300, 1.1), (-30, -150, 1.0), (110, -560, 0.8), (-110, -250, 0.9)]:
        x1, y1 = P(cx0, cy0); rr = 34 * sz * k
        d.ellipse([x1 - rr, y1 - rr, x1 + rr, y1 + rr], fill=_col((0.62, 0.04, 0.07)))
        d.ellipse([x1 - rr * 0.55, y1 - rr * 1.1, x1 + rr * 1.15, y1 + rr * 0.55], fill=_col(cloak))
    # sleeves + hands
    for sg in (-1, 1):
        poly([(sg * 90, -790), (sg * 150 + sg * 6 * sway, -600), (sg * 175 + sg * 8 * sway, -380), (sg * 118, -360), (sg * 82, -600)], _col(cloak, 255), 1)
        line([(sg * 90, -790), (sg * 150, -600), (sg * 175, -380)], _col(rim, 120 if sg < 0 else 40), 2, 1)
        d.ellipse([P(sg * 148 - 16, -372)[0], P(0, -372)[1], P(sg * 148 + 16, -330)[0], P(0, -318)[1]], fill=_col(SK))
    # neck
    poly([(-22, -905), (22, -905), (26, -810), (-26, -810)], _col((SK[0] * .55, SK[1] * .5, SK[2] * .5)))
    # collar
    for sg in (-1, 1):
        poly([(sg * 30, -812), (sg * 100, -800), (sg * 84, -905), (sg * 58, -960), (sg * 38, -900)], _col(cloak), 1)
        poly([(sg * 38, -900), (sg * 58, -960), (sg * 65, -955), (sg * 46, -898)], _col((0.45, 0.02, 0.05)))
        line([(sg * 100, -800), (sg * 84, -905), (sg * 58, -960)], _col(rim, 150 if sg < 0 else 40), 2, 1)
    # ---- head ----
    hx, hy = 0.0, -915.0
    ps = 0.78 + 0.22 * pitch; drop = (1 - pitch) * 26
    def F(x, y): return (hx + x, hy + (y * ps) + drop)
    hair_c = _col((0.012, 0.012, 0.022))
    poly([F(x, y) for x, y in [(-58, -10), (-56, -70), (-30, -98), (0, -106), (30, -98), (56, -70), (58, -10), (50, 30), (-50, 30)]], hair_c, 3)
    face = [(0, -80), (-40, -62), (-48, -20), (-45, 14), (-36, 40), (-18, 62), (0, 68), (18, 62), (36, 40), (45, 14), (48, -20), (40, -62), (0, -80)]
    poly([F(x, y) for x, y in face], _col(SK), 3)
    poly([F(x, y) for x, y in [(14, -78), (46, -50), (48, -10), (44, 20), (34, 44), (16, 62), (22, 20), (26, -30)]], _col((SK[0] * .78, SK[1] * .74, SK[2] * .76), 140), 2)
    # eyebrows, nose, mouth, tear troughs
    brow = _col((0.02, 0.015, 0.02))
    for sg in (-1, 1):
        line([F(sg * 9, -20), F(sg * 24, -26), F(sg * 40, -23)], brow, 3.4, 2)
    line([F(2, 8), F(-2, 20), F(3, 23)], _col((0.5, 0.36, 0.36), 200), 1.3, 2)
    line([F(-11, 41), F(0, 43), F(11, 41)], _col((0.42, 0.22, 0.26), 255), 1.5, 2)
    # eyes
    eyes = []
    hw = 17.0; op = (0.40 + 0.0 * pitch) * (0.35 + 0.65 * pitch) * wide
    aperture = Image.new('L', (cw, ch), 0); ad = ImageDraw.Draw(aperture)
    for sg in (-1, 1):
        ecx, ecy = sg * 23.0, -4.0
        xs = np.linspace(-hw, hw, 21)
        up = [(ecx + x, ecy - (1 - (x / hw) ** 2) ** 0.8 * 16 * op - 1 * (x / hw) * sg * 0) for x in xs]
        lo = [(ecx + x, ecy + (1 - (x / hw) ** 2) ** 0.9 * 9 * np.clip(op * 1.2, 0.2, 2)) for x in xs[::-1]]
        pts = [F(*p) for p in up + lo]
        poly(pts, _col((0.93, 0.92, 0.94)))
        ad.polygon([P(*p) for p in pts], fill=255)
        line([F(*p) for p in up], _col((0.01, 0.01, 0.015)), 2.8, 0)
        line([F(ecx - hw - 2, ecy + 1), F(ecx - hw + 3, ecy - 3)] if sg < 0 else [F(ecx + hw + 2, ecy + 1), F(ecx + hw - 3, ecy - 3)], _col((0.01, 0.01, 0.015)), 2.4, 0)
        line([F(*p) for p in lo[::-1]], _col((0.35, 0.22, 0.25), 180), 1.1, 0)
        eyes.append((P(*F(ecx, ecy + 1)), 8.6 * k))
    # forehead protector + bangs
    band = _col((0.06, 0.08, 0.15))
    poly([F(x, y) for x, y in [(-60, -62), (60, -62), (61, -40), (-61, -40)]], band, 0)
    poly([F(x, y) for x, y in [(-8, -60), (8, -60), (8, -44), (-8, -44)]], _col((0.45, 0.05, 0.08)))
    for sg in (-1, 1):
        poly([F(sg * 62, -62), F(sg * 58, -20), F(sg * 54, 36), F(sg * 47, 10), F(sg * 44, -40), F(sg * 52, -66)], hair_c, 2)
    poly([F(x, y) for x, y in [(-62, -64), (-30, -100), (0, -108), (30, -100), (62, -64), (30, -72), (0, -70), (-30, -72)]], hair_c, 2)
    # shadow on the lowered face
    sh = (1 - pitch) * 0.82
    if sh > 0.02:
        poly([F(x, y) for x, y in face], _col((0.0, 0.01, 0.03), int(255 * sh)), 3)
    im2 = im.resize((W, H), Image.LANCZOS) if SS > 1 else im
    ap = aperture.resize((W, H), Image.LANCZOS) if SS > 1 else aperture
    arr = np.asarray(im2, dtype=np.float32) / 255.0
    apm = np.asarray(ap, dtype=np.float32) / 255.0
    # iris via shader, clipped to the eye aperture
    for (ex, ey), R in eyes:
        ex /= SS; ey /= SS; R /= SS
        if R < 1.2: continue
        rr = int(R + 2)
        x0 = max(0, int(ex - rr)); x1 = min(W, int(ex + rr)); y0 = max(0, int(ey - rr)); y1 = min(H, int(ey + rr))
        if x1 <= x0 or y1 <= y0: continue
        rgb, al = sharingan(y1 - y0, x1 - x0, ex, ey, max(R, 1.0), iris_rot(t), act=act, x0=x0, y0=y0)
        yy = np.arange(y0, y1)[:, None]
        lid = 0.55 + 0.45 * smoothstep(ey - R * 1.0, ey - R * 0.2, yy)       # shadow under the upper lid
        m = (al * apm[y0:y1, x0:x1])[..., None]
        reg = arr[y0:y1, x0:x1]
        reg[..., :3] = reg[..., :3] * (1 - m) + rgb * lid[..., None] * m
        reg[..., 3:4] = np.maximum(reg[..., 3:4], m)
    return arr, eyes

# ---------------------------------------------------------------- frame
_forest = None
def render(t):
    return _forest_frame(t) if t >= 1.3 else _opening(t)

def _forest_frame(t):
    global _forest
    if _forest is None: _forest = Forest()
    s, fx, fy, ay = cam(t)
    pitch = float(smoother((t - T_HEAD0) / (T_HEAD1 - T_HEAD0)))
    act = float(smoother((t - T_ACT0) / (T_ACT1 - T_ACT0)))
    wide = 1.0 + 1.1 * float(smoother((t - 8.0) / 2.2))
    bg = _forest.render(t)
    bg = _forest.particles(bg, t)
    zoomblur = 14.0 * S * float(smoother((t - 6.3) / 2.5))
    if zoomblur > 0.3: bg = blur(bg, zoomblur)
    bg *= 1.0 - 0.45 * float(smoother((t - 7.0) / 3.0))
    if t >= T_FILL:
        rgb, al = sharingan(H, W, W / 2, H / 2, IRIS_R_END, iris_rot(t))
        return finish(rgb * al[..., None] + 0.0, t, strong=True)
    # ground contact shadow
    fig, eyes = draw_itachi(t, pitch, act, wide, s, fx, fy, ay)
    breathe = 1.0
    a = fig[..., 3:4]
    # cool rim / ambient grade on the figure + fog at wide shots
    far = float(np.clip(1 - (s - 0.3) / 1.5, 0, 1))
    rgb = fig[..., :3] * (0.62 + 0.30 * far)
    out = bg * (1 - a) + (rgb * (1 - 0.18 * far) + np.array([0.04, 0.06, 0.09], np.float32) * 0.5 * far) * a
    if s < 3.0:  # contact shadow
        cs = np.zeros((H, W, 1), np.float32)
        yfeet = ay * H + (0 - fy) * s
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        sh = np.exp(-(((xx - W / 2) / (190 * s)) ** 2 + ((yy - yfeet) / (14 * s)) ** 2))[..., None]
        out = out * (1 - 0.5 * sh * (1 - a))
    return finish(out, t)

def _opening(t):
    global _forest
    k = float(smoother(t / 1.3))
    a0 = _forest_frame(t)
    rgb, al = sharingan(H, W, W / 2, H / 2, IRIS_R_END * float(np.exp(-2.2 * k)), A_END + 8.0 * t)
    pure = finish(rgb * al[..., None], t, strong=True)
    al2 = al[..., None] * (1 - float(smoothstep(0.55, 1.0, k)))
    return a0 * (1 - al2) + pure * al2

def finish(a, t, strong=False):
    a = a * vignette(H, W, 1.7, 0.50)
    a = bloom(a, 0.45, 0.85 if strong else 0.5, 22)
    # cool grade
    a = a * np.array([0.93, 1.0, 1.08], np.float32)
    return a
