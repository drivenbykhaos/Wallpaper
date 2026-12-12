"""The endless domain: shadow-liquid plane, field of empty wooden crosses, first-person body.
Used by scene34 (first person) and scene5 (aerial reveal)."""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from config import *
from fx import *
import numpy as _np
import sharingan as shm

F_PX = (H / 2) / np.tan(np.deg2rad(40))          # 80 deg vertical FOV
WATER_Y = -3.1
D0, HS = 0.020, 18.0                              # height-fog density / scale height
FOGC = np.array([0.022, 0.050, 0.115], np.float32)
HAZE = np.array([0.050, 0.105, 0.215], np.float32)
DEEP = np.array([0.004, 0.009, 0.026], np.float32)
WOOD = _np.array(WOOD, _np.float32)
R_PAT = 380.0                                     # metres: radius of the iris pattern on the ground

class Cam:
    def __init__(s, pos, yaw, pitch, roll=0.0, F=F_PX):
        s.pos = np.array(pos, float); s.F = F; s.yaw = yaw; s.pitch = pitch
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        s.f = np.array([sy * cp, sp, cy * cp]); r = np.array([cy, 0, -sy]); u = np.cross(s.f, r)
        if roll:
            cr, sr = np.cos(roll), np.sin(roll); r, u = r * cr + u * sr, u * cr - r * sr
        s.r, s.u = r, u
    def cam_space(s, P):
        v = np.asarray(P, float) - s.pos
        return v @ s.r, v @ s.u, v @ s.f
    def project(s, P):
        x, y, z = s.cam_space(P); zz = np.where(z < 0.05, 0.05, z)
        return W / 2 + s.F * x / zz, H / 2 - s.F * y / zz, z

def _coeffs(dst, src):
    A, B = [], []
    for (x, y), (u, v) in zip(dst, src):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); B += [u, v]
    return np.linalg.solve(np.array(A, float), np.array(B, float))

def tex_quad(canvas, tex, quad, tint=1.0):
    xs = [p[0] for p in quad]; ys = [p[1] for p in quad]
    x0, x1 = int(max(0, np.floor(min(xs)))), int(min(W, np.ceil(max(xs))))
    y0, y1 = int(max(0, np.floor(min(ys)))), int(min(H, np.ceil(max(ys))))
    if x1 - x0 < 1 or y1 - y0 < 1: return
    loc = [(x - x0, y - y0) for x, y in quad]; tw, th = tex.size
    try: co = _coeffs(loc, [(0, 0), (tw, 0), (tw, th), (0, th)])
    except np.linalg.LinAlgError: return
    patch = tex.transform((x1 - x0, y1 - y0), Image.PERSPECTIVE, co, Image.BILINEAR)
    m = Image.new('L', (x1 - x0, y1 - y0), 0); ImageDraw.Draw(m).polygon(loc, fill=255)
    canvas.paste(patch, (x0, y0), m)

def make_wood(w=1024, h=160, seed=5):
    rng = np.random.default_rng(seed)
    n1 = fbm_tile(512, 8, 5, seed); n2 = fbm_tile(512, 32, 3, seed + 1)
    xs = np.arange(w, dtype=np.float32)[None, :] / w; ys = np.arange(h, dtype=np.float32)[:, None] / h
    g = sample_tile(n1, xs * 0.35, ys * 5.0 + 0 * xs); g2 = sample_tile(n2, xs * 1.2, ys * 14.0 + 0 * xs)
    dark, light = np.array([0.045, 0.026, 0.018]), np.array([0.19, 0.12, 0.08])
    col = dark + (light - dark) * (0.25 + 0.75 * g[..., None]) * (0.7 + 0.5 * g2[..., None])
    col = col * 0.78 + np.array([0.14, 0.14, 0.15]) * 0.22 * (g2[..., None] ** 2) * 0.5     # sun-bleached greyness
    im = to_img(np.sqrt(np.clip(col, 0, 1))); d = ImageDraw.Draw(im)
    for _ in range(26):    # cracks / scratches
        x = rng.uniform(0, w); y = rng.uniform(0, h); L = rng.uniform(40, 260)
        d.line([(x, y), (x + L, y + rng.normal(0, 4))], fill=(8, 6, 5), width=int(rng.integers(1, 3)))
    for _ in range(3):     # knots
        x = rng.uniform(100, w - 100); y = rng.uniform(30, h - 30); r = rng.uniform(10, 18)
        for k in range(5, 0, -1): d.ellipse([x - r * k / 2.2, y - r * k / 4.4, x + r * k / 2.2, y + r * k / 4.4], outline=(14 + 4 * k, 9 + 3 * k, 6 + 2 * k))
    return im

def build_layout():
    rng = np.random.default_rng(3); pts = []; k = 1; r = 9.0
    while r < 700:
        n = max(6, int(2 * np.pi * r / 6.4)); a = (np.arange(n) + k * 0.37 + rng.uniform(-0.1, 0.1, n)) * 2 * np.pi / n
        rr = r + rng.uniform(-0.5, 0.5, n); pts.append(np.c_[rr * np.cos(a), rr * np.sin(a)]); k += 1; r = 9 + 6.2 * k * (1 + k / 300)
    P = np.vstack(pts); n = len(P)
    ang = np.arctan2(P[:, 1], P[:, 0]) + np.pi / 2 + rng.uniform(-0.4, 0.4, n)    # bar direction ~tangential
    return P, ang, rng.uniform(0.9, 1.15, n), rng.uniform(0.75, 1.25, n)

def _capsule(d, cam, p0, p1, r0, r1, col, hl=None):
    x0, y0, z0 = cam.cam_space(p0); x1, y1, z1 = cam.cam_space(p1)
    if z0 < 0.07 or z1 < 0.07: return
    a = (W / 2 + cam.F * x0 / z0, H / 2 - cam.F * y0 / z0); b = (W / 2 + cam.F * x1 / z1, H / 2 - cam.F * y1 / z1)
    ra, rb = cam.F * r0 / z0, cam.F * r1 / z1
    if max(abs(a[0] - W / 2), abs(b[0] - W / 2)) > 8 * W or max(abs(a[1] - H / 2), abs(b[1] - H / 2)) > 8 * H: return
    hl = col * 2.2 if hl is None else hl
    n = int(np.clip(np.hypot(b[0] - a[0], b[1] - a[1]) / max(min(ra, rb) * 0.35, 1.0), 6, 160))
    for L in range(8):                       # stacked layers: dark rim -> lit core gives rounded volume
        k = L / 7.0
        cc = col * (0.55 + 0.0 * k) * (1 - k) + hl * k if L else col * 0.5
        c = tuple(int(255 * np.sqrt(np.clip(v, 0, 1))) for v in cc)
        sc = 1 - 0.105 * L; off = -0.05 * L
        for i in range(n + 1):
            f = i / n; x = a[0] + (b[0] - a[0]) * f + off * ra; y = a[1] + (b[1] - a[1]) * f + off * ra
            r = (ra + (rb - ra) * f) * sc
            d.ellipse([x - r, y - r, x + r, y + r], fill=c)

CLOTH = np.array([0.045, 0.055, 0.095]); CLOTH_HL = np.array([0.15, 0.19, 0.31])
SKIN = np.array([0.50, 0.40, 0.38]); SKIN_HL = np.array([0.85, 0.72, 0.68]); ROPE = np.array([0.18, 0.12, 0.07])
HAIR = np.array([0.012, 0.012, 0.02])

def draw_body(d, cam, head=False):
    segs = []
    def add(p0, p1, r0, r1, c, hl): segs.append((np.array(p0, float), np.array(p1, float), r0, r1, c, hl))
    add((0, -0.36, -0.12), (0, -1.15, -0.08), 0.085, 0.09, CLOTH, CLOTH_HL)                   # torso
    add((-0.13, -0.50, -0.14), (0.13, -0.50, -0.14), 0.018, 0.018, ROPE, ROPE * 1.8)           # chest rope
    for sg in (-1, 1):
        add((sg * 0.20, -0.30, -0.08), (sg * 0.80, -0.34, -0.12), 0.075, 0.055, CLOTH, CLOTH_HL)   # sleeve
        add((sg * 0.80, -0.34, -0.12), (sg * 0.93, -0.345, -0.12), 0.050, 0.045, SKIN, SKIN_HL)    # wrist
        add((sg * 0.86, -0.343, -0.12), (sg * 0.91, -0.345, -0.12), 0.066, 0.064, ROPE, ROPE * 1.8)   # wrist rope
        add((sg * 0.93, -0.345, -0.12), (sg * 1.05, -0.352, -0.12), 0.060, 0.056, SKIN, SKIN_HL)     # back of hand
        for dz, sp in ((-0.050, -0.35), (-0.017, -0.12), (0.017, 0.12), (0.050, 0.35)):               # splayed fingers
            p = np.array([sg * 1.05, -0.352, -0.12 + dz]); dirv = np.array([sg * 1.0, -0.06, sp * 0.6]); dirv /= np.linalg.norm(dirv)
            for seg_len, r0, r1 in ((0.045, 0.019, 0.016), (0.036, 0.016, 0.014), (0.030, 0.014, 0.011)):
                q = p + dirv * seg_len; add(p, q, r0, r1, SKIN, SKIN_HL); p = q; dirv = dirv + np.array([0, -0.12, -0.05]); dirv /= np.linalg.norm(dirv)
        add((sg * 0.96, -0.350, -0.075), (sg * 1.02, -0.362, -0.03), 0.024, 0.019, SKIN, SKIN_HL)    # thumb
        add((sg * 1.02, -0.362, -0.03), (sg * 1.055, -0.372, 0.0), 0.019, 0.015, SKIN, SKIN_HL)
        add((sg * 0.12, -1.15, -0.04), (sg * 0.17, -2.0, -0.04), 0.10, 0.085, CLOTH, CLOTH_HL)      # thigh
        add((sg * 0.17, -2.0, -0.04), (sg * 0.19, -2.78, -0.10), 0.085, 0.058, CLOTH, CLOTH_HL)     # shin
        add((sg * 0.19, -2.78, -0.10), (sg * 0.19, -3.02, -0.12), 0.056, 0.05, SKIN, SKIN_HL)       # ankle
        add((sg * 0.19, -2.88, -0.11), (sg * 0.19, -2.93, -0.11), 0.062, 0.062, ROPE, ROPE * 1.8)     # ankle rope
        add((sg * 0.19, -3.02, -0.12), (sg * 0.19, -3.08, 0.03), 0.055, 0.045, SKIN, SKIN_HL)         # foot
    if head:
        add((0, 0.06, -0.06), (0, 0.04, -0.07), 0.135, 0.13, HAIR, HAIR * 3)
        add((0, -0.10, -0.05), (0, -0.2, -0.04), 0.06, 0.07, SKIN, SKIN_HL)
    segs.sort(key=lambda s: -float(cam.cam_space((s[0] + s[1]) / 2)[2]))
    for p0, p1, r0, r1, c, hl in segs: _capsule(d, cam, p0, p1, r0, r1, c, hl)

class Domain:
    def __init__(self):
        self.P, self.bar_ang, self.sz, self.lit = build_layout()
        self.P = np.vstack([[0.0, -0.2], self.P]); self.bar_ang = np.r_[0.0, self.bar_ang]
        self.sz = np.r_[1.0, self.sz]; self.lit = np.r_[1.0, self.lit]
        n = len(self.P); self.n = n
        self.wood = make_wood(); self.wood_v = self.wood.transpose(Image.ROTATE_90)
        self.flow = fbm_tile(256, 4, 6, 21); self.mist = fbm_tile(256, 4, 5, 22)
        rng = np.random.default_rng(9)
        self.ev = [(rng.uniform(-55, 55), rng.uniform(-55, 55), rng.uniform(0, 9), rng.uniform(7, 11), rng.uniform(0.7, 1.3)) for _ in range(12)]
        self.Wh, self.Hh = W // 2, H // 2
        xs = (np.arange(self.Wh, dtype=np.float32) + 0.5) * 2; ys = (np.arange(self.Hh, dtype=np.float32) + 0.5) * 2
        self.px = ((xs - W / 2) / F_PX)[None, :].repeat(self.Hh, 0); self.py = (-(ys - H / 2) / F_PX)[:, None].repeat(self.Wh, 1)

    # ---------------------------------------------------------------- ripples
    def sources(self, t, cam, g):
        src = []
        P = self.P; dist = np.hypot(P[:, 0] - cam.pos[0], P[:, 1] - cam.pos[2])
        near = np.argsort(dist)[: (10 if g < 2 else 0)]
        for i in near:
            per = 4.3 + (i % 7) * 0.37; age = (t + i * 0.61) % per
            src.append((P[i, 0], P[i, 1], age, 0.026 * (1 - age / per) ** 1.5 * g, 0.8 * g, 2 * np.pi / (1.5 * g), 0.9 * g))
        for (cx, cz, t0, life, sc) in self.ev:
            age = (t - t0) % life
            src.append((cx, cz, age, 0.030 * (1 - age / life) * sc * g, 1.0 * g, 2 * np.pi / (1.7 * g), 1.2 * g))
        age = t % 11.0                                    # occasional large wave from the centre
        src.append((0.0, 0.0, age, 0.10 * g * (1 - age / 11.0) ** 0.6, 3.2 * g, 2 * np.pi / (9 * g), 3.6 * g))
        age = (t + 5.5) % 11.0
        src.append((0.0, 0.0, age, 0.07 * g * (1 - age / 11.0) ** 0.6, 2.4 * g, 2 * np.pi / (6 * g), 3.0 * g))
        return src

    def height_grad(self, X, Z, t, src, g):
        hx = np.zeros_like(X); hz = np.zeros_like(X)
        for (cx, cz, age, A, sg, k, c) in src:
            dx = X - cx; dz = Z - cz; d = np.sqrt(dx * dx + dz * dz) + 1e-4; u = d - c * age
            idx = np.nonzero(np.abs(u) < 3 * sg)[0]
            if idx.size == 0: continue
            uu = u[idx]; env = np.exp(-(uu / sg) ** 2)
            dh = A * env * (-2 * uu / sg ** 2 * np.cos(k * uu) - k * np.sin(k * uu))
            hx[idx] += dh * dx[idx] / d[idx]; hz[idx] += dh * dz[idx] / d[idx]
        for i, (kx, kz, w, A) in enumerate([(0.7, 0.3, 0.8, 0.010), (-0.4, 0.9, 1.1, 0.008), (1.3, -0.8, 1.5, 0.004), (0.2, -1.5, 1.9, 0.003)]):
            kx /= g; kz /= g
            ph = kx * X + kz * Z - w * t; hx += A * g * kx * np.cos(ph); hz += A * g * kz * np.cos(ph)
        return hx, hz

    # ---------------------------------------------------------------- liquid + sky
    def liquid(self, cam, t, g, refl, paint):
        Hh, Wh = self.Hh, self.Wh
        dx = cam.f[0] + cam.r[0] * self.px + cam.u[0] * self.py
        dy = cam.f[1] + cam.r[1] * self.px + cam.u[1] * self.py
        dz = cam.f[2] + cam.r[2] * self.px + cam.u[2] * self.py
        dl = np.sqrt(dx * dx + dy * dy + dz * dz); ndy = dy / dl
        out = np.zeros((Hh, Wh, 3), np.float32)
        # sky
        e = np.clip(ndy, 0, 1)
        sky = HAZE[None, None, :] * (1 - smoothstep(0, 0.45, e) ** 0.55)[..., None] + DEEP * smoothstep(0, 0.45, e)[..., None] ** 0.55
        ang = np.arctan2(dx, dz)
        cl = sample_tile(self.mist, ang / (2 * np.pi) * 3 + t * 0.004, e * 2.0)
        sky = sky * (0.78 + 0.5 * cl[..., None] * np.clip(1 - e * 2, 0, 1)[..., None])
        out[:] = sky
        gm = ndy < -1e-3
        ii = np.nonzero(gm.ravel())[0]
        if ii.size:
            hc = cam.pos[1] - WATER_Y
            tt = (WATER_Y - cam.pos[1]) / dy.ravel()[ii]
            X = cam.pos[0] + tt * dx.ravel()[ii]; Z = cam.pos[2] + tt * dz.ravel()[ii]
            dn = np.abs(ndy.ravel()[ii])
            src = self.sources(t, cam, g)
            hx, hz = self.height_grad(X, Z, t, src, g)
            nx, nz = -hx, -hz; nl = np.sqrt(nx * nx + 1 + nz * nz); nx /= nl; ny = 1 / nl; nz /= nl
            ddx = dx.ravel()[ii] / dl.ravel()[ii]; ddy = ndy.ravel()[ii]; ddz = dz.ravel()[ii] / dl.ravel()[ii]
            dn_ = ddx * nx + ddy * ny + ddz * nz
            rx, ry, rz = ddx - 2 * dn_ * nx, ddy - 2 * dn_ * ny, ddz - 2 * dn_ * nz
            ry = np.abs(ry)
            cosv = np.clip(-dn_, 0, 1); fr = 0.03 + 0.97 * (1 - cosv) ** 5
            skyr = HAZE[None, :] * (1 - smoothstep(0, 0.5, ry) ** 0.6)[:, None] + DEEP[None, :] * (smoothstep(0, 0.5, ry) ** 0.6)[:, None]
            fl = sample_tile(self.flow, X * 0.022 + t * 0.004, Z * 0.022 - t * 0.003)
            fl2 = sample_tile(self.flow, X * 0.07 - t * 0.006, Z * 0.07 + t * 0.005)
            m = np.clip(0.6 * fl + 0.4 * fl2, 0, 1)
            body = DEEP[None, :] * 0.9 + (np.array([0.010, 0.026, 0.075], np.float32) - DEEP)[None, :] * (m ** 2.2)[:, None]
            col = body + skyr * fr[:, None] * 0.85
            L = np.array([0.25, 0.45, 0.85]); L = L / np.linalg.norm(L)
            spec = np.clip(rx * L[0] + ry * L[1] + rz * L[2], 0, 1) ** 140
            slope = np.sqrt(hx * hx + hz * hz)
            edge = smoothstep(0.02, 0.11, slope) * (1 - smoothstep(0.30, 0.6, slope)) * np.clip(1 - dn * 0.0, 0, 1)
            elec = np.array([0.10, 0.45, 1.0], np.float32)
            col = col + elec[None, :] * (spec * 0.7 + edge * 0.30)[:, None] * np.exp(-0.5 * np.clip(hc, 0, 5e3) / 5e3)
            if refl is not None:
                ox = (hx * 260 * np.clip(1 / (1 + 0.02 * np.sqrt(X * X + Z * Z)), 0.2, 1)).astype(np.int32)
                yy = (ii // Wh); xx = (ii % Wh)
                rr = refl[np.clip(yy + (hz * 90).astype(np.int32), 0, Hh - 1), np.clip(xx + ox // 2, 0, Wh - 1)]
                col = col + rr * (fr * 0.9 + 0.12)[:, None]
            if paint is not None and paint['red'] > 0.001:
                rho = np.sqrt(X * X + Z * Z) / R_PAT; phi = np.arctan2(Z, X)
                pxr = np.clip(F_PX / max(hc, 1.0) * R_PAT, 1.5, 4e4)
                a = shm.pattern_angle(paint['sig'] * phi + paint['a0'], rho, paint['rot'])
                blk = shm.pattern_black(rho, a, pxr)
                inside = np.clip((1 - rho) * pxr + 0.5, 0, 1)
                fib = sample_tile(self.flow, phi / (2 * np.pi) * 6 + 0 * rho, rho * 0.8)
                red = np.array([0.55, 0.02, 0.04], np.float32)[None, :] * (0.65 + 0.5 * fib)[:, None] * (1 - 0.45 * np.clip(rho, 0, 1))[:, None]
                pc = red * (1 - blk)[:, None] + np.array([0.004, 0.0, 0.006], np.float32)[None, :] * blk[:, None]
                w = (inside * paint['red'])[:, None]; col = col * (1 - w) + pc * w
            tau = D0 * HS * (1 - np.exp(-max(hc, 0.0) / HS)) / np.maximum(dn, 0.012)
            fa = (1 - np.exp(-tau))[:, None]
            fcol = FOGC[None, :] + (HAZE - FOGC)[None, :] * np.clip(1 - dn * 7, 0, 1)[:, None]
            wv = (paint['red'] * 0.0) if paint else 0.0
            flat = out.reshape(-1, 3); flat[ii] = col * (1 - fa) + fcol * fa
        return out

    # ---------------------------------------------------------------- crosses
    def draw_crosses(self, d, cam, mirror=False, maxd=1e9, red=None, only_near=None):
        n = self.n; P = self.P
        B = np.stack([P[:, 0], np.full(n, WATER_Y), P[:, 1]], 1)
        ca, sa = np.cos(self.bar_ang), np.sin(self.bar_ang)
        A = np.stack([ca, np.zeros(n), sa], 1); N = np.stack([-sa, np.zeros(n), ca], 1)
        k = self.sz
        dist = np.linalg.norm(B - cam.pos, axis=1)
        zc = cam.cam_space(B)[2]
        sel = np.nonzero((dist < maxd) & (zc > -1.0 * k * 3))[0]
        if mirror: sel = sel[dist[sel] < 90]
        if sel.size == 0: return
        if cam.pos[1] - WATER_Y < 6.0 and not mirror: sel = sel[sel != 0] if np.hypot(*(cam.pos[[0, 2]] - P[0])) < 6 else sel
        Bs, As, Ns, ks, ls = B[sel], A[sel], N[sel], k[sel, None], self.lit[sel]
        sgn = -1.0 if mirror else 1.0
        def pt(u, y, v):        # u along bar, y height above water, v depth
            h = y * ks
            yv = WATER_Y + (h if not mirror else -h)
            return np.stack([Bs[:, 0] + As[:, 0] * u * ks[:, 0] + Ns[:, 0] * v * ks[:, 0], yv[:, 0] if False else yv[:, 0],
                             Bs[:, 2] + As[:, 2] * u * ks[:, 0] + Ns[:, 2] * v * ks[:, 0]], 1)
        quads = {
            'post': [pt(-.13, 0, 0), pt(.13, 0, 0), pt(.13, 3.55, 0), pt(-.13, 3.55, 0)],
            'bar': [pt(-1.3, 2.65, 0), pt(1.3, 2.65, 0), pt(1.3, 2.95, 0), pt(-1.3, 2.95, 0)],
            'ptop': [pt(-.13, 3.55, -.11), pt(.13, 3.55, -.11), pt(.13, 3.55, .11), pt(-.13, 3.55, .11)],
            'btop': [pt(-1.3, 2.95, -.11), pt(1.3, 2.95, -.11), pt(1.3, 2.95, .11), pt(-1.3, 2.95, .11)],
        }
        proj = {key: [cam.project(p) for p in q] for key, q in quads.items()}
        zs = {key: np.min([p[2] for p in v], axis=0) for key, v in proj.items()}
        hc = max(cam.pos[1] - WATER_Y, 0.3)
        ndy = np.clip(hc / np.maximum(dist[sel], 1e-3), 0.012, 1)
        tau = D0 * HS * (1 - np.exp(-hc / HS)) / ndy
        fm = 1 - np.exp(-tau)
        base = WOOD[None, :] * (0.42 + 0.3 * ls[:, None])
        topc = base * 1.5 + np.array([0.01, 0.02, 0.04])
        if red is not None:
            rr = red['w'][sel][:, None]
            glow = np.array([0.9, 0.04, 0.06]); blk = np.array([0.02, 0.0, 0.01])
            tint = glow[None, :] * (1 - red['blk'][sel][:, None]) + blk[None, :] * red['blk'][sel][:, None]
            base = base * (1 - rr) + tint * rr; topc = topc * (1 - rr) + tint * 1.3 * rr
        fogc = FOGC * 0.8 + HAZE * 0.3
        if mirror: fm = np.clip(fm + 0.25, 0, 1); base = base * 0.6
        cb = base * (1 - fm[:, None]) + fogc[None, :] * fm[:, None]
        ct = topc * (1 - fm[:, None]) + fogc[None, :] * fm[:, None]
        order = np.argsort(-dist[sel])
        sx = [proj['bar'][0][0], proj['bar'][1][0]]; width = np.abs(sx[1] - sx[0])
        for j in order:
            if zs['bar'][j] < 0.3 and zs['post'][j] < 0.3: continue
            wpx = width[j]
            cx0 = proj['bar'][0][0][j]; cy0 = proj['bar'][0][1][j]
            if not (-W < cx0 < 2 * W and -H < cy0 < 2 * H) and wpx < 50: continue
            if wpx < 2.2:
                x = proj['post'][2][0][j]; y = proj['post'][2][1][j]
                if 0 <= x < W and 0 <= y < H:
                    c = tuple(int(255 * np.sqrt(v)) for v in cb[j]); d.rectangle([x - 1, y - 1, x + 1, y + 1], fill=c)
                continue
            for key, col in (('post', cb[j]), ('bar', cb[j]), ('ptop', ct[j]), ('btop', ct[j])):
                if zs[key][j] < 0.3: continue
                pts = [(proj[key][m][0][j], proj[key][m][1][j]) for m in range(4)]
                if max(abs(p[0] - W / 2) for p in pts) > 6 * W or max(abs(p[1] - H / 2) for p in pts) > 6 * H: continue
                d.polygon(pts, fill=tuple(int(255 * np.sqrt(v)) for v in col))
            if wpx > 26 and not mirror:    # rim light on near crosses
                pts = [(proj['bar'][m][0][j], proj['bar'][m][1][j]) for m in (3, 2)]
                d.line(pts, fill=tuple(int(255 * np.sqrt(v * 0.6)) for v in np.array([0.12, 0.2, 0.38]) * (1 - fm[j])), width=max(1, int(wpx / 60)))

    def own_cross_fpv(self, im, cam):
        """Textured weathered beams of the cross the viewer is bound to (front faces, chunked)."""
        z = -0.20; ch = 12
        for i in range(ch):
            u0, u1 = -1.3 + 2.6 * i / ch, -1.3 + 2.6 * (i + 1) / ch
            c = [(u0, -0.45), (u1, -0.45), (u1, -0.15), (u0, -0.15)]
            self._chunk(im, cam, self.wood.crop((int(1024 * i / ch), 0, int(1024 * (i + 1) / ch), 160)), [(x, y, z) for x, y in c][::-1][::-1], flip=True)
        for i in range(10):
            y0, y1 = -3.1 + 3.55 * i / 10, -3.1 + 3.55 * (i + 1) / 10
            c = [(-.13, y1), (.13, y1), (.13, y0), (-.13, y0)]
            self._chunk(im, cam, self.wood_v.crop((0, int(1024 * i / 10), 160, int(1024 * (i + 1) / 10))), [(x, y, z) for x, y in c], flip=False)

    def _chunk(self, im, cam, tex, c3, flip):
        pts = []
        for (x, y, z) in c3:
            xc, yc, zc = cam.cam_space((x, y, z))
            if zc < 0.10: return
            pts.append((W / 2 + cam.F * xc / zc, H / 2 - cam.F * yc / zc))
        if flip:  # order: BL,BR,TR,TL for bar (y up) -> map TL,TR,BR,BL of texture
            pts = [pts[3], pts[2], pts[1], pts[0]]
            pts = [pts[3], pts[2], pts[1], pts[0]][::-1][::-1]
        tex_quad(im, tex, pts)

    # ---------------------------------------------------------------- full frame
    def frame(self, cam, t, g=1.0, fpv=True, head=False, paint=None, redinfo=None, maxd=1e9):
        Hh, Wh = self.Hh, self.Wh
        hc = cam.pos[1] - WATER_Y
        refl = None
        if hc < 12:
            rim = Image.new('RGB', (W, H), (0, 0, 0)); rd = ImageDraw.Draw(rim)
            self.draw_crosses(rd, cam, mirror=True, maxd=90)
            rim = rim.filter(ImageFilter.GaussianBlur(2.2 * S)).resize((Wh, Hh), Image.BILINEAR)
            refl = (to_arr(rim) ** 2 * 0.8).astype(np.float32)
        liq = self.liquid(cam, t, g, refl, paint)
        im = Image.fromarray((np.sqrt(np.clip(liq, 0, 1)) * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        d = ImageDraw.Draw(im)
        self.draw_crosses(d, cam, red=redinfo, maxd=maxd)
        if fpv: self.own_cross_fpv(im, cam)
        draw_body(d, cam, head=head)
        a = to_arr(im) ** 2
        # drifting low mist
        ys = (np.arange(H // 6)[:, None] / (H / 6)); xs = (np.arange(W // 6)[None, :] / (W / 6))
        m = sample_tile(self.mist, xs * 1.6 + t * 0.012, ys * 1.6 + t * 0.004)
        ma = np.clip((m - 0.35) * 1.4, 0, 1) * 0.16 * np.exp(-3 * np.clip(hc / 40.0, 0, 3))
        mi = Image.fromarray((ma * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
        a = a + (np.asarray(mi, np.float32) / 255)[..., None] * HAZE[None, None, :] * 1.4
        return a
