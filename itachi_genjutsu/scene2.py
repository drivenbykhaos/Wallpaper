"""Scene 2 - the camera dives through the Sharingan: pattern swirls, red -> midnight blue -> black."""
import numpy as np
from config import *
from fx import *
from sharingan import sharingan
import scene1

def render(t):
    u = t - T1_END; dur = T2_END - T1_END
    zoom = np.exp(np.log(60.0) * float(smoother(u / 3.2)) ** 1.4)
    R = IRIS_R_END * zoom
    rot = scene1.A_END + 8.0 * u + 1.2 * u * u
    swirl = 5.0 * float(smoother(u / 3.0))
    rgb, al = sharingan(H, W, W / 2, H / 2, R, rot, swirl=swirl)
    a = rgb * al[..., None]
    lum = a @ np.array([0.5, 0.4, 0.1], np.float32)
    blue = np.array([0.03, 0.08, 0.26], np.float32)
    m = float(smoothstep(1.0, 2.9, u))
    a = a * (1 - m) + (lum[..., None] * 1.8 + 0.01) * blue * m * 1.6
    a = scene1.finish(a, t, strong=True)
    a = a * (1 - float(smoothstep(2.9, 3.8, u)))
    return a
