"""Render the full animation -> output/itachi_genjutsu.mp4  (usage: python render.py [--frames a:b] [--out file])"""
import sys, os, subprocess, argparse, numpy as np
from multiprocessing import Pool
from config import *

def frame_rgb(i):
    import scene1, scene2, scene34, scene5
    from fx import grain, to_img
    t = i / FPS
    if t < T1_END: a = scene1.render(t)
    elif t < T2_END: a = scene2.render(t)
    elif t < T34_END: a = scene34.render(t)
    else: a = scene5.render(t)
    a = grain(np.clip(a, 0, None) ** 0.85, i, 0.010)
    return (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8).tobytes()

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--frames"); ap.add_argument("--out", default="output/itachi_genjutsu.mp4")
    ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    lo, hi = (0, NFRAMES) if not a.frames else map(int, a.frames.split(":"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                           "-c:v", "libx264", "-preset", "medium", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
    with Pool(a.procs) as p:
        for n, b in enumerate(p.imap(frame_rgb, range(lo, hi), chunksize=2)):
            ff.stdin.write(b)
            if n % 30 == 0: print(f"frame {lo+n}/{hi}", flush=True)
    ff.stdin.close(); ff.wait(); print("done", a.out)
