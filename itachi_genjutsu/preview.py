import sys, importlib, time
import numpy as np
from PIL import Image
from fx import to_img
mod = importlib.import_module(sys.argv[1]); ts = [float(x) for x in sys.argv[2:]]
for t in ts:
    t0 = time.time(); f = mod.render(t)
    to_img(np.clip(f, 0, 1) ** (1 / 1.0)).save(f"/tmp/claude-0/s/849217214607/scratchpad/{sys.argv[1]}_{t:05.2f}.png")
    print(t, f.shape, f"{time.time()-t0:.2f}s", flush=True)
