"""Global settings + timeline for ITACHI'S INFINITE GENJUTSU (9:16 portrait)."""
import os, math
W = int(os.environ.get("ITACHI_W", 1080))
H = W * 16 // 9
S = W / 1080.0                      # pixel scale vs. the 1080x1920 reference
FPS = int(os.environ.get("ITACHI_FPS", 30))

# ---- timeline (seconds) -------------------------------------------------
T1_END = 11.0     # Scene 1  forest -> Itachi -> eye fills screen
T2_END = 15.0     # Scene 2  through the Sharingan, red->blue->black
T34_END = 36.0    # Scenes 3+4 first person (blink-wake, cross, look around)
T_END = 49.0      # Scene 5  rise, rotate, Sharingan  (then loops to t=0)
DURATION = T_END
NFRAMES = int(round(DURATION * FPS))

# ---- palette (linear-ish 0..1 RGB) ---------------------------------------
OBSIDIAN = (0.008, 0.010, 0.018)
MIDNIGHT = (0.025, 0.050, 0.115)
SHADOW_BLUE = (0.012, 0.028, 0.075)
ELECTRIC = (0.10, 0.45, 1.00)
BLOOD = (0.80, 0.03, 0.05)
WOOD = (0.20, 0.12, 0.075)

# Sharingan on-screen spin phase at the end of Scene 1 (set in scene1)
IRIS_R_END = 1300.0 * S           # iris radius (px) when it fills the screen
