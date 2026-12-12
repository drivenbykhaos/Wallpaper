# Infinite Genjutsu - cinematic animated wallpaper (9:16)

A fully procedural 1080x1920 / 30 fps loop (numpy + Pillow -> ffmpeg). No external art assets.

    python render.py                      # full render -> output/itachi_genjutsu.mp4
    python render.py --frames 0:90 --out /tmp/test.mp4
    ITACHI_W=360 python preview.py scene1 3 7   # quick low-res stills

| File | Scene |
|------|-------|
| `scene1.py` | 1 - moonlit forest, cloaked figure, head raise, eye awakens, zoom to the iris |
| `scene2.py` | 2 - dive through the eye: swirl, red -> midnight blue -> black |
| `scene34.py` | 3+4 - blink-wake, bound to the cross, look hands / legs / ahead / left / right / horizon |
| `scene5.py` | 5 - rise above the cross, endless field, rotation, field turns into the red eye; loops to frame 0 |
| `domain.py` | shadow-liquid shader (ripples), cross field, first-person body, camera |
| `sharingan.py` | analytic four-blade crimson eye shader |
| `config.py` | resolution, timeline (`T*_END`), palette |

Timeline: 0-11s forest, 11-15s transition, 15-36s first person, 36-49s reveal. The last frame is identical to
the Sharingan that opens frame 0, which dissolves into the forest, so the loop is seamless.

## Limitations (honest notes)
- Everything is code-drawn: the character is a stylized vector figure and an *original* design (crescent-motif cloak,
  four-blade eye), not hand-painted anime art or a licensed character design.
- Forest foliage is flat-shaded procedural geometry, not painted/rendered 3D.
- First-person arms/legs are simple shaded capsules.
- iPhone: convert the MP4 to a Live Photo (e.g. intoLive / similar) - Apple has no direct MP4 wallpaper import.
- No text/logos; key detail kept below the top ~20% for the lock-screen clock.
