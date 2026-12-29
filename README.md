# Bouquet of Lights — *A Flower Which Never Fades Out*

A procedural 3D glowing-particle flower bouquet generated purely from mathematics (no external 3D models or sprite textures), paired with an interactive full-screen **WebGL2 + MediaPipe Hand-Gesture** web experience and a standalone **Python offline renderer**.

**Live App:** [bouquet-of-lights-eight.vercel.app](https://bouquet-of-lights-eight.vercel.app/)

![Bouquet of Lights Preview](./bouquet_of_lights_preview.png)

---

## Highlights

- **Pure Mathematical 3D Geometry:** 10 layered parametric roses (alternating rose pink & cream), gold leaves, outer blossoms, deep-pink paper cone wrap, white satin ribbon bow with hanging tails, dual fairy-light spirals, and falling snowflakes/sparkles.
- **Full-Screen WebGL2 Choreography (`index.html`):**
  - Realistic full-black Python IDE typing intro dissolving into particles.
  - 56 glowing 3D butterflies emerging from a single point and weaving the bouquet bottom-to-top, accompanied by dense falling glowing petals/blossoms.
  - Automatic smooth cross-fading across 5 color templates (**Rose & Cream**, **Sapphire Frost**, **Royal Lavender**, **Emerald Enchanted**, **Sunset Crimson**).
  - Golden DNA double-helix swirl waves and **`"New Year Wishes"`** typography that fades in below the ribbon and bursts into left/right full-screen fireworks.
  - Looping background audio (`bouquet_audio.mp3`) and exclusive full-screen presentation with zero HUD overlays.
- **Invisible Webcam Hand-Gesture Controls:** Click the **`Enable Hand Gestures`** button in the top-right corner to turn invisible tracking on/off cleanly (`@mediapipe/tasks-vision` + hidden offscreen `#camVideo` — zero camera window shown on screen), with silent graceful fallback when no webcam is present or permission is declined.

---

## Interactive Controls

### Webcam Hand Gestures *(Invisible Camera Mode)*

| Gesture | Action |
| --- | --- |
| **Combine Two Hands → Separate Hands** | Bringing both hands close triggers an overdrive particle **blast**; pulling hands apart proportionally **reverses** particles back into the bouquet |
| **Close 1 Fist (`✊`) → Open Hand (`✋`)** | Closing one fist **splashes** the bouquet outward; opening your hand **reassembles & re-blooms** the roses |
| **Move Closed Hand Left / Right** | Continuous **360°+** azimuthal grab orbit around the splashed/assembled scene |
| **Index Pinch (`👌`) + Move Closer / Back** | Move pinched hand **closer IN** to turn **right**; pull **OUT** away from camera to turn **left** |
| **Point (`☝️`) & Trace Circle / Wrist Twist** | Dial-like continuous **360°+** rotation in either direction |
| **Wide Open Hand Stretch (`🖐️`)** | Zoom **out** for a panoramic view |
| **Peace Sign (`✌️`)** | Hold briefly to trigger a **`"New Year Wishes"`** fireworks show on demand |
| **Fast Open-Palm Horizontal Swipe** | Triggers a **Golden DNA** double-helix swirl wave |

### Mouse, Touch & Keyboard

| Input | Action |
| --- | --- |
| **Drag (Mouse / 1-Finger Touch)** | Smooth 3D orbit & elevation tilt |
| **Mouse Wheel / Trackpad Pinch / 2-Finger Touch Pinch** | Zoom in & out (`0.32×` to `2.35×` distance with live focus tracking) |
| **`+` / `=` / `ArrowUp` and `-` / `_` / `ArrowDown`** | Smooth zoom in and zoom out |
| **`0` Key or Double-Click** | Reset orbit, tilt, hand offsets, and zoom (and re-enter fullscreen) |
| **`F` / `Enter` / `Space`** | Toggle/request exclusive fullscreen & start audio |

---

## Customizing Colors

All 12 scene palette hex colors live in a single list named `COLORS` at the top of both [index.html](./index.html) and [bouquet_of_lights.py](./bouquet_of_lights.py):

- `[0]` Rose Pink (`#ff4d88`), `[1]` Rose Cream (`#ffe8c8`), `[2]` Gold Leaves (`#ffc777`), `[3]` Wrap Deep Pink (`#c22e68`)
- `[4]` White Ribbon (`#ffffff`), `[5]` Tiny Blossoms (`#ffd9eb`), `[6]` Fairy Lights (`#ffd57a`), `[7]` Snowflakes & Sparkles (`#f0f7ff`)
- `[8]` Background Maroon (`#260512`), `[9]` Background Black (`#030104`), `[10]` Shift Gold (`#ffb338`), `[11]` Shift Orange (`#ff5c1a`)

---

## Running Locally

### 1. Interactive Web Version (`index.html`)

Browsers require `localhost` or `https://` for webcam (`getUserMedia`) and module imports:

```bash
python -m http.server 8000 --bind 127.0.0.1
```

Then open `http://127.0.0.1:8000/index.html`.

### 2. Python Offline 1080×1920 Renderer (`bouquet_of_lights.py`)

Requires Python with `numpy`, `opencv-python`, `pillow`, and `ffmpeg` (on `PATH` for MP4 export):

```bash
# Render a still preview frame (default t = 8.9s)
python bouquet_of_lights.py --preview

# Render a still frame at a specific timestamp
python bouquet_of_lights.py --preview --time 19.4 --out preview_title.png

# Render the full 1080x1920, 30fps, 20-second MP4 (165,000 points)
python bouquet_of_lights.py --render-video
```

---

## Repository Files

| File | Purpose |
| --- | --- |
| [index.html](./index.html) | Full-screen WebGL2 experience with MediaPipe hand gestures & audio |
| [bouquet_of_lights.py](./bouquet_of_lights.py) | Standalone NumPy / OpenCV / FFmpeg vertical 1080×1920 MP4 renderer |
| [bouquet_audio.mp3](./bouquet_audio.mp3) | Looping background soundtrack played from launch |
| [bouquet_of_lights_preview.png](./bouquet_of_lights_preview.png) | Still render generated by the Python renderer |
| [.gitignore](./.gitignore) | Ignores `.vercel`, Python bytecode, and rendered `.mp4` outputs |
