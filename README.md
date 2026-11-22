# The Hollow Woods

A third-person horror game in **Python + modern OpenGL 3.3 (core profile)**, written in the
same style as the course labs (GLFW window, `Shader` class, GLSL files, PyGLM, Pillow textures).

> Your little brother Adam walked into the Hollow Woods at sunset and never came back.
> Find the iron keys, open the gates, and bring him home. Something in the trees hates the light.

## Run it (macOS / Windows / Linux)

```bash
pip3 install -r requirements.txt        # PyOpenGL glfw PyGLM numpy pillow
python3 main.py
```

The first start takes a few seconds, because every texture is painted by code and saved
in `resources/textures/`. To check that everything renders, run `python3 main.py --selftest`.
It plays scripted moments and saves screenshots in `screenshots/`.

## Controls

| Key | Action |
|-----|--------|
| W A S D / arrows | move (relative to the camera) |
| Mouse | look / aim the flashlight |
| Shift | run (uses stamina) |
| F | flashlight on/off (it drains the battery) |
| E | read a note |
| V | first-person / third-person camera |
| Scroll | camera distance |
| B | volumetric beam on/off |
| I | show FPS, Python time and 3D resolution |
| [ and ] | lower / raise the 3D resolution (render scale 0.30 - 1.00, default 0.75) |
| Esc / P | pause (then R restarts the chapter, Q quits) |
| Enter | continue on story screens |

## Gameplay

* **3 chapters**: The Forest Path (3 keys hidden at the cart, the shrine and the ruined arch), The Drowned Marsh (4 keys, 1 creature,
  water), The Hollow Graveyard (5 keys, 2 creatures, cabin, Adam waiting behind the last gate).
* **Keys** float and glow. When you have them all, the chapter's gate swings open.
* **Battery**: the flashlight drains it, battery pickups add 40%, and below 20% the light flickers.
* **The creature** walks toward you, but **it cannot move while your beam is on it**. Keep it
  lit for 3 seconds and it dissolves, then comes back later, far away. If it touches you,
  you restart the chapter.
* **Rewards** carry into the next chapter: the *Old Lantern Lens* (wider, longer beam) and the
  *Ranger's Map* (keys shown on the minimap, pinned to the edge when far away).
* **Notes** (9 in total) tell the story. The ending shows how many you read.

## Where each course topic is used

| Topic | Where | What to say about it |
|-------|-------|----------------------|
| VAO / VBO / EBO, `glDrawElements` | `meshes.py` `Mesh` | each vertex has 8 floats: position, normal, texture coordinate (same layout as lab 07) |
| Building shapes | `meshes.py` | box, cylinder, cone, sphere and terrain grid are all generated from triangles |
| Batching | `world.py` | 300+ trees are **merged** into one mesh per texture, so the forest takes about 10 draw calls |
| Transformations | everywhere | `glm.translate / rotate / scale`, model matrix, normal matrix = `transpose(inverse(model))` |
| **Hierarchical modelling** | `characters.py` | player, Adam and creature: every limb's matrix is built on its parent's (shoulder → elbow → hand → flashlight); walk cycle, waving, the creature's long arms |
| Viewing | `camera.py` | over-the-shoulder orbit camera with yaw/pitch (like lab 08's Camera); `lookAt`; first-person toggle; camera collision |
| Perspective projection | `camera.py` | `glm.perspective(60°, aspect, 0.1, 400)` |
| **Orthographic projection + 2nd viewport** | `main.py` `render_minimap` | the minimap is the same scene drawn from above with `glm.ortho`, in a small `glViewport`, cleared with the **scissor test** |
| Orthographic 2D | `hud.py` | HUD/menus in pixel coordinates (like `gluOrtho2D` in lab 01) |
| **Lighting (Phong / Blinn-Phong)** | `shaders/lighting.glsl` | ambient + diffuse + specular |
| Directional light | moon | parallel rays, direction matches the moon in the sky texture |
| **Spotlight** | flashlight | inner/outer cone (`cutOff`, `outerCutOff`) with a smooth edge and distance fall-off; follows the hand, aims at the screen centre |
| Point lights | keys, gate orbs, cabin window, fill light | up to 8, the 8 nearest are chosen each frame |
| Emission | keys, eyes, lens, window | colour that ignores lighting |
| **Textures** | `textures.py`, `glutils.py` | 20 **procedural** textures (noise / fBm painted with numpy), `GL_REPEAT` wrapping, mipmaps, texture-coordinate scaling, scrolling UVs for water |
| **Blending** | water, creature, particles, HUD, fades | `GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA` for transparency; **additive** `GL_SRC_ALPHA, GL_ONE` for glowing particles; depth writes off for particles |
| Fog | `lighting.glsl` `applyFog` | exponential-squared fog, different colour/density per chapter; `fogScale` lets the far castle/mountains show through as silhouettes |
| **Framebuffer + post-processing** | `postfx.py`, `shaders/post.fs` | the scene is drawn into a texture (FBO, 16-bit float colour + depth renderbuffer), then a full-screen pass does filmic tone mapping, desaturation, contrast, colour tint, vignette and film grain. The FBO can be smaller than the window (render scale) = faster |
| Hemisphere ambient | `lighting.glsl` | ambient = mix(ground colour, sky colour) by the normal's y: overcast-sky lighting |
| **Alpha testing** | `scene.fs` `alphaCutoff` | pine needles, bushes, grass: cards with a see-through texture; pixels with alpha < 0.5 are discarded. Transparent pixels are filled with the average colour so mipmaps don't turn dark |
| Terrain splatting | `scene.fs` `terrain` | 3 textures (grass, mud, snow) mixed by a mask texture painted with numpy: path, snow patches, shiny puddles |
| Vertex animation | `scene.vs` `sway` | grass and bushes bend in the wind (displaced in the vertex shader) |
| Procedural modelling | `world.py` | recursive bare trees, card pines, Catmull-Rom path, castle from cylinders/cones, fences, cart, shrine, arch |
| Dragons | `characters.py` `Dragon` | hierarchical: body → neck chain → head, tail chain, shoulder → inner wing → elbow → outer wing; sine waves travel along the chains |
| Volumetric beam | `lighting.glsl` `beamInFog` | ray-marches 10 steps along each pixel's view ray and adds the spotlight that hits the fog |
| Billboards / particles | `particles.py` | fireflies, key sparkles, creature smoke, water splashes: squares built facing the camera from its right/up vectors |
| Skybox / sky dome | `shaders/sky.*` | sphere drawn first with the translation removed from the view matrix, depth = 1 (`xyww`) |
| Text | `hud.py` | Pillow draws strings with .ttf fonts into textures (cached) |
| Collision | `world.py` `collide` | circles and boxes on the ground; the player and creatures are pushed out |
| Depth test tricks | sky, minimap markers | `GL_LEQUAL` for the sky, depth test off for markers drawn on top |

## Files

```
main.py          game states, update loop, all render passes, HUD screens
levels.py        STORY + settings of each chapter (edit this to change the game)
world.py         terrain, trees, rocks, graves, gate, cabin, items, collision
characters.py    player, Adam, creature (hierarchical models + AI)
camera.py        third/first-person camera
particles.py     billboard particle system
meshes.py        Mesh class + shape generators
textures.py      procedural texture painter
hud.py           2D drawing + text
glutils.py       window, Shader (with #include), texture loading (same API as the course)
shaders/         scene, sky, particle, hud shaders + lighting.glsl (shared)
selftest.py      automatic screenshots
resources/fonts  Creepster, Special Elite, Open Sans (SIL Open Font License / Apache)
```

## Ideas to add in the remaining time

* Sound (footsteps, heartbeat, creature whisper) with `pygame.mixer`
* Shadow mapping for the flashlight (a strong "advanced" feature)
* Normal maps on bark/stone
* A difficulty setting (creature speed, battery drain) in `levels.py`
* Save the best time to a file
