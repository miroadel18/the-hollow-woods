# The Hollow Woods

*A short third-person horror story in three chapters, built from scratch in Python and modern OpenGL 3.3.*

> You don't remember dying. Only the cold, the fog, and a lantern that will not go out.
> The castle on the mountain keeps what is left of you, locked away in its soul flames.
> Gather the flames. Cross the gorge. Break what binds you.

![Title screen](docs/title.jpg)

### ▶ [Watch the demo video](https://github.com/miroadel18/the-hollow-woods/releases/download/v1.0/The-Hollow-Woods-demo.mov)

A full playthrough (8 minutes): all three chapters, the ride, talking to the spirit, and an ending.
It is attached to the [v1.0 release](https://github.com/miroadel18/the-hollow-woods/releases/tag/v1.0).

You play a faceless wraith carrying a lantern through a fog-drowned forest, up a ruined mountain
railway, across a frozen village and into Blackmere Keep. An ancient spirit, chained beneath the
castle, guides you in riddles. **It is an AI character: you can speak to it with your
microphone or type to it, and it answers aloud, in old English, in character.**

CC416 Computer Graphics, Arab Academy for Science, Technology and Maritime Transport (AASTMT).

| Chapter I: The Forest Path | The Crossing |
|---|---|
| ![Chapter I](docs/chapter1.jpg) | ![The ride](docs/ride.jpg) |
| **Chapter II: The Frozen Mere** | **Chapter III: Blackmere Keep** |
| ![Chapter II](docs/chapter2.jpg) | ![Chapter III](docs/chapter3.jpg) |

---

## Quick start

You need **Python 3.9 or newer**, a machine with **OpenGL 3.3** (any Mac, Windows or Linux PC
from the last ten years), and about 1.5 GB of disk space.

```bash
git clone https://github.com/miroadel18/the-hollow-woods.git
cd the-hollow-woods
pip3 install -r requirements.txt
python3 main.py
```

The first start takes a little longer while textures are painted and cached. Headphones are
recommended.

### Jump to a chapter

```bash
python3 main.py --chapter 0    # Chapter I   - The Forest Path
python3 main.py --chapter 1    # The Crossing (the ride)
python3 main.py --chapter 2    # Chapter II  - The Frozen Mere
python3 main.py --chapter 3    # Chapter III - Blackmere Keep
```

### The talking spirit (optional)

The game runs and is fully playable without this. To let the spirit answer you freely:

1. The packages are already in `requirements.txt` (`anthropic`, `faster-whisper`,
   `sounddevice`, `piper-tts`).
2. Put an Anthropic API key in your environment (never in the code):

   ```bash
   export ANTHROPIC_API_KEY="..."
   ```

3. Allow the terminal to use the microphone the first time you hold **T**.

The spirit's voice is generated **offline** on your own computer (Piper neural voice), and
speech recognition also runs locally (Whisper). Only the spirit's *words* come from the
Claude API. `python3 tools/spirit_test.py` checks the connection with a single question.

---

## Controls

| Key | Action |
|-----|--------|
| **W A S D** / arrow keys | move (relative to the camera) |
| **Mouse** | look around |
| **Shift** | run |
| **F** | lantern on / off (it burns oil) |
| **E** | read a note |
| **T** (tap) | hear the spirit's riddle again |
| **T** (hold) | speak to the spirit through the microphone; release to send |
| **Enter** (while playing) | type a message to the spirit; Enter sends, Esc cancels |
| **1 / 2** | make the final choice |
| **V** | first-person / third-person camera |
| **Scroll** | camera distance |
| **B** | volumetric light beam on / off |
| **I** | show FPS and frame timing |
| **[** and **]** | lower / raise the 3D render resolution |
| **Esc** / **P** | pause (then **R** restarts the chapter, **Q** quits) |
| **Enter** / **Space** | continue on story screens |

---

## How to play

**Your lantern is your life.** It burns oil, so keep an eye on the gauge. In the Frozen Mere
the Harvesters, hooded hunters of souls, fly at you out of the fog; if one reaches you, the
chapter starts again.

### Chapter I: The Forest Path
Leave the path and find **three soul flames** hidden among the ruins. The flames flee from
you, so watch the **minimap** (white dots) and chase them down. With all three, the gate
opens. *Reward: the Everburning Wick (your lantern burns far more slowly).*

### The Crossing
An open cart carries you up the old mountain line, over a vast bridge, through snow and
sudden fog. You don't walk: just look around and **listen**. The spirit speaks to you for
the first time.

### Chapter II: The Frozen Mere
A drowned village under ice. The lord hid three souls *inside things*. The spirit can only
guide you in **riddles** (an upturned boat, a silent bell, a weeping stone lady...). The
minimap shows where the flames are, and you can ask the spirit for help aloud.
*Reward: Elinor's Ring.*

### Chapter III: Blackmere Keep
Inside the castle: the great hall, the throne room, the dungeon cells, the tunnels. Find the
**two souls** held in the keep, then go down to **the heart**, where the spirit is chained,
and learn who you really are.

### The ending
At the heart you choose, with **1** or **2**:
1. **Break the last chain**: give back what you took, and fade.
2. **Take the spirit's power**: and rule Blackmere again.

Each choice has its own ending. The full story is in [STORY.md](STORY.md) (spoilers!).

---

## Graphics techniques (course topics)

Everything is drawn with our own OpenGL 3.3 core-profile code: GLFW window, a `Shader` class,
GLSL files, PyGLM maths and numpy. No game engine.

| Topic | Where | What it does |
|-------|-------|--------------|
| VAO / VBO / EBO | `meshes.py` | every shape is built from triangles; 8 floats per vertex (position, normal, UV) |
| Batching | `world.py` | hundreds of trees and rocks merged into one mesh per material, a few draw calls for the whole forest |
| Transformations | everywhere | `glm.translate / rotate / scale`, model matrix, normal matrix = `transpose(inverse(model))` |
| **Hierarchical modelling** | `characters.py` | the wraith, the Harvesters and the dragons: every part's matrix is built on its parent's (body → neck chain → head, shoulder → wing → wingtip); the wraith even tilts with the cart |
| Cameras | `camera.py` | third-person orbit camera with collision, first-person toggle, `lookAt`, perspective projection |
| **Second viewport + orthographic projection** | `main.py` `render_minimap` | the minimap is the same scene drawn from above with `glm.ortho` in its own `glViewport`, cleared with the scissor test |
| **Lighting** | `shaders/lighting.glsl` | Blinn-Phong: ambient + diffuse + specular, moonlight (directional), lantern and torches (point lights, the nearest 8 chosen each frame), emission, hemisphere ambient |
| **Shadows** | `shadows.py`, `shadow.vs/fs` | an omnidirectional **cube-map shadow** from the lantern: six depth views around the light, compared per pixel |
| Textures | `textures.py`, `models.py` | procedural textures painted with numpy noise, plus imported models with **normal maps**; mipmaps, `GL_REPEAT`, scrolling UVs |
| Alpha testing / blending | `scene.fs`, particles, HUD | pine needles and grass discard transparent pixels; ghosts, smoke and fades use alpha blending; glows use additive blending |
| Fog | `lighting.glsl` | exponential-squared fog per chapter, plus sudden **fog surges** on the ride |
| **Framebuffer + post-processing** | `postfx.py`, `post.fs`, `bloom_*.fs` | the scene is drawn into a float texture (FBO), then **bloom** (a blur chain of smaller and smaller textures), filmic tone mapping, colour grading, vignette and film grain |
| Volumetric light | `lighting.glsl` | ray-marching along each pixel's view ray to light the fog inside the lantern's beam |
| **Physics: cloth** | `cloth.py` | the wraith's cape and the castle banners are Verlet mass-spring cloth, pinned at the top and blown by the wind |
| GPU particles | `snow.py` | thousands of snowflakes as `GL_POINTS`, moved entirely in the vertex shader: one draw call, no CPU work |
| Billboards | `particles.py` | embers, smoke and sparkles as camera-facing quads |
| Sky | `shaders/sky.*` | a sky dome drawn without the view translation, depth forced to the far plane |
| Vertex animation | `scene.vs` | grass and branches sway in the wind |
| Imported 3D models | `models.py`, `tools/blender/` | glTF 2.0 loader; models prepared and optimised with Blender Python scripts |
| 2D text and HUD | `hud.py` | Pillow renders TrueType fonts into cached textures, drawn with an orthographic projection |
| Sound | `sounds.py` | 3D-positioned sound effects, looping ambience, and the spirit's voice on its own channel |

---

## Project layout

```
main.py         game states, update loop, all render passes, HUD and menus
levels.py       the story and settings of every chapter
world.py        builds a chapter: terrain, trees, ruins, gate, collision
mere.py         Chapter II: the frozen village and its riddles
keep.py         Chapter III: the castle, the heart and the endings
ride.py         The Crossing: the cart ride between Chapters I and II
characters.py   the wraith, Harvesters and dragons (hierarchical models)
spirit.py       the AI spirit: Claude for its words, Whisper to hear you, Piper for its voice
camera.py  cloth.py  shadows.py  postfx.py  snow.py  particles.py  scares.py
meshes.py  models.py  textures.py  hud.py  icons.py  sounds.py  glutils.py
shaders/        all GLSL shaders (lighting.glsl is shared)
assets/         3D models (glTF)
resources/      fonts, sounds, the spirit's voice model
tools/          Blender scripts and asset preparation tools
selftest.py     plays scripted moments and saves screenshots
```

`python3 main.py --selftest` runs through every chapter and saves screenshots to
`screenshots/`: a quick check that everything renders.

---

## Credits

All 3D models, sounds, fonts and voices are free assets used under their licences
(CC BY, CC0, SIL Open Font License, CC BY-SA). The full list, with authors and links, is in
[CREDITS.md](CREDITS.md).
