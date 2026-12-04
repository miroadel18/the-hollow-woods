"""textures.py - all textures are PAINTED BY CODE (procedural textures).

No image files have to be downloaded: the first time the game runs, every
texture is generated with numpy noise and saved in resources/textures/.
After that the saved PNG files are simply loaded (like lab 05).

The building block is "value noise": random numbers on a coarse grid,
smoothly interpolated.  Adding several layers of it (fractal noise / fBm)
gives natural looking patterns: soil, bark, stone, fog, clouds...
All noise here WRAPS AROUND, so the textures tile seamlessly with GL_REPEAT.
"""
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from glutils import texture_from_image, RESOURCES, load_texture

TEX_DIR = os.path.join(RESOURCES, "textures")
FONT_DIR = os.path.join(RESOURCES, "fonts")
SIZE = 512


# ---------------------------------------------------------------------------
# noise
# ---------------------------------------------------------------------------
def value_noise(size, cells, rng, stretch=(1, 1)):
    """Tileable smooth noise in [0, 1].  stretch=(1, 8) makes vertical streaks."""
    cx, cy = max(1, cells // stretch[0]), max(1, cells // stretch[1])
    grid = rng.random((cy, cx))
    y = np.linspace(0, cy, size, endpoint=False)
    x = np.linspace(0, cx, size, endpoint=False)
    y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - y0, x - x0
    fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)       # smoothstep
    y1, x1 = (y0 + 1) % cy, (x0 + 1) % cx
    a = grid[y0][:, x0]
    b = grid[y0][:, x1]
    c = grid[y1][:, x0]
    d = grid[y1][:, x1]
    top = a + (b - a) * fx[None, :]
    bottom = c + (d - c) * fx[None, :]
    return top + (bottom - top) * fy[:, None]


def fbm(size, base_cells, octaves, rng, stretch=(1, 1), gain=0.5):
    total, amp, norm = np.zeros((size, size)), 1.0, 0.0
    cells = base_cells
    for _ in range(octaves):
        total += amp * value_noise(size, cells, rng, stretch)
        norm += amp
        amp *= gain
        cells *= 2
    return total / norm


def colorize(t, stops):
    """Map values t in [0, 1] to colours using (position, (r, g, b)) stops."""
    t = np.clip(t, 0, 1)
    out = np.zeros(t.shape + (3,))
    pos = np.array([p for p, _ in stops])
    cols = np.array([c for _, c in stops], dtype=float)
    for ch in range(3):
        out[..., ch] = np.interp(t, pos, cols[:, ch])
    return out


def to_image(rgb, alpha=None):
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    if alpha is None:
        return Image.fromarray(rgb, "RGB")
    a = np.clip(alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, a]), "RGBA")


def contrast(t, amount):
    return np.clip((t - 0.5) * amount + 0.5, 0, 1)


# ---------------------------------------------------------------------------
# the textures
# ---------------------------------------------------------------------------
def make_ground_forest(rng):
    soil = fbm(SIZE, 8, 6, rng)
    moss = contrast(fbm(SIZE, 4, 5, rng), 2.2)
    rgb = colorize(soil, [(0, (34, 26, 18)), (0.5, (58, 44, 30)), (1, (82, 66, 44))])
    green = colorize(soil, [(0, (24, 38, 18)), (1, (58, 78, 34))])
    rgb = rgb * (1 - moss[..., None]) + green * moss[..., None]
    # scattered dead leaves
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(900):
        x, y = rng.integers(0, SIZE, 2)
        r = rng.integers(2, 6)
        c = tuple(int(v) for v in rng.choice([(96, 54, 26), (120, 76, 34), (70, 40, 22), (60, 70, 30)]))
        d.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=c)
    # grass blades
    for _ in range(1400):
        x, y = rng.integers(0, SIZE, 2)
        h = rng.integers(4, 10)
        c = (int(rng.integers(40, 70)), int(rng.integers(70, 105)), int(rng.integers(30, 50)))
        d.line([x, y, x + rng.integers(-2, 3), y - h], fill=c, width=1)
    return img.filter(ImageFilter.SMOOTH)


def make_ground_swamp(rng):
    mud = fbm(SIZE, 8, 6, rng)
    wet = contrast(fbm(SIZE, 4, 5, rng), 2.5)
    rgb = colorize(mud, [(0, (24, 26, 16)), (0.5, (44, 46, 26)), (1, (66, 64, 38))])
    slime = colorize(mud, [(0, (20, 40, 26)), (1, (40, 70, 40))])
    rgb = rgb * (1 - wet[..., None]) + slime * wet[..., None]
    return to_image(rgb)


def make_ground_grave(rng):
    dirt = fbm(SIZE, 8, 6, rng)
    grass = contrast(fbm(SIZE, 5, 5, rng), 2.0)
    rgb = colorize(dirt, [(0, (38, 34, 30)), (1, (78, 70, 60))])
    dead = colorize(dirt, [(0, (60, 58, 36)), (1, (104, 96, 60))])
    rgb = rgb * (1 - grass[..., None]) + dead * grass[..., None]
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(600):                                     # pebbles
        x, y = rng.integers(0, SIZE, 2)
        r = rng.integers(1, 4)
        g = int(rng.integers(70, 120))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(g, g, g - 6))
    return img


def make_bark(rng):
    streaks = fbm(SIZE, 16, 5, rng, stretch=(1, 8))
    detail = fbm(SIZE, 32, 4, rng)
    t = contrast(streaks * 0.75 + detail * 0.25, 1.8)
    rgb = colorize(t, [(0, (22, 16, 12)), (0.45, (52, 40, 30)), (1, (96, 80, 62))])
    return to_image(rgb)


def make_dead_bark(rng):
    streaks = fbm(SIZE, 16, 5, rng, stretch=(1, 10))
    t = contrast(streaks, 2.0)
    rgb = colorize(t, [(0, (30, 30, 28)), (0.5, (70, 68, 62)), (1, (118, 114, 104))])
    return to_image(rgb)


def make_leaves(rng):
    base = fbm(SIZE, 16, 5, rng)
    rgb = colorize(base, [(0, (10, 22, 12)), (0.5, (22, 44, 22)), (1, (44, 70, 34))])
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(2500):                                    # needle strokes
        x, y = rng.integers(0, SIZE, 2)
        ang = rng.uniform(-0.6, 0.6) - np.pi / 2
        L = rng.integers(6, 14)
        g = int(rng.integers(40, 95))
        d.line([x, y, x + L * np.cos(ang), y + L * np.sin(ang)],
               fill=(g // 3, g, g // 3), width=1)
    return img


def make_stone(rng):
    base = fbm(SIZE, 8, 7, rng)
    rgb = colorize(base, [(0, (52, 52, 54)), (0.5, (96, 96, 98)), (1, (140, 140, 136))])
    moss = contrast(fbm(SIZE, 4, 4, rng), 3.0) * 0.7
    rgb = rgb * (1 - moss[..., None]) + np.array([46, 66, 36]) * moss[..., None]
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(14):                                       # cracks
        x, y = rng.integers(0, SIZE, 2)
        pts = [(x, y)]
        for _ in range(8):
            x += rng.integers(-18, 19)
            y += rng.integers(4, 22)
            pts.append((x, y))
        d.line(pts, fill=(30, 30, 32), width=2)
    return img


def make_wood(rng):
    grain = fbm(SIZE, 8, 5, rng, stretch=(1, 16))
    rgb = colorize(contrast(grain, 1.6), [(0, (40, 26, 16)), (0.5, (78, 54, 34)), (1, (110, 80, 52))])
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for x in range(0, SIZE, SIZE // 6):                      # plank gaps
        d.line([x, 0, x, SIZE], fill=(18, 12, 8), width=4)
    return img


def make_metal(rng):
    base = fbm(SIZE, 16, 5, rng)
    rust = contrast(fbm(SIZE, 6, 5, rng), 2.5)
    rgb = colorize(base, [(0, (24, 24, 26)), (1, (70, 70, 74))])
    rgb = rgb * (1 - rust[..., None] * 0.6) + np.array([96, 48, 24]) * rust[..., None] * 0.6
    return to_image(rgb)


def make_cloth(rng):
    """A woven fabric: fine horizontal + vertical threads."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    weave = 0.5 + 0.25 * np.sin(x * 1.6) * np.sin(y * 1.6) + 0.15 * fbm(SIZE, 32, 3, rng)
    t = contrast(weave, 1.2)
    v = 150 + 90 * t
    return to_image(np.dstack([v, v, v]))           # grey - tinted by the shader


def make_skin(rng):
    t = fbm(SIZE, 16, 4, rng)
    return to_image(colorize(t, [(0, (196, 150, 120)), (1, (224, 184, 150))]))


def make_paper(rng):
    t = fbm(SIZE, 8, 6, rng)
    rgb = colorize(t, [(0, (176, 156, 114)), (1, (226, 210, 170))])
    stain = contrast(fbm(SIZE, 3, 4, rng), 3.0)
    rgb = rgb * (1 - stain[..., None] * 0.35) + np.array([110, 80, 40]) * stain[..., None] * 0.35
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for row in range(60, SIZE - 40, 34):                     # fake hand-writing lines
        x = 40
        while x < SIZE - 60:
            w = int(rng.integers(14, 60))
            d.line([x, row, x + w, row + rng.integers(-2, 3)], fill=(50, 40, 34), width=3)
            x += w + int(rng.integers(8, 16))
    return img


def make_water(rng):
    t = fbm(SIZE, 8, 6, rng)
    rgb = colorize(t, [(0, (10, 20, 18)), (1, (40, 62, 54))])
    return to_image(rgb)


def make_ice(rng):
    """Frozen water: pale blue-grey with cloudy frost, darker deep patches and white CRACKS
    (random walks drawn with Pillow)."""
    from PIL import ImageDraw
    t = fbm(SIZE, 6, 6, rng)
    frost = contrast(fbm(SIZE, 24, 4, rng), 1.6)
    rgb = colorize(t * 0.7 + frost * 0.3, [(0, (58, 74, 86)), (0.55, (120, 140, 152)), (1, (196, 210, 218))])
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(26):                                   # long cracks that fork
        x, y = rng.uniform(0, SIZE, 2)
        a = rng.uniform(0, 6.28)
        for _seg in range(int(rng.integers(8, 22))):
            a += rng.uniform(-0.6, 0.6)
            nx, ny = x + np.cos(a) * rng.uniform(8, 26), y + np.sin(a) * rng.uniform(8, 26)
            d.line([(x, y), (nx, ny)], fill=(225, 235, 240), width=int(rng.integers(1, 3)))
            d.line([(x + 1, y + 1), (nx + 1, ny + 1)], fill=(40, 52, 62), width=1)
            x, y = nx % SIZE, ny % SIZE
    return img


def make_gold(rng):
    t = fbm(SIZE, 16, 4, rng)
    return to_image(colorize(t, [(0, (150, 104, 30)), (0.6, (220, 170, 60)), (1, (255, 226, 130))]))


def make_creature(rng):
    t = contrast(fbm(SIZE, 8, 6, rng), 2.0)
    v = 6 + 30 * t
    return to_image(np.dstack([v * 0.8, v * 0.7, v]))


def make_sky(rng):
    """Night sky for the inside of a sphere: stars + a pale moon."""
    w, h = 2048, 1024
    clouds = np.kron(fbm(512, 6, 6, rng), np.ones((2, 4)))[:h, :w]
    yy = np.linspace(1, 0, h)[:, None]                      # 1 = top of sky
    rgb = np.zeros((h, w, 3))
    rgb[..., 0] = 4 + 10 * yy
    rgb[..., 1] = 6 + 12 * yy
    rgb[..., 2] = 14 + 26 * yy
    rgb += (contrast(clouds, 1.8)[..., None] * np.array([14, 16, 22])) * (0.4 + 0.6 * yy)[..., None]
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(2600):
        x = int(rng.integers(0, w))
        y = int(h * rng.random() ** 1.6 * 0.6)              # more stars high up
        b = int(rng.integers(90, 255))
        if rng.random() < 0.05:
            d.ellipse([x - 1, y - 1, x + 1, y + 1], fill=(b, b, min(255, b + 20)))
        else:
            d.point((x, y), fill=(b, b, min(255, b + 20)))
    mx, my = int(w * 0.62), int(h * 0.22)                   # the moon + halo
    halo = Image.new("L", (w, h), 0)
    ImageDraw.Draw(halo).ellipse([mx - 120, my - 120, mx + 120, my + 120], fill=70)
    halo = halo.filter(ImageFilter.GaussianBlur(50))
    img = Image.composite(Image.new("RGB", (w, h), (120, 130, 150)), img, halo)
    d = ImageDraw.Draw(img)
    d.ellipse([mx - 34, my - 34, mx + 34, my + 34], fill=(226, 228, 214))
    for _ in range(9):                                       # craters
        cx, cy = mx + rng.integers(-22, 22), my + rng.integers(-22, 22)
        r = int(rng.integers(3, 8))
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(196, 198, 186))
    return img


def make_glow(rng):
    """Soft round spot with transparent edges - used for particles."""
    s = 128
    y, x = np.mgrid[0:s, 0:s]
    r = np.sqrt((x - s / 2 + 0.5) ** 2 + (y - s / 2 + 0.5) ** 2) / (s / 2)
    a = np.clip(1 - r, 0, 1) ** 2.2 * 255
    return to_image(np.full((s, s, 3), 255.0), a)


def make_smoke(rng):
    s = 128
    y, x = np.mgrid[0:s, 0:s]
    r = np.sqrt((x - s / 2) ** 2 + (y - s / 2) ** 2) / (s / 2)
    n = fbm(s, 4, 4, rng)
    a = np.clip(1 - r, 0, 1) ** 1.5 * (0.5 + n) * 255
    return to_image(np.full((s, s, 3), 255.0), np.clip(a, 0, 255))


def make_vignette(rng):
    s = 512
    y, x = np.mgrid[0:s, 0:s]
    r = np.sqrt((x - s / 2) ** 2 + (y - s / 2) ** 2) / (s / 2)
    a = np.clip((r - 0.45) / 0.75, 0, 1) ** 1.6 * 255
    return to_image(np.full((s, s, 3), 255.0), a)


def make_white(rng):
    return to_image(np.full((4, 4, 3), 255.0))



# ---------------------------------------------------------------------------
# textures for the foggy "grey dusk" look  (see-through ones use the ALPHA channel:
# the shader throws away pixels with alpha < 0.5 -> "alpha testing")
# ---------------------------------------------------------------------------
def make_needles(rng):
    """One pine branch seen from above: a twig along the middle (left = trunk side)
    with many small side twigs covered in short fine needles. Transparent elsewhere."""
    w, h = 512, 256
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cy = h // 2

    def twig(x0, y0, ang, length, width):
        x1, y1 = x0 + np.cos(ang) * length, y0 + np.sin(ang) * length
        steps = int(length / 1.6)
        for k in range(steps):                           # short needles along this twig
            t = k / max(1, steps)
            px, py = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
            for side in (-1, 1):
                a = ang + side * rng.uniform(0.6, 1.1)
                L = rng.uniform(5, 10) * (1.1 - 0.4 * t)
                g = int(rng.uniform(32, 80))
                d.line([px, py, px + np.cos(a) * L, py + np.sin(a) * L],
                       fill=(int(g * 0.72), g, int(g * 0.78), 255), width=1)
        d.line([x0, y0, x1, y1], fill=(44, 34, 26, 255), width=width)

    for i in range(15):                                   # many small side twigs
        x0 = 18 + i * 32
        spread = 1.0 - i / 18
        for side in (-1, 1):
            for _ in range(2):
                twig(x0 + rng.uniform(-6, 6), cy, side * rng.uniform(0.4, 1.0),
                     rng.uniform(45, 95) * spread, 2)
    twig(4, cy, 0.0, w - 16, 3)                           # main twig
    return img


def make_bush(rng):
    s = 512
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for _ in range(2600):
        # leaves inside a dome shape, thicker at the bottom
        a = rng.uniform(0, np.pi)
        r = np.sqrt(rng.random()) * s * 0.48
        x = s / 2 + np.cos(a) * r
        y = s - 6 - np.sin(a) * r * 0.95
        k = rng.uniform(4, 11)
        g = int(rng.uniform(35, 85))
        col = (int(g * 0.8), g, int(g * 0.65), 255) if rng.random() < 0.85 else (g + 20, int(g * 0.8), int(g * 0.5), 255)
        ang = rng.uniform(0, np.pi)
        dx, dy = np.cos(ang) * k, np.sin(ang) * k * 0.5
        d.polygon([(x - dx, y - dy), (x + dy * 0.6, y - dx * 0.6), (x + dx, y + dy), (x - dy * 0.6, y + dx * 0.6)], fill=col)
    return img


def make_grass(rng):
    s = 256
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for _ in range(170):
        x = rng.uniform(10, s - 10)
        h = rng.uniform(0.35, 0.95) * s
        bend = rng.uniform(-30, 30)
        g = int(rng.uniform(110, 185))
        col = (g, int(g * 0.94), int(g * 0.66), 255) if rng.random() < 0.65 else (int(g * 0.7), int(g * 0.8), int(g * 0.58), 255)
        pts = [(x + bend * (t ** 2), s - t * h) for t in np.linspace(0, 1, 6)]
        d.line(pts, fill=col, width=2)
    return img


def make_sky_overcast(rng):
    """Heavy grey clouds with a brighter patch where the sun hides."""
    w, h = 2048, 1024
    big = np.kron(fbm(512, 4, 6, rng), np.ones((2, 4)))[:h, :w]
    small = np.kron(fbm(512, 12, 5, rng), np.ones((2, 4)))[:h, :w]
    c = contrast(big * 0.7 + small * 0.3, 1.6)
    yy = np.linspace(0, 1, h)[:, None]                      # 0 = top of the sky
    xx = np.linspace(0, 1, w)[None, :]
    dx = (xx - 0.62 + 0.5) % 1.0 - 0.5                      # wraps round: no seam where u = 0 meets u = 1
    sun = np.exp(-((dx * 3.2) ** 2 + ((yy - 0.30) * 5.0) ** 2))
    v = 105 + 70 * c - 35 * (1 - yy) * (1 - sun) + 85 * sun * (0.4 + 0.6 * c)
    rgb = np.dstack([v * 0.97, v * 0.99, v * 1.03])
    return to_image(rgb)


def make_ground_grass(rng):
    soil = fbm(SIZE, 8, 6, rng)
    dry = contrast(fbm(SIZE, 4, 5, rng), 2.0)
    rgb = colorize(soil, [(0, (52, 48, 38)), (1, (92, 86, 66))])
    green = colorize(soil, [(0, (44, 52, 36)), (1, (84, 92, 64))])
    rgb = rgb * (1 - dry[..., None]) + green * dry[..., None]
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(1600):                                    # dead leaves and twigs
        x, y = rng.integers(0, SIZE, 2)
        if rng.random() < 0.7:
            r = int(rng.integers(2, 5))
            g = int(rng.integers(50, 100))
            d.ellipse([x - r, y - r // 2, x + r, y + r // 2], fill=(g + 25, g, int(g * 0.7)))
        else:
            L = int(rng.integers(5, 14))
            d.line([x, y, x + L, y + rng.integers(-4, 5)], fill=(48, 40, 32), width=1)
    return img.filter(ImageFilter.SMOOTH)


def make_mud(rng):
    t = fbm(SIZE, 10, 6, rng)
    rgb = colorize(t, [(0, (34, 28, 22)), (0.5, (58, 48, 38)), (1, (86, 74, 60))])
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for _ in range(500):                                     # small stones
        x, y = rng.integers(0, SIZE, 2)
        r = int(rng.integers(1, 4))
        g = int(rng.integers(60, 110))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(g, g - 4, g - 10))
    for _ in range(40):                                      # wheel ruts / footprints
        x, y = rng.integers(0, SIZE, 2)
        d.line([x, y, x + rng.integers(-60, 60), y + rng.integers(20, 80)], fill=(30, 25, 20), width=3)
    return img.filter(ImageFilter.SMOOTH)


def make_snow(rng):
    t = fbm(SIZE, 8, 6, rng)
    v = 178 + 55 * t
    return to_image(np.dstack([v * 0.97, v * 0.99, v * 1.02]))


def make_bricks(rng):
    """Old dark stone blocks (gate pillars, castle)."""
    base = fbm(SIZE, 16, 5, rng)
    rgb = colorize(base, [(0, (40, 39, 38)), (1, (92, 90, 86))])
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    rows = 8
    bh = SIZE // rows
    for r in range(rows):
        y = r * bh
        d.line([0, y, SIZE, y], fill=(22, 22, 22), width=3)
        off = (bh if r % 2 else 0)
        for x in range(-off, SIZE, bh * 2):
            d.line([x, y, x, y + bh], fill=(22, 22, 22), width=3)
    moss = contrast(fbm(SIZE, 4, 4, rng), 3.0) * 0.5
    arr = np.array(img, float)
    arr = arr * (1 - moss[..., None]) + np.array([50, 62, 40]) * moss[..., None]
    return to_image(arr)


def make_old_wood(rng):
    grain = fbm(SIZE, 6, 5, rng, stretch=(1, 16))
    rgb = colorize(contrast(grain, 1.8), [(0, (40, 36, 32)), (0.5, (80, 72, 62)), (1, (118, 108, 94))])
    img = to_image(rgb)
    d = ImageDraw.Draw(img)
    for x in range(0, SIZE, SIZE // 4):
        d.line([x, 0, x, SIZE], fill=(24, 20, 18), width=3)
    return img


def make_wool(rng):
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    weave = 0.5 + 0.2 * np.sin((x + y) * 0.9) + 0.25 * fbm(SIZE, 48, 3, rng)
    v = 170 + 70 * contrast(weave, 1.1)
    return to_image(np.dstack([v, v, v]))

GENERATORS = {
    "ground_forest": make_ground_forest, "ground_swamp": make_ground_swamp,
    "ground_grave": make_ground_grave, "bark": make_bark, "dead_bark": make_dead_bark,
    "leaves": make_leaves, "stone": make_stone, "wood": make_wood, "metal": make_metal,
    "cloth": make_cloth, "skin": make_skin, "paper": make_paper, "water": make_water,
    "gold": make_gold, "creature": make_creature, "sky": make_sky, "glow": make_glow,
    "smoke": make_smoke, "vignette": make_vignette, "white": make_white,
    "needles": make_needles, "bush": make_bush, "grass": make_grass, "sky_overcast": make_sky_overcast,
    "ground_grass": make_ground_grass, "mud": make_mud, "snow": make_snow, "bricks": make_bricks,
    "old_wood": make_old_wood, "wool": make_wool, "ice": make_ice,
}
NO_REPEAT = {"glow", "smoke", "vignette", "sky", "sky_overcast", "needles", "bush", "grass"}


def fill_transparent(img):
    """Give fully transparent pixels the AVERAGE colour of the visible ones.
    Otherwise mipmapping mixes in the black background and cut-out foliage
    turns dark at a distance."""
    a = np.array(img.convert("RGBA"), float)
    vis = a[..., 3] > 127
    if vis.any():
        mean = a[vis][:, :3].mean(0)
        a[~vis, :3] = mean
    return Image.fromarray(a.astype(np.uint8), "RGBA")


CUTOUT = {"needles", "bush", "grass"}


def generate_all(force=False):
    """Create any PNG that is missing in resources/textures/."""
    os.makedirs(TEX_DIR, exist_ok=True)
    for i, (name, fn) in enumerate(GENERATORS.items()):
        path = os.path.join(TEX_DIR, name + ".png")
        if force or not os.path.exists(path):
            print(f"  painting texture: {name}")
            img = fn(np.random.default_rng(1000 + i))
            if name in CUTOUT:
                img = fill_transparent(img)
            img.save(path)


# Photographic textures (Poly Haven, CC0) that REPLACE some of the painted ones.
# The colour of each photo is darkened/tinted a little so it sits in the same moody palette.
HD_DIR = os.path.join(RESOURCES, "textures_hd")
HD = {   # our name: (Poly Haven texture, brightness[, how much of the photo: the rest is our painted texture])
    "ground_grass": ("leaves_forest_ground", 0.62, 0.45),     # fewer leaves: mostly the painted soil
    "ground_forest": ("leaves_forest_ground", 0.62, 0.45),
    "mud": ("brown_mud_leaves_01", 0.9),
    "snow": ("snow_02", 1.0),
    "bark": ("pine_bark", 0.9),
    "dead_bark": ("pine_bark", 0.65),
    "stone": ("rock_face_03", 0.9),
    "bricks": ("medieval_blocks_03", 0.85),
    "old_wood": ("old_planks_02", 0.9),
    "metal": ("rusty_metal_02", 0.8),
}


def _hd_image(name):
    src, k = HD[name][:2]
    mix = HD[name][2] if len(HD[name]) > 2 else 1.0
    path = os.path.join(HD_DIR, src + "_diff.jpg")
    if not os.path.exists(path):
        return None
    img = Image.open(path).convert("RGB")
    a = np.asarray(img, dtype=np.float32) * k
    grey = a.mean(axis=2, keepdims=True)
    a = grey + (a - grey) * 0.7                     # a bit less colour: the cold, foggy palette
    if mix < 1.0:                                   # blend with our own painted texture
        own = Image.open(os.path.join(TEX_DIR, name + ".png")).convert("RGB").resize(img.size)
        a = a * mix + np.asarray(own, dtype=np.float32) * (1.0 - mix)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def load_all():
    """Generate (if needed) and upload every texture. Returns {name: texture id}.
    Names in HD use the photographic texture when it is there."""
    generate_all()
    out = {}
    for name in GENERATORS:
        img = _hd_image(name) if name in HD else None
        if img is not None:
            out[name] = texture_from_image(img, repeat=True)
        else:
            out[name] = load_texture(os.path.join(TEX_DIR, name + ".png"), repeat=name not in NO_REPEAT)
    return out


if __name__ == "__main__":            # python3 textures.py  -> repaint everything
    generate_all(force=True)
