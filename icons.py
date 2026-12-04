"""icons.py - small map SYMBOLS for the minimap (no words, just pictures).

Each icon is drawn with Pillow at 4x size (white shapes on a transparent
background) and shrunk down, which smooths the edges (anti-aliasing).  All icons
sit side by side in ONE texture (an atlas); the HUD picks one with a UV rectangle.
"""
from PIL import Image, ImageDraw

from glutils import texture_from_image

S = 128                     # one icon cell while drawing (shrunk to 48 px)
OUT = 48
NAMES = ["well", "watchtower", "chapel", "collapsed", "statues", "camp", "stairs",
         "house", "gate", "shrine", "arch", "graveyard", "castle", "seal",
         "boat", "bell", "pier", "oak", "stones"]


def _draw(name, d):
    W = (255, 255, 255, 255)
    t = 9                                                   # line width
    if name == "well":                                      # round stone well with a little roof
        d.polygon([(24, 48), (64, 18), (104, 48)], fill=W)
        d.line([(34, 48), (34, 80)], fill=W, width=t)
        d.line([(94, 48), (94, 80)], fill=W, width=t)
        d.ellipse([22, 74, 106, 92], outline=W, width=t)
        d.rectangle([26, 84, 102, 112], fill=W)
    elif name == "watchtower":                              # tall tower with battlements
        d.rectangle([44, 34, 84, 112], fill=W)
        for x in (36, 56, 76):
            d.rectangle([x, 16, x + 16, 36], fill=W)
        d.rectangle([58, 54, 70, 72], fill=(0, 0, 0, 0))
    elif name == "chapel":                                  # pointed roof and a spire, NO cross
        d.polygon([(22, 64), (64, 30), (106, 64)], fill=W)
        d.rectangle([30, 62, 98, 112], fill=W)
        d.polygon([(56, 34), (64, 6), (72, 34)], fill=W)
        d.pieslice([52, 78, 76, 102], 180, 360, fill=(0, 0, 0, 0))
        d.rectangle([52, 90, 76, 112], fill=(0, 0, 0, 0))
    elif name == "collapsed":                               # a broken column and fallen blocks
        d.polygon([(30, 112), (30, 40), (44, 30), (52, 46), (60, 36), (60, 112)], fill=W)
        d.rectangle([70, 92, 112, 112], fill=W)
        d.polygon([(74, 86), (86, 62), (104, 70), (96, 88)], fill=W)
    elif name == "statues":                                 # a figure on a plinth
        d.ellipse([50, 12, 78, 40], fill=W)
        d.polygon([(42, 92), (52, 44), (76, 44), (86, 92)], fill=W)
        d.rectangle([32, 94, 96, 114], fill=W)
    elif name == "camp":                                    # a tent
        d.polygon([(14, 108), (64, 22), (114, 108)], fill=W)
        d.polygon([(52, 108), (64, 74), (76, 108)], fill=(0, 0, 0, 0))
    elif name == "stairs":                                  # steps going up
        for k in range(4):
            d.rectangle([20 + k * 22, 90 - k * 22, 108, 112 - k * 22], fill=W)
    elif name == "house":                                   # a small house
        d.polygon([(16, 60), (64, 18), (112, 60)], fill=W)
        d.rectangle([28, 58, 100, 112], fill=W)
        d.rectangle([56, 80, 74, 112], fill=(0, 0, 0, 0))
    elif name == "gate":                                    # two posts with an arch between
        d.rectangle([18, 30, 36, 114], fill=W)
        d.rectangle([92, 30, 110, 114], fill=W)
        d.arc([22, 18, 106, 86], 180, 360, fill=W, width=t + 2)
        for x in (50, 64, 78):
            d.line([(x, 52), (x, 114)], fill=W, width=5)
    elif name == "shrine":                                  # a small roofed niche with a flame
        d.polygon([(26, 48), (64, 16), (102, 48)], fill=W)
        d.rectangle([34, 46, 94, 112], fill=W)
        d.ellipse([54, 64, 74, 96], fill=(0, 0, 0, 0))
    elif name == "arch":                                    # a stone arch
        d.rectangle([20, 50, 40, 114], fill=W)
        d.rectangle([88, 50, 108, 114], fill=W)
        d.arc([20, 14, 108, 102], 180, 360, fill=W, width=20)
    elif name == "graveyard":                               # rounded headstones
        for x, h in ((18, 50), (70, 34)):
            d.pieslice([x, h, x + 40, h + 40], 180, 360, fill=W)
            d.rectangle([x, h + 20, x + 40, 112], fill=W)
    elif name == "castle":                                  # towers and a keep
        d.rectangle([16, 52, 112, 112], fill=W)
        for x in (16, 52, 88):
            d.rectangle([x, 26, x + 24, 56], fill=W)
        d.pieslice([52, 82, 76, 106], 180, 360, fill=(0, 0, 0, 0))
        d.rectangle([52, 94, 76, 112], fill=(0, 0, 0, 0))
    elif name == "boat":                                    # a rowboat seen from the side
        d.polygon([(10, 64), (118, 64), (100, 98), (28, 98)], fill=W)
        d.line([(64, 64), (64, 20)], fill=W, width=t)
        d.polygon([(70, 24), (104, 58), (70, 58)], fill=W)
    elif name == "bell":                                    # a bell under a beam
        d.rectangle([18, 14, 110, 26], fill=W)
        d.line([(64, 26), (64, 36)], fill=W, width=t)
        d.polygon([(48, 38), (80, 38), (100, 100), (28, 100)], fill=W)
        d.rectangle([22, 98, 106, 108], fill=W)
        d.ellipse([56, 104, 72, 120], fill=W)
    elif name == "pier":                                    # planks on posts, ending over water
        d.rectangle([8, 54, 92, 66], fill=W)
        for x in (16, 48, 80):
            d.rectangle([x, 66, x + 9, 104], fill=W)
        for k in range(3):
            d.arc([20 + k * 30, 100, 50 + k * 30, 120], 200, 340, fill=W, width=5)
    elif name == "oak":                                     # a big dead tree
        d.rectangle([56, 64, 72, 116], fill=W)
        for a, b in (((64, 70), (24, 30)), ((64, 66), (104, 26)), ((64, 80), (16, 58)), ((64, 78), (112, 56)),
                     ((44, 50), (40, 12)), ((86, 46), (90, 10))):
            d.line([a, b], fill=W, width=t)
    elif name == "stones":                                  # standing stones in a ring
        for x, h in ((14, 54), (40, 36), (70, 36), (96, 54)):
            d.rectangle([x, h, x + 20, 112], fill=W)
    elif name == "seal":                                    # a ring with a rune
        d.ellipse([16, 16, 112, 112], outline=W, width=t)
        d.line([(64, 34), (64, 94)], fill=W, width=t)
        d.line([(42, 52), (86, 76)], fill=W, width=t)
        d.line([(42, 76), (86, 52)], fill=W, width=t)


class MapIcons:
    def __init__(self):
        atlas = Image.new("RGBA", (OUT * len(NAMES), OUT), (0, 0, 0, 0))
        for k, name in enumerate(NAMES):
            big = Image.new("RGBA", (S, S), (0, 0, 0, 0))
            _draw(name, ImageDraw.Draw(big))
            atlas.paste(big.resize((OUT, OUT), Image.LANCZOS), (k * OUT, 0))
        self.texture = texture_from_image(atlas, repeat=False, mipmaps=True)
        self.count = len(NAMES)

    def uv(self, name):
        """UV rectangle (u, v, width, height) of one icon in the atlas."""
        k = NAMES.index(name)
        return (k / self.count, 0.0, 1.0 / self.count, 1.0)

    def draw(self, hud, name, x, y, size, color=(0.9, 0.85, 0.75, 0.95)):
        """Draw the icon centred at (x, y), on a dark disc so it reads on any map colour."""
        hud.image(hud.textures["glow"], x - size * 0.85, y - size * 0.85, size * 1.7, size * 1.7,
                  (0.0, 0.0, 0.0, 0.75))
        hud.image(self.texture, x - size / 2, y - size / 2, size, size, color, self.uv(name))
