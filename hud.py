"""hud.py - everything drawn flat on the screen: HUD, menus, text, fades.

Drawing in 2D uses an ORTHOGRAPHIC projection where 1 unit = 1 pixel and
(0, 0) is the BOTTOM-left corner of the window.  Depth testing is turned
off and BLENDING is on, so text and panels can be partly transparent:

    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
    final = src.rgb * src.a + dst.rgb * (1 - src.a)

Text: OpenGL cannot draw letters by itself.  Each string is drawn into an
image with Pillow (using a .ttf font), uploaded as a texture once, cached,
and then drawn as a textured rectangle.
"""
import ctypes
import os
import textwrap

import glm
import numpy as np
from OpenGL import GL
from PIL import Image, ImageDraw, ImageFont

from glutils import RESOURCES, Shader, texture_from_image

FONTS = {
    "title": "Cinzel.ttf",                  # carved Roman capitals, for titles (Miro, 10 Dec)
    "note": "IMFellEnglish-Regular.ttf",    # an old printed book, for story, notes, subtitles
    "italic": "IMFellEnglish-Italic.ttf",   # the same, italic: prompts ("Press ENTER")
    "ui": "OpenSans.ttf",                   # clean HUD text
}


class HUD:
    def __init__(self, textures):
        self.shader = Shader("hud.vs", "hud.fs")
        self.textures = textures
        self.width = self.height = 1
        self.scale = 1.0                    # 2.0 on Retina screens
        self._text_cache = {}
        self._fonts = {}

        # one unit square (0..1), stretched to any rectangle by the 'rect' uniform
        data = np.array([0, 0, 0, 0,  1, 0, 1, 0,  1, 1, 1, 1,
                         0, 0, 0, 0,  1, 1, 1, 1,  0, 1, 0, 1], np.float32)
        self.vao = GL.glGenVertexArrays(1)
        vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(self.vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
        GL.glVertexAttribPointer(0, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(0))
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(1, 2, GL.GL_FLOAT, GL.GL_FALSE, 16, ctypes.c_void_p(8))
        GL.glEnableVertexAttribArray(1)
        GL.glBindVertexArray(0)

    # ------------------------------------------------------------------
    def begin(self, fb_width, fb_height, scale):
        """Set up 2D drawing for this frame."""
        self.width, self.height, self.scale = fb_width, fb_height, scale
        GL.glViewport(0, 0, fb_width, fb_height)
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        self.shader.use()
        self.shader.set_mat4("projection", glm.ortho(0, fb_width, 0, fb_height, -1, 1))
        self.shader.set_int("hudTex", 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindVertexArray(self.vao)

    def end(self):
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_BLEND)

    def image(self, texture, x, y, w, h, color=(1, 1, 1, 1), uv=(0, 0, 1, 1)):
        GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
        self.shader.set_vec4("rect", (x, y, w, h))
        self.shader.set_vec4("uvRect", uv)
        self.shader.set_vec4("color", color)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

    def rect(self, x, y, w, h, color):
        self.image(self.textures["white"], x, y, w, h, color)

    def frame(self, x, y, w, h, color, t=2):
        self.rect(x, y, w, t, color)
        self.rect(x, y + h - t, w, t, color)
        self.rect(x, y, t, h, color)
        self.rect(x + w - t, y, t, h, color)

    def fullscreen(self, name, color):
        self.image(self.textures[name], 0, 0, self.width, self.height, color)

    # ------------------------------------------------------------------
    # text
    # ------------------------------------------------------------------
    def _font(self, kind, size):
        key = (kind, size)
        if key not in self._fonts:
            path = os.path.join(RESOURCES, "fonts", FONTS[kind])
            try:
                self._fonts[key] = ImageFont.truetype(path, size)
                if kind == "title":
                    try: self._fonts[key].set_variation_by_name("Bold")
                    except Exception: pass
            except OSError:
                self._fonts[key] = ImageFont.load_default(size)
        return self._fonts[key]

    def _text_texture(self, text, kind, size, wrap, align):
        key = (text, kind, size, wrap, align)
        if key in self._text_cache:
            return self._text_cache[key]
        font = self._font(kind, size)
        if wrap:
            paragraphs = text.split("\n")
            text = "\n".join(textwrap.fill(p, wrap) if p else "" for p in paragraphs)
        spacing = int(size * 0.35)
        probe = ImageDraw.Draw(Image.new("L", (1, 1)))
        l, t, r, b = probe.multiline_textbbox((0, 0), text, font=font, spacing=spacing, align=align)
        w, h = int(max(1, r - l + 8)), int(max(1, b - t + 8))
        img = Image.new("RGBA", (w, h), (255, 255, 255, 0))
        ImageDraw.Draw(img).multiline_text((4 - l, 4 - t), text, font=font, fill=(255, 255, 255, 255),
                                           spacing=spacing, align=align)
        tex = texture_from_image(img, repeat=False, mipmaps=False)
        if len(self._text_cache) > 300:                   # don't keep thousands of textures
            old_key = next(iter(self._text_cache))
            GL.glDeleteTextures(1, [self._text_cache.pop(old_key)[0]])
        self._text_cache[key] = (tex, w, h)
        return self._text_cache[key]

    def text(self, text, x, y, size=24, color=(1, 1, 1, 1), kind="ui", anchor="left",
             wrap=0, align="left", shadow=True):
        """Draw text with its BOTTOM at y (pixels). size is in points, scaled for Retina.
        anchor: 'left', 'center' or 'right'.  Returns (width, height) in pixels."""
        px = int(size * self.scale)
        tex, w, h = self._text_texture(text, kind, px, wrap, align)
        if anchor == "center":
            x -= w / 2
        elif anchor == "right":
            x -= w
        if shadow:
            self.image(tex, x + 2 * self.scale, y - 2 * self.scale, w, h, (0, 0, 0, color[3] * 0.8))
        self.image(tex, x, y, w, h, color)
        return w, h

    def text_size(self, text, size=24, kind="ui", wrap=0, align="left"):
        _, w, h = self._text_texture(text, kind, int(size * self.scale), wrap, align)
        return w, h
