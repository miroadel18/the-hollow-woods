"""postfx.py - render the 3D scene into a texture, then post-process it.

A FRAMEBUFFER OBJECT (FBO) is an off-screen place to draw into:
    colour  -> a texture (so a shader can read it afterwards)
    depth   -> a renderbuffer (only needed for the depth test)

Every frame:
    1. bind the FBO, draw the whole 3D scene into it
    2. BLOOM: copy the bright parts into a chain of smaller and smaller
       textures (each one blurred), then add them back up the chain
       -> a soft glow image (bloom_down.fs, bloom_up.fs)
    3. bind the screen (framebuffer 0), draw ONE rectangle covering the
       screen with post.fs, which adds the glow and grades the result.

Bonus: the FBO can be SMALLER than the window (render scale).  Fewer pixels
to shade = faster, and the result is stretched smoothly to the screen.
"""
import ctypes

import numpy as np
from OpenGL import GL

from glutils import Shader


BLOOM_LEVELS = 6


class PostFX:
    def __init__(self):
        self.shader = Shader("post.vs", "post.fs")
        self.down = Shader("post.vs", "bloom_down.fs")
        self.up = Shader("post.vs", "bloom_up.fs")
        self.fbo = self.color = self.depth = None
        self.bloom_fbo = GL.glGenFramebuffers(1)
        self.mips = []                  # (texture, width, height), each half the size of the last
        self.size = (0, 0)
        data = np.array([0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1,
                         0, 0, 0, 0, 1, 1, 1, 1, 0, 1, 0, 1], np.float32)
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

    def resize(self, w, h):
        w, h = max(1, int(w)), max(1, int(h))
        if (w, h) == self.size:
            return
        if self.fbo is not None:
            GL.glDeleteFramebuffers(1, [self.fbo])
            GL.glDeleteTextures(1, [self.color])
            GL.glDeleteRenderbuffers(1, [self.depth])
        if self.mips:
            GL.glDeleteTextures(len(self.mips), [m[0] for m in self.mips])
        self.mips = []
        mw, mh = w, h
        for _ in range(BLOOM_LEVELS):
            mw, mh = max(1, mw // 2), max(1, mh // 2)
            tex = GL.glGenTextures(1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_R11F_G11F_B10F, mw, mh, 0, GL.GL_RGB, GL.GL_FLOAT, None)
            for p, v in ((GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR), (GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR),
                         (GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE), (GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)):
                GL.glTexParameteri(GL.GL_TEXTURE_2D, p, v)
            self.mips.append((tex, mw, mh))
        self.size = (w, h)
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        # colour texture (16-bit float so bright lights can go above 1.0 before grading)
        self.color = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA16F, w, h, 0, GL.GL_RGBA, GL.GL_FLOAT, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self.color, 0)
        # depth buffer
        self.depth = GL.glGenRenderbuffers(1)
        GL.glBindRenderbuffer(GL.GL_RENDERBUFFER, self.depth)
        GL.glRenderbufferStorage(GL.GL_RENDERBUFFER, GL.GL_DEPTH_COMPONENT24, w, h)
        GL.glFramebufferRenderbuffer(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_RENDERBUFFER, self.depth)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("framebuffer is not complete")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)

    def begin(self):
        """Start drawing the scene into the off-screen texture."""
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, *self.size)

    def _pass(self, target):
        tex, w, h = target
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, tex, 0)
        GL.glViewport(0, 0, w, h)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)

    def bloom(self, look):
        """Build the glow image in self.mips[0]."""
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.bloom_fbo)
        GL.glBindVertexArray(self.vao)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        # down: scene -> 1/2 -> 1/4 -> ... (the first pass keeps only bright light)
        d = self.down
        d.use()
        d.set_int("srcTex", 0)
        d.set_float("threshold", look.get("bloom_threshold", 0.9))
        d.set_float("knee", 0.5)
        src = (self.color, self.size[0], self.size[1])
        for i, mip in enumerate(self.mips):
            d.set_int("firstPass", 1 if i == 0 else 0)
            d.set_vec2("texel", 1.0 / src[1], 1.0 / src[2])
            GL.glBindTexture(GL.GL_TEXTURE_2D, src[0])
            self._pass(mip)
            src = mip
        # up: add each small blurred image onto the next bigger one
        u = self.up
        u.use()
        u.set_int("srcTex", 0)
        u.set_float("radius", 1.0)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_ONE, GL.GL_ONE)
        for i in range(len(self.mips) - 1, 0, -1):
            small, big = self.mips[i], self.mips[i - 1]
            u.set_vec2("texel", 1.0 / small[1], 1.0 / small[2])
            GL.glBindTexture(GL.GL_TEXTURE_2D, small[0])
            self._pass(big)
        GL.glDisable(GL.GL_BLEND)

    def end(self, screen_w, screen_h, time, look):
        """Draw the graded scene texture onto the whole screen."""
        self.bloom(look)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        GL.glViewport(0, 0, screen_w, screen_h)
        GL.glDisable(GL.GL_DEPTH_TEST)
        sh = self.shader
        sh.use()
        sh.set_int("sceneTex", 0)
        sh.set_float("time", time)
        sh.set_float("saturation", look["saturation"])
        sh.set_float("contrastAmount", look["contrast"])
        sh.set_float("exposure", look["exposure"])
        sh.set_vec3("grade", look["grade"])
        sh.set_float("grain", look["grain"])
        sh.set_float("vignette", look["vignette"])
        sh.set_float("fear", look.get("fear", 0.0))
        sh.set_vec2("resolution", screen_w, screen_h)
        sh.set_int("bloomTex", 1)
        sh.set_float("bloomStrength", look.get("bloom", 0.55))
        GL.glActiveTexture(GL.GL_TEXTURE1)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.mips[0][0])
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self.color)
        GL.glBindVertexArray(self.vao)
        GL.glDrawArrays(GL.GL_TRIANGLES, 0, 6)
        GL.glActiveTexture(GL.GL_TEXTURE1)               # unbind: next frame draws INTO this texture
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glEnable(GL.GL_DEPTH_TEST)
