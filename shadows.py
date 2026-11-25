"""shadows.py - real-time shadows from the wraith's lantern.

The lantern is a POINT light, so it needs an OMNIDIRECTIONAL shadow map:
a CUBE MAP of six depth images around the lantern.

Every frame:
    1. SHADOW PASS - draw the objects near the lantern into the cube map.
       Instead of a colour, each pixel stores how far the nearest surface is
       from the lantern (shadow.vs / shadow.fs).  The six faces are six
       90-degree cameras; each face only draws the objects inside its view
       (tested on the CPU with a bounding sphere).
    2. MAIN PASS - for every pixel lit by the lantern, scene.fs compares its
       own distance to the lantern with the distance stored in the cube map
       in that direction.  Further away = something is in between = shadow.
       Several nearby directions are averaged (PCF) for soft edges.
"""
import glm
from OpenGL import GL

from glutils import Shader

SHADOW_UNIT = 4                   # texture unit the cube map is read from


class LanternShadow:
    def __init__(self, size=1024, far=8.5):
        self.size, self.far = size, far
        self.shader = Shader("shadow.vs", "shadow.fs")
        self.cube = GL.glGenTextures(1)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.cube)
        for face in range(6):
            GL.glTexImage2D(GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, 0, GL.GL_DEPTH_COMPONENT24,
                            size, size, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None)
        for p in (GL.GL_TEXTURE_MIN_FILTER, GL.GL_TEXTURE_MAG_FILTER):
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, p, GL.GL_NEAREST)
        for p in (GL.GL_TEXTURE_WRAP_S, GL.GL_TEXTURE_WRAP_T, GL.GL_TEXTURE_WRAP_R):
            GL.glTexParameteri(GL.GL_TEXTURE_CUBE_MAP, p, GL.GL_CLAMP_TO_EDGE)
        self.fbo = GL.glGenFramebuffers(1)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT,
                                  GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X, self.cube, 0)
        GL.glDrawBuffer(GL.GL_NONE)                       # depth only, no colour
        GL.glReadBuffer(GL.GL_NONE)
        if GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER) != GL.GL_FRAMEBUFFER_COMPLETE:
            raise RuntimeError("shadow framebuffer is not complete")
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        self.active = False

    # each cube face: (looking direction, "up" direction)  - the standard cube map layout
    FACES = (((1, 0, 0), (0, -1, 0)), ((-1, 0, 0), (0, -1, 0)), ((0, 1, 0), (0, 0, 1)),
             ((0, -1, 0), (0, 0, -1)), ((0, 0, 1), (0, -1, 0)), ((0, 0, -1), (0, -1, 0)))

    @staticmethod
    def _in_face(v, axis, sign, r):
        """Can a sphere at v (relative to the light) with radius r be seen by this face?
        A 90-degree face sees the points where |other coordinate| <= forward distance."""
        fwd = v[axis] * sign
        if fwd < -r:
            return False
        lim = fwd + r * 1.415
        return abs(v[(axis + 1) % 3]) <= lim and abs(v[(axis + 2) % 3]) <= lim

    def render(self, pos, casters, textures, time):
        """casters: (mesh, model, texture, alpha_cutoff, sway, uv_scale, centre, radius) tuples."""
        GL.glActiveTexture(GL.GL_TEXTURE0 + SHADOW_UNIT)     # it must not be bound while we draw into it
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.fbo)
        GL.glViewport(0, 0, self.size, self.size)
        GL.glEnable(GL.GL_DEPTH_TEST)
        sh = self.shader
        sh.use()
        sh.set_vec3("lightPos", pos)
        sh.set_float("farPlane", self.far)
        sh.set_float("time", time)
        sh.set_int("diffuseTex", 0)
        GL.glActiveTexture(GL.GL_TEXTURE0)
        proj = glm.perspective(glm.radians(90.0), 1.0, 0.05, self.far)
        rel = [c[6] - pos for c in casters]
        for face, (d, u) in enumerate(self.FACES):
            GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT,
                                      GL.GL_TEXTURE_CUBE_MAP_POSITIVE_X + face, self.cube, 0)
            GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
            sh.set_mat4("faceMatrix", proj * glm.lookAt(pos, pos + glm.vec3(*d), glm.vec3(*u)))
            axis = face // 2
            sign = 1.0 if face % 2 == 0 else -1.0
            for (mesh, model, tex, cutoff, sway, uv, _c, r), v in zip(casters, rel):
                if not self._in_face(v, axis, sign, r):
                    continue
                sh.set_mat4("model", model)
                sh.set_float("alphaCutoff", cutoff)
                sh.set_float("sway", sway)
                sh.set_vec2("uvScale", uv)
                if cutoff > 0.0:                           # only cut-out textures need sampling
                    GL.glBindTexture(GL.GL_TEXTURE_2D, textures[tex] if isinstance(tex, str) else tex)
                mesh.draw()
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, 0)
        self.active = True

    def bind(self):
        GL.glActiveTexture(GL.GL_TEXTURE0 + SHADOW_UNIT)
        GL.glBindTexture(GL.GL_TEXTURE_CUBE_MAP, self.cube)
        GL.glActiveTexture(GL.GL_TEXTURE0)
