"""glutils.py - window, Shader class and texture loading.

Same API as the course's glutils.py (create_window, Shader, load_texture),
with a few additions this game needs:
    * Shader understands  #include "file"  so shaders can share code
    * extra uniform setters (vec2, vec4, mat3)
    * create_window can start hidden (used by the self-test)

Requires:  pip install PyOpenGL glfw PyGLM numpy pillow
"""
import os

import glfw
import glm
import numpy as np
from OpenGL import GL
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
RESOURCES = os.path.join(HERE, "resources")
SHADERS = os.path.join(HERE, "shaders")


# ===========================================================================
# window  (course lab 02)
# ===========================================================================
def create_window(width=1280, height=720, title="The Hollow Woods", visible=True):
    """Initialise GLFW and open a window with an OpenGL 3.3 core context."""
    if not glfw.init():
        raise RuntimeError("Failed to initialise GLFW")
    glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
    glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
    glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
    glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)      # needed on macOS
    glfw.window_hint(glfw.VISIBLE, glfw.TRUE if visible else glfw.FALSE)
    window = glfw.create_window(width, height, title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("Failed to create the GLFW window")
    glfw.make_context_current(window)
    glfw.swap_interval(1)                                   # vsync
    return window


# ===========================================================================
# Shader class  (course lab 04)  +  #include support
# ===========================================================================
class Shader:
    """Reads a vertex + fragment shader from shaders/, compiles and links them."""

    def __init__(self, vertex_name, fragment_name, geometry_name=None):
        stages = [(vertex_name, GL.GL_VERTEX_SHADER), (fragment_name, GL.GL_FRAGMENT_SHADER)]
        if geometry_name:                    # optional GEOMETRY shader (runs between the two)
            stages.append((geometry_name, GL.GL_GEOMETRY_SHADER))
        compiled = [self._compile(self._read(name), kind, name) for name, kind in stages]

        self.ID = GL.glCreateProgram()
        for sh in compiled:
            GL.glAttachShader(self.ID, sh)
        GL.glLinkProgram(self.ID)
        if not GL.glGetProgramiv(self.ID, GL.GL_LINK_STATUS):
            raise RuntimeError("Shader link error:\n" + GL.glGetProgramInfoLog(self.ID).decode())
        for sh in compiled:
            GL.glDeleteShader(sh)
        self._locations = {}
        self._values = {}          # last value sent for each uniform (skip repeats: Python GL calls are slow)

    @staticmethod
    def _read(name):
        """Read a shader file and paste in any  #include "other.glsl"  lines."""
        with open(os.path.join(SHADERS, name)) as f:
            lines = f.read().splitlines()
        out = []
        for line in lines:
            if line.strip().startswith("#include"):
                inc = line.split('"')[1]
                with open(os.path.join(SHADERS, inc)) as f:
                    out.append(f.read())
            else:
                out.append(line)
        return "\n".join(out)

    @staticmethod
    def _compile(source, kind, name):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            raise RuntimeError(f"Shader compile error in {name}:\n" +
                               GL.glGetShaderInfoLog(shader).decode())
        return shader

    def use(self):
        GL.glUseProgram(self.ID)

    # --- uniform setters (locations are cached: looking them up is slow) ---
    def _loc(self, name):
        loc = self._locations.get(name)
        if loc is None:
            loc = GL.glGetUniformLocation(self.ID, name)
            self._locations[name] = loc
        return loc

    def set_bool(self, name, value):
        GL.glUniform1i(self._loc(name), int(value))

    def _changed(self, name, value):
        if self._values.get(name) == value:
            return False
        self._values[name] = value
        return True

    def set_int(self, name, value):
        value = int(value)
        if self._changed(name, value):
            GL.glUniform1i(self._loc(name), value)

    def set_float(self, name, value):
        value = float(value)
        if self._changed(name, value):
            GL.glUniform1f(self._loc(name), value)

    def set_vec2(self, name, x, y=None):
        if y is None:
            x, y = x[0], x[1]
        v = (float(x), float(y))
        if self._changed(name, v):
            GL.glUniform2f(self._loc(name), *v)

    def set_vec3(self, name, x, y=None, z=None):
        if y is None:                        # a glm.vec3 or a tuple was passed
            x, y, z = x[0], x[1], x[2]
        v = (float(x), float(y), float(z))
        if self._changed(name, v):
            GL.glUniform3f(self._loc(name), *v)

    def set_vec4(self, name, v):
        GL.glUniform4f(self._loc(name), float(v[0]), float(v[1]), float(v[2]), float(v[3]))

    def set_mat3(self, name, matrix):
        GL.glUniformMatrix3fv(self._loc(name), 1, GL.GL_FALSE, glm.value_ptr(matrix))

    def set_mat4(self, name, matrix):
        GL.glUniformMatrix4fv(self._loc(name), 1, GL.GL_FALSE, glm.value_ptr(matrix))


# ===========================================================================
# textures  (course lab 05)
# ===========================================================================
def texture_from_image(image, flip=True, repeat=True, mipmaps=True):
    """Upload a PIL image into a new OpenGL texture and return its id."""
    if flip:                                 # OpenGL expects y = 0 at the BOTTOM
        image = image.transpose(Image.FLIP_TOP_BOTTOM)
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    data = np.array(image, dtype=np.uint8)

    texture = GL.glGenTextures(1)
    GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
    wrap = GL.GL_REPEAT if repeat else GL.GL_CLAMP_TO_EDGE
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, wrap)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, wrap)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER,
                       GL.GL_LINEAR_MIPMAP_LINEAR if mipmaps else GL.GL_LINEAR)
    GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_LINEAR)
    GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
    GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA, image.width, image.height, 0,
                    GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, data)
    if mipmaps:
        GL.glGenerateMipmap(GL.GL_TEXTURE_2D)
    return texture


def load_texture(path, **kwargs):
    """Load an image file into a new OpenGL texture and return its id."""
    return texture_from_image(Image.open(path), **kwargs)


def bind_texture(texture, unit=0):
    GL.glActiveTexture(GL.GL_TEXTURE0 + unit)
    GL.glBindTexture(GL.GL_TEXTURE_2D, texture)
