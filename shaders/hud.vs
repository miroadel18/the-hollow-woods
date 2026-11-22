#version 330 core
// 2D screen drawing (HUD, menus, text). Positions are in PIXELS and an
// ORTHOGRAPHIC projection maps them to the screen (like gluOrtho2D in lab 01).
layout (location = 0) in vec2 aPos;
layout (location = 1) in vec2 aTexCoord;

out vec2 TexCoord;

uniform mat4 projection;
uniform vec4 rect;          // x, y, width, height in pixels
uniform vec4 uvRect;        // which part of the texture to show

void main()
{
    vec2 p = rect.xy + aPos * rect.zw;
    TexCoord = uvRect.xy + aTexCoord * uvRect.zw;
    gl_Position = projection * vec4(p, 0.0, 1.0);
}
