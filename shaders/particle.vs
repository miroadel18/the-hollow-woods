#version 330 core
// Particles are "billboards": small squares that always face the camera.
// The CPU already placed the 4 corners of every square, so here we only project.
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec4 aColor;
layout (location = 2) in vec2 aTexCoord;

out vec4 Color;
out vec2 TexCoord;
out vec3 FragPos;

uniform mat4 view;
uniform mat4 projection;

void main()
{
    Color = aColor;
    TexCoord = aTexCoord;
    FragPos = aPos;
    gl_Position = projection * view * vec4(aPos, 1.0);
}
