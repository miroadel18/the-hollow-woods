#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;

out vec2 TexCoord;
out vec3 Direction;
out vec3 WorldPos;

uniform mat4 view;           // with the translation removed: the sky never gets closer
uniform mat4 projection;
uniform vec3 cameraPos;

void main()
{
    TexCoord = aTexCoord;
    Direction = aPos;
    WorldPos = cameraPos + normalize(aPos) * 60.0;   // a point "far away" for the beam
    vec4 pos = projection * view * vec4(aPos, 1.0);
    gl_Position = pos.xyww;                            // depth = 1.0: behind everything
}
