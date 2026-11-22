#version 330 core
// SHADOW PASS (step 1 of 2): where is everything, seen from the lantern?
// The cube map is drawn one face at a time; faceMatrix = that face's projection * view.
layout (location = 0) in vec3 aPos;
layout (location = 2) in vec2 aTexCoord;

out vec3 FragPos;
out vec2 TexCoord;

uniform mat4 model;
uniform mat4 faceMatrix;
uniform vec2 uvScale;
uniform float sway;
uniform float time;

void main()
{
    vec4 world = model * vec4(aPos, 1.0);
    if (sway > 0.0) {                       // same wind as scene.vs, so shadows sway with the grass
        float w = sin(time * 1.7 + world.x * 0.35 + world.z * 0.25) + 0.4 * sin(time * 3.1 + world.x);
        world.x += w * sway * aTexCoord.y;
        world.z += w * sway * 0.6 * aTexCoord.y;
    }
    FragPos = world.xyz;
    TexCoord = aTexCoord * uvScale;
    gl_Position = faceMatrix * world;
}
