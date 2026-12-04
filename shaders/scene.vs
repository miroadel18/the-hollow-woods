#version 330 core
layout (location = 0) in vec3 aPos;
layout (location = 1) in vec3 aNormal;
layout (location = 2) in vec2 aTexCoord;
layout (location = 3) in vec4 aTangent;   // only imported models have it (xyz + handedness)

out vec3 FragPos;        // position in WORLD space (for lighting)
out vec3 Normal;
out vec2 TexCoord;
out vec4 Tangent;        // world-space tangent, for NORMAL MAPPING

uniform mat4 model;
uniform mat3 normalMatrix;      // transpose(inverse(model)), computed once on the CPU
uniform mat4 view;
uniform mat4 projection;
uniform vec2 uvScale;
uniform vec2 uvOffset;          // scrolled over time for the water
uniform float sway;             // wind: grass and bushes move, more at the top
uniform float time;
// CLOTH WAVES on a solid (imported) model: the lower a vertex is, the more it ripples in
// the wind and trails behind when moving.  In MODEL space, before the model matrix.
uniform float flow;             // ripple size (0 = off)
uniform float flowTop;          // model height above which nothing moves (head, shoulders)
uniform vec3 flowTrail;         // how far the hem is pulled (backwards when moving)

void main()
{
    vec3 p = aPos;
    if (flow > 0.0) {
        float w = clamp(1.0 - p.y / flowTop, 0.0, 1.0);
        w = w * w;                                        // the hem moves most
        float a = sin(time * 2.3 + p.y * 4.0 + p.x * 6.0) + 0.6 * sin(time * 3.7 + p.z * 7.0 + p.y * 2.0);
        float b = sin(time * 1.9 + p.y * 3.0 + p.z * 5.0) + 0.5 * sin(time * 4.3 + p.x * 8.0);
        p.x += a * flow * w;
        p.z += b * flow * w;
        p.y += 0.35 * sin(time * 2.9 + p.x * 5.0 + p.z * 5.0) * flow * w;
        p += flowTrail * w;
    }
    vec4 world = model * vec4(p, 1.0);
    if (sway > 0.0) {
        float w = sin(time * 1.7 + world.x * 0.35 + world.z * 0.25) + 0.4 * sin(time * 3.1 + world.x);
        world.x += w * sway * aTexCoord.y;               // texture v = 0 at the root, 1 at the top
        world.z += w * sway * 0.6 * aTexCoord.y;
    }
    FragPos = world.xyz;
    Normal = normalMatrix * aNormal;
    Tangent = vec4(mat3(model) * aTangent.xyz, aTangent.w);
    TexCoord = aTexCoord * uvScale + uvOffset;
    gl_Position = projection * view * world;
}
