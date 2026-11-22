#version 330 core
// FALLING SNOW: every flake is a point whose position is computed from time.
layout (location = 0) in vec4 aSeed;      // xyz: place in the box (0..1), w: random "personality"

uniform mat4 view;
uniform mat4 projection;
uniform vec3 cameraPos;
uniform float time;
uniform float pixelScale;                 // screen pixels per metre at distance 1

out float vDist;
out vec3 vWorld;
out float vSize;

const vec3 BOX = vec3(44.0, 22.0, 44.0);   // the snow box that travels with the camera
const vec2 WIND = vec2(0.55, 0.25);        // metres per second

void main()
{
    float speed = 0.9 + 0.7 * aSeed.w;                    // big flakes fall faster
    vec3 p = aSeed.xyz * BOX;
    p.y -= time * speed;
    p.xz += WIND * time;
    // a gentle swirl, different for every flake
    p.x += 0.45 * sin(time * (0.8 + aSeed.w) + aSeed.w * 40.0);
    p.z += 0.45 * cos(time * (0.7 + aSeed.w * 0.6) + aSeed.y * 30.0);
    // WRAP into the box around the camera (mod): flakes that leave at the bottom come back at the top
    vec3 origin = cameraPos - vec3(BOX.x * 0.5, 7.0, BOX.z * 0.5);
    vec3 world = origin + mod(p - origin, BOX);

    vec4 eye = view * vec4(world, 1.0);
    vDist = -eye.z;
    vWorld = world;
    float sizeMetres = 0.035 + 0.04 * aSeed.w;
    vSize = sizeMetres * pixelScale / max(vDist, 0.3);
    gl_PointSize = clamp(vSize, 1.0, 24.0);
    gl_Position = projection * eye;
}
