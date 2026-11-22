#version 330 core
in vec2 TexCoord;
in vec3 Direction;
in vec3 WorldPos;
out vec4 FragColor;

#include "lighting.glsl"

uniform sampler2D skyTex;
uniform float skyVisibility;     // thick fog levels hide the stars more

void main()
{
    vec3 sky = texture(skyTex, TexCoord).rgb;
    float height = normalize(Direction).y;
    // near the horizon the sky disappears into the fog
    float f = smoothstep(0.0, 0.55, height) * skyVisibility;
    vec3 color = mix(fogColor, sky, f) + beamInFog(WorldPos);
    FragColor = vec4(color, 1.0);
}
