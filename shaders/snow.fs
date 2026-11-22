#version 330 core
in float vDist;
in vec3 vWorld;
in float vSize;
out vec4 FragColor;

uniform vec3 fogColor;
uniform float fogDensity;
uniform vec3 ambient;
uniform vec3 lanternPos;
uniform float lanternOn;

void main()
{
    // gl_PointCoord: where in the little square this pixel is (0..1) -> a soft round dot
    float d = length(gl_PointCoord - 0.5);
    float a = smoothstep(0.5, 0.12, d);
    if (a <= 0.01) discard;
    // tiny flakes (less than a pixel) fade out instead of flickering
    a *= clamp(vSize, 0.25, 1.0);
    // flakes near the lantern catch its warm light
    float l = length(vWorld - lanternPos);
    float glow = lanternOn * pow(clamp(1.0 - l / 7.0, 0.0, 1.0), 2.0);
    vec3 col = ambient * 2.4 + vec3(1.5, 1.0, 0.5) * glow * 1.6;
    float fog = exp(-pow(vDist * fogDensity * 0.85, 2.0));
    if (vDist < 0.5) a *= vDist / 0.5;                    // never a big blob right in front of the lens
    FragColor = vec4(mix(fogColor, col, fog), a * fog * 0.85);
}
