#version 330 core
// POST-PROCESSING: the 3D scene was drawn into a texture (a framebuffer object).
// Here every screen pixel reads that texture and changes the colour:
//   bloom (glow around bright lights), colour grading (less saturation,
//   cold tint, contrast), vignette, film grain.
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D sceneTex;
uniform sampler2D bloomTex;    // the blurred bright parts (postfx.py builds it)
uniform float bloomStrength;
uniform float time;
uniform float saturation;      // 0 = black and white, 1 = original colours
uniform float contrastAmount;
uniform float exposure;
uniform vec3 grade;            // colour tint multiplied at the end
uniform float grain;
uniform float vignette;
uniform vec2 resolution;
uniform float fear;            // 0..1: a Harvester is close (later also: the spirit speaks)

float rand(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }

void main()
{
    // FEAR: the picture WARPS (a slow wave, stronger at the edges) and the colours SPLIT
    // (red and blue are read a little apart: chromatic aberration)
    vec2 uv = TexCoord;
    vec2 fromCentre = uv - 0.5;
    float edge = smoothstep(0.1, 0.7, length(fromCentre));
    uv += fear * edge * 0.012 * vec2(sin(time * 3.1 + uv.y * 14.0), cos(time * 2.7 + uv.x * 12.0));
    vec2 split = fromCentre * fear * edge * 0.018;
    vec3 c = vec3(texture(sceneTex, uv + split).r, texture(sceneTex, uv).g, texture(sceneTex, uv - split).b);
    c += texture(bloomTex, uv).rgb * bloomStrength;           // light "bleeds" into the fog around it
    c *= exposure;

    // filmic curve: bright values roll off softly instead of clipping to white
    c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);

    float lum = dot(c, vec3(0.299, 0.587, 0.114));
    c = mix(vec3(lum), c, saturation * (1.0 - 0.7 * fear));  // desaturate (fear drains the colour)
    c = (c - 0.5) * contrastAmount + 0.5;                    // contrast
    c *= grade;

    vec2 d = TexCoord - 0.5;
    float vig = vignette + fear * 0.6;                       // fear: the dark closes in
    c *= 1.0 - min(vig, 1.0) * smoothstep(0.25 - 0.15 * fear, 0.85 - 0.2 * fear, length(d * vec2(1.25, 1.0)));

    float n = rand(TexCoord * resolution + fract(time) * 91.7) - 0.5;
    c += n * grain;
    FragColor = vec4(clamp(c, 0.0, 1.0), 1.0);
}
