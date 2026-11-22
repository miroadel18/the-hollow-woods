#version 330 core
// BLOOM, step 1: DOWNSAMPLE.  Each pass halves the image and blurs it a little
// (13 samples in a cross pattern, like modern game engines).  The very first
// pass also keeps only the BRIGHT parts (flames, lanterns, glowing eyes).
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D srcTex;
uniform vec2 texel;            // 1 / size of the source image
uniform int firstPass;
uniform float threshold;       // brightness where glow starts
uniform float knee;            // soft start instead of a hard cut

vec3 bright(vec3 c)
{
    float br = max(c.r, max(c.g, c.b));
    float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee + 1e-4);
    return c * max(soft, br - threshold) / max(br, 1e-4);
}

// "Karis average": weight each group by 1/(1+brightness) so one tiny very bright
// pixel cannot make the glow flicker as it moves
float karis(vec3 c) { return 1.0 / (1.0 + max(c.r, max(c.g, c.b))); }

vec3 s(vec2 o) { return texture(srcTex, TexCoord + o * texel).rgb; }

void main()
{
    vec3 a = s(vec2(-2, 2)), b = s(vec2(0, 2)), c = s(vec2(2, 2));
    vec3 d = s(vec2(-2, 0)), e = s(vec2(0, 0)), f = s(vec2(2, 0));
    vec3 g = s(vec2(-2, -2)), h = s(vec2(0, -2)), i = s(vec2(2, -2));
    vec3 j = s(vec2(-1, 1)), k = s(vec2(1, 1)), l = s(vec2(-1, -1)), m = s(vec2(1, -1));

    vec3 result;
    if (firstPass == 1) {
        vec3 g0 = (a + b + d + e) * 0.25, g1 = (b + c + e + f) * 0.25;
        vec3 g2 = (d + e + g + h) * 0.25, g3 = (e + f + h + i) * 0.25;
        vec3 g4 = (j + k + l + m) * 0.25;
        g0 = bright(g0); g1 = bright(g1); g2 = bright(g2); g3 = bright(g3); g4 = bright(g4);
        float w0 = karis(g0), w1 = karis(g1), w2 = karis(g2), w3 = karis(g3), w4 = karis(g4);
        result = (g0 * w0 * 0.125 + g1 * w1 * 0.125 + g2 * w2 * 0.125 + g3 * w3 * 0.125 + g4 * w4 * 0.5)
               / (w0 * 0.125 + w1 * 0.125 + w2 * 0.125 + w3 * 0.125 + w4 * 0.5);
    } else {
        result = e * 0.125 + (a + c + g + i) * 0.03125 + (b + d + f + h) * 0.0625 + (j + k + l + m) * 0.125;
    }
    FragColor = vec4(max(result, 0.0), 1.0);
}
