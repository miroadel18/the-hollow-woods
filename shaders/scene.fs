#version 330 core
in vec3 FragPos;
in vec3 Normal;
in vec2 TexCoord;
in vec4 Tangent;
out vec4 FragColor;

#include "lighting.glsl"

uniform sampler2D diffuseTex;
uniform vec3 tint;              // multiplies the texture colour
uniform vec3 emission;          // glow that ignores the lights (keys, lanterns, eyes)
uniform float alpha;            // < 1 = see-through (BLENDING must be on)
uniform float alphaCutoff;      // > 0 = ALPHA TEST: pixels with texture alpha below it are thrown away
uniform float specStrength;
uniform float shininess;
uniform int unlit;              // 1 = minimap: plain texture colour, no lights, no fog
uniform int occluderFade;       // 1 = things between the camera and the player turn see-through
uniform vec3 focusPos;          // the player's chest
uniform float unlitBrightness;

// imported models (models.py):
uniform int useNormalMap;       // 1 = bend the normal with normalTex (NORMAL MAPPING)
uniform sampler2D normalTex;    // the small bumps of the surface, stored as directions
uniform int glossInAlpha;       // 1 = diffuseTex.a says how shiny each pixel is
uniform vec3 rimColor;          // RIM LIGHT (the ghosts): edges seen side-on glow in this colour

// terrain "splatting": three textures mixed by a mask texture painted over the map
uniform int terrain;
uniform sampler2D mudTex;       // the path
uniform sampler2D snowTex;
uniform sampler2D maskTex;      // r = path, g = snow, b = puddles
uniform vec4 maskRect;          // world x, z of the mask's corner and its width, depth

// 4x4 ORDERED dither (Bayer matrix): a regular fine pattern for "see-through"
// without blending - much calmer than random noise
float bayer(vec2 p)
{
    int x = int(mod(p.x, 4.0));
    int y = int(mod(p.y, 4.0));
    int i = x + y * 4;
    float m[16] = float[16](0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0,
                            3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    return (m[i] + 0.5) / 16.0;
}

void main()
{
    vec4 texel = texture(diffuseTex, TexCoord);
    if (alphaCutoff > 0.0 && texel.a < alphaCutoff)
        discard;                                    // needles, leaves and grass blades
    vec3 base = texel.rgb * tint;
    float spec = specStrength;
    float shine = shininess;
    if (glossInAlpha == 1) {                        // smooth stone shines, rough moss does not
        spec *= texel.a * 2.0;
        shine = mix(8.0, 64.0, texel.a);
    }

    if (terrain == 1) {
        vec3 m = texture(maskTex, (FragPos.xz - maskRect.xy) / maskRect.zw).rgb;
        vec3 mud = texture(mudTex, TexCoord * 1.3).rgb;
        vec3 snow = texture(snowTex, TexCoord * 0.7).rgb;
        base = mix(base, mud, m.r);
        base = mix(base, snow, m.g * (1.0 - m.r * 0.7));
        base *= 1.0 - 0.45 * m.b;                   // puddles are darker...
        spec = mix(spec, 0.9, max(m.b, m.r * 0.25)); // ...and shiny (they reflect the sky)
        shine = mix(shine, 90.0, m.b);
    }

    if (unlit == 1) {
        FragColor = vec4(base * unlitBrightness + emission, alpha);
        return;
    }

    // anything very close to the camera (a branch, a trunk) dissolves in a dither
    // pattern so it never blocks the view of the player
    float camDist = length(FragPos - viewPos);
    if (camDist < 1.6 && FragPos.y > viewPos.y - 1.0 && bayer(gl_FragCoord.xy) > (camDist - 0.4) / 1.2)
        discard;

    // see-through "tunnel" from the camera to the player: a tree trunk or branch in
    // the way is dithered away, so the camera never has to jump forward
    if (occluderFade == 1) {
        vec3 seg = focusPos - viewPos;
        float len = length(seg);
        vec3 dir = seg / len;
        float t = dot(FragPos - viewPos, dir);
        if (t > 0.0 && t < len - 0.7) {
            float d = length(FragPos - (viewPos + dir * t));
            float keep = max(smoothstep(0.35, 1.0, d), 0.3);
            if (d < 1.0 && bayer(gl_FragCoord.xy) > keep)
                discard;
        }
    }

    vec3 normal = normalize(Normal);
    if (!gl_FrontFacing && alphaCutoff <= 0.0) normal = -normal;   // thin shapes: light both sides
                                                    // (foliage keeps its "dome" normals)
    if (useNormalMap == 1) {
        // TBN matrix: tangent, bitangent and normal = the surface's own little
        // coordinate system.  The normal map's colour is a direction in it.
        vec3 T = normalize(Tangent.xyz - normal * dot(normal, Tangent.xyz));
        vec3 B = cross(normal, T) * Tangent.w;
        vec3 n = texture(normalTex, TexCoord).rgb * 2.0 - 1.0;
        normal = normalize(mat3(T, B, normal) * n);
    }

    vec3 color = computeLighting(FragPos, normal, base, spec, shine) + emission;
    // rim (fresnel-like) glow: 0 where the surface faces the camera, 1 at the silhouette
    float rim = 1.0 - abs(dot(normal, normalize(viewPos - FragPos)));
    color += rimColor * pow(rim, 2.5);
    color = applyFog(color, FragPos);
    FragColor = vec4(color, (alphaCutoff > 0.0 || glossInAlpha == 1 ? 1.0 : texel.a) * alpha);
}
