#version 330 core
// BLOOM, step 2: UPSAMPLE.  Go back up the chain, blurring each smaller image
// (3x3 "tent" filter) and ADDING it onto the next bigger one (additive blending).
// Small images = wide soft glow, big images = tight glow; the sum looks natural.
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D srcTex;
uniform vec2 texel;
uniform float radius;          // how far apart the 9 samples are (in source pixels)

void main()
{
    vec2 r = texel * radius;
    vec3 c = texture(srcTex, TexCoord).rgb * 4.0;
    c += (texture(srcTex, TexCoord + vec2(-r.x, 0)).rgb + texture(srcTex, TexCoord + vec2(r.x, 0)).rgb +
          texture(srcTex, TexCoord + vec2(0, -r.y)).rgb + texture(srcTex, TexCoord + vec2(0, r.y)).rgb) * 2.0;
    c += texture(srcTex, TexCoord + vec2(-r.x, -r.y)).rgb + texture(srcTex, TexCoord + vec2(r.x, -r.y)).rgb +
         texture(srcTex, TexCoord + vec2(-r.x, r.y)).rgb + texture(srcTex, TexCoord + vec2(r.x, r.y)).rgb;
    FragColor = vec4(c / 16.0, 1.0);
}
