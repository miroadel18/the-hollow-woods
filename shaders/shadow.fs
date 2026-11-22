#version 330 core
// SHADOW PASS: store the DISTANCE from the lantern (0..1 of its range) as depth.
in vec3 FragPos;
in vec2 TexCoord;

uniform vec3 lightPos;
uniform float farPlane;
uniform sampler2D diffuseTex;
uniform float alphaCutoff;

void main()
{
    if (alphaCutoff > 0.0 && texture(diffuseTex, TexCoord).a < alphaCutoff)
        discard;                         // needles and grass blades cast lacy shadows
    gl_FragDepth = length(FragPos - lightPos) / farPlane;
}
