#version 330 core
in vec4 Color;
in vec2 TexCoord;
in vec3 FragPos;
out vec4 FragColor;

uniform sampler2D particleTex;
uniform vec3 fogColor;
uniform vec3 viewPos;
uniform float fogDensity;

void main()
{
    vec4 t = texture(particleTex, TexCoord);
    float dist = length(FragPos - viewPos);
    float f = clamp(exp(-pow(dist * fogDensity * 0.8, 2.0)), 0.0, 1.0);
    FragColor = vec4(Color.rgb * t.rgb, Color.a * t.a * f);    // far particles fade out
}
