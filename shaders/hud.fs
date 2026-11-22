#version 330 core
in vec2 TexCoord;
out vec4 FragColor;

uniform sampler2D hudTex;
uniform vec4 color;         // multiplies the texture (white texture = plain colour)

void main()
{
    FragColor = texture(hudTex, TexCoord) * color;
}
