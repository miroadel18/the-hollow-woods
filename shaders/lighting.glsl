// lighting.glsl - shared by scene.fs, sky.fs and particle.fs  (pasted in with #include)
//
// Three kinds of light (Phong model: ambient + diffuse + specular):
//   moon        - a DIRECTIONAL light (parallel rays, no position)
//   flashlight  - a SPOTLIGHT (position + direction + cone angles)
//   points[]    - POINT lights (glowing keys, lanterns, the open gate)
// and FOG: the further a fragment is from the camera, the more its colour
// is replaced by the fog colour.

struct DirLight {
    vec3 direction;            // direction the light TRAVELS (from the moon down)
    vec3 color;
};

struct SpotLight {
    vec3 position;
    vec3 direction;
    float cutOff;              // cos(inner angle): full brightness inside
    float outerCutOff;         // cos(outer angle): dark outside, smooth in between
    vec3 color;
    float range;               // light fades to 0 at this distance
    int on;
};

struct PointLight {
    vec3 position;
    vec3 color;
    float radius;
};

#define MAX_POINT_LIGHTS 8

uniform DirLight moon;
uniform SpotLight flashlight;
uniform PointLight points[MAX_POINT_LIGHTS];
uniform int numPoints;
uniform vec3 ambient;          // light from the cloudy sky (hits surfaces facing UP)
uniform vec3 ambientGround;    // light bounced from the ground (hits surfaces facing DOWN)
uniform vec3 viewPos;

uniform vec3 fogColor;
uniform float fogDensity;
uniform float fogScale;        // < 1 for far scenery (castle, mountains) so it shows through the fog
uniform float beamStrength;    // how much the flashlight lights up the fog (0 = off)
uniform float time;

// LANTERN SHADOWS: points[0] is the lantern; its shadow cube map stores, in every
// direction, how far the nearest object is (as a fraction of farPlane)
uniform samplerCube shadowMap;
uniform int lanternShadow;     // 1 = points[0] casts shadows this frame
uniform float shadowFar;

// smooth fall-off: 1 at the light, 0 at "range"
float attenuation(float dist, float range)
{
    float x = clamp(1.0 - (dist * dist) / (range * range), 0.0, 1.0);
    return x * x;
}

// how strongly the spotlight reaches point p (ignoring surface direction)
float spotAmount(vec3 p)
{
    if (flashlight.on == 0) return 0.0;
    vec3 toP = p - flashlight.position;
    float dist = length(toP);
    float theta = dot(toP / dist, normalize(flashlight.direction));
    float epsilon = flashlight.cutOff - flashlight.outerCutOff;
    float cone = clamp((theta - flashlight.outerCutOff) / epsilon, 0.0, 1.0);
    return cone * attenuation(dist, flashlight.range);
}

// 16 directions for PCF (percentage-closer filtering): average several
// lookups around the pixel's direction so the shadow edge is soft
const vec3 PCF_DIRS[16] = vec3[16](
    vec3( 1, 1, 1), vec3( 1,-1, 1), vec3(-1,-1, 1), vec3(-1, 1, 1),
    vec3( 1, 1,-1), vec3( 1,-1,-1), vec3(-1,-1,-1), vec3(-1, 1,-1),
    vec3( 1, 0, 0), vec3(-1, 0, 0), vec3( 0, 1, 0), vec3( 0,-1, 0),
    vec3( 0, 0, 1), vec3( 0, 0,-1), vec3( 0.7, 0.7, 0), vec3(-0.7, 0, 0.7));

// 1 = fully lit by the lantern, 0 = in its shadow
float lanternVisibility(vec3 fragPos, vec3 normal, vec3 lightPos)
{
    vec3 toFrag = fragPos - lightPos;
    float dist = length(toFrag);
    vec3 L = -toFrag / dist;
    // push the lookup point a little off the surface (avoids "shadow acne")
    float slope = 1.0 - max(dot(normal, L), 0.0);
    vec3 p = fragPos + normal * (0.02 + 0.05 * slope) * (0.5 + dist * 0.15);
    vec3 dir = p - lightPos;
    float current = length(dir) - 0.03;
    float radius = 0.015 + 0.012 * dist;     // further from the lantern = softer shadow
    float jitter = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
    float lit = 0.0;
    for (int i = 0; i < 16; i++) {
        vec3 off = PCF_DIRS[(i + int(jitter * 16.0)) & 15] * radius;
        float closest = texture(shadowMap, dir + off).r * shadowFar;
        lit += current <= closest ? 1.0 : 0.0;
    }
    // a little light still reaches shadows (bounced off the ground and trees)
    return mix(0.12, 1.0, lit / 16.0);
}

// BLOB SHADOWS: a big flying thing (the dragon) is described by a few spheres.
// For a fragment, follow the light upwards to each sphere's height: if that point
// is inside the sphere's circle, the fragment is in its shadow.  This lands on
// whatever is below (the trailer, the bridge, the player) - nothing floats.
#define MAX_BLOBS 6
uniform vec4 blobs[MAX_BLOBS];  // xyz = centre, w = radius
uniform int numBlobs;
uniform vec3 blobDir;           // direction the light travels (mostly downwards)

float blobShadow(vec3 p)
{
    float occ = 0.0;
    for (int i = 0; i < numBlobs; i++) {
        vec3 c = blobs[i].xyz;
        float r = blobs[i].w;
        if (c.y <= p.y) continue;
        vec3 q = p - blobDir * ((c.y - p.y) / -blobDir.y);
        occ = max(occ, 1.0 - smoothstep(r * 0.45, r, length(q.xz - c.xz)));
    }
    return occ;
}

vec3 phong(vec3 lightDir, vec3 lightColor, vec3 normal, vec3 viewDir, vec3 base,
           float specStrength, float shininess)
{
    // lightDir points FROM the fragment TO the light
    float diff = max(dot(normal, lightDir), 0.0);
    vec3 halfway = normalize(lightDir + viewDir);           // Blinn-Phong highlight
    float spec = pow(max(dot(normal, halfway), 0.0), shininess);
    return lightColor * (diff * base + spec * specStrength);
}

vec3 computeLighting(vec3 fragPos, vec3 normal, vec3 base, float specStrength, float shininess)
{
    vec3 viewDir = normalize(viewPos - fragPos);
    // "hemisphere" ambient: a mix of sky and ground colour depending on where the normal points
    vec3 amb = mix(ambientGround, ambient, normal.y * 0.5 + 0.5);
    vec3 result = amb * base;

    // moon (directional)
    result += phong(normalize(-moon.direction), moon.color, normal, viewDir, base,
                    specStrength * 0.3, shininess);

    // flashlight (spot)
    float s = spotAmount(fragPos);
    if (s > 0.0) {
        vec3 L = normalize(flashlight.position - fragPos);
        result += s * phong(L, flashlight.color, normal, viewDir, base, specStrength, shininess);
    }

    // point lights
    for (int i = 0; i < numPoints; i++) {
        vec3 toL = points[i].position - fragPos;
        float d = length(toL);
        float a = attenuation(d, points[i].radius);
        if (i == 0 && lanternShadow == 1 && a > 0.0)
            a *= lanternVisibility(fragPos, normal, points[0].position);
        if (a > 0.0)
            result += a * phong(toL / d, points[i].color, normal, viewDir, base,
                                specStrength, shininess);
    }
    if (numBlobs > 0)
        result *= 1.0 - 0.65 * blobShadow(fragPos);
    return result;
}

// cheap random number from a 2D position (for dithering)
float hash(vec2 p)
{
    return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

// "Volumetric" flashlight beam: walk along the view ray in a few steps and
// add up how much spotlight there is in the foggy air at each step.
vec3 beamInFog(vec3 rayEnd)
{
    if (flashlight.on == 0 || beamStrength <= 0.0) return vec3(0.0);
    vec3 ray = rayEnd - viewPos;
    float len = min(length(ray), flashlight.range);
    vec3 dir = normalize(ray);
    const int STEPS = 6;
    float stepLen = len / float(STEPS);
    float jitter = hash(gl_FragCoord.xy + fract(time));    // hides banding
    float total = 0.0;
    for (int i = 0; i < STEPS; i++) {
        vec3 p = viewPos + dir * (float(i) + jitter) * stepLen;
        total += spotAmount(p) * stepLen;
    }
    return flashlight.color * total * beamStrength * fogDensity;
}

vec3 applyFog(vec3 color, vec3 fragPos)
{
    float dist = length(fragPos - viewPos);
    float f = exp(-pow(dist * fogDensity * fogScale, 2.0));  // exponential-squared fog
    return mix(fogColor, color, clamp(f, 0.0, 1.0)) + beamInFog(fragPos);
}
