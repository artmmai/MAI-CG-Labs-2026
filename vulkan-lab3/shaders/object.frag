#version 450 core

// Blinn-Phong lighting (lab 2) whose material comes from textures (lab 3):
//
//   C = Ia * Kd  +  sum over lights of  I * ( cos(theta) * Kd + Ks * cos(phi)^alpha )  +  E
//
//   Kd = albedo texture * tint           (colour of the diffuse reflection and of the ambient light)
//   Ks = specular texture * specular tint (where the surface shines and with which colour)
//   E  = emissive texture * strength      (added AFTER the lighting: it does not depend on any light)

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec4 out_color;

struct PointLight {
	vec3 position;
	float intensity;
	vec3 color;
	float padding;
};

struct SpotLight {
	vec3 position;
	float intensity;
	vec3 color;
	float inner_cos; // cosine of the inner angle: full brightness inside
	vec3 direction;  // unit vector, the way the light points
	float outer_cos; // cosine of the outer angle: darkness outside
};

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	vec3 camera_position;
	uint point_light_count;
	vec3 directional_light_direction; // direction the light TRAVELS in
	uint spot_light_count;
	vec3 directional_light_color;     // colour * intensity
	vec3 ambient_light;
} scene_uniforms;

// Arrays of unspecified length: the real size is the size of the bound
// VkBuffer, the number of lights in use comes from scene_uniforms.
layout(std430, set = 0, binding = 1) readonly buffer PointLights {
	PointLight point_lights[];
};

layout(std430, set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight spot_lights[];
};

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular;
	vec4 texture_params;
} model_uniforms;

// set = 2: the material, one descriptor set for each of the materials.
// Every binding is a "combined image sampler": a texture together with a sampler.
layout(set = 2, binding = 0) uniform sampler2D albedo_texture;
layout(set = 2, binding = 1) uniform sampler2D specular_texture;
layout(set = 2, binding = 2) uniform sampler2D emissive_texture;

// Non-trivial sampling is switched on by push constants: a few bytes that are
// written right into the command buffer for every draw call, no buffer needed.
layout(push_constant) uniform SamplingParameters {
	uint flags;
	float time;            // seconds of the animation clock
	float wave_amplitude;  // in texture coordinates
	float wave_frequency;
	float blur_radius;     // in texture coordinates
	float anaglyph_shift;  // in texture coordinates
	float tint_strength;   // 0..1
	float padding;
} sampling;

const uint SAMPLING_WAVES    = 1u; // texture coordinates are distorted by moving waves
const uint SAMPLING_ANAGLYPH = 2u; // red and cyan channels are taken from two shifted copies
const uint SAMPLING_BLUR     = 4u; // average of several noisy samples around the point
const uint SAMPLING_TINT     = 8u; // the colour is multiplied by a colour that changes in time

const int BLUR_TAPS = 16;

float hash12(vec2 p) {
	return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

// One sample of the albedo, or the average of BLUR_TAPS samples of the SAME image
// taken at points scattered over a small disk around `uv`.
//
// textureGrad is used with the derivatives of the undisturbed coordinates: the
// GPU normally takes them from the neighbouring pixels of the 2x2 quad, but here the
// random offsets of the neighbours are different and would be taken for a huge
// footprint of the pixel in the texture, so a far too blurry mip level would be chosen.
vec3 sampleAlbedo(vec2 uv, vec2 ddx, vec2 ddy) {
	if ((sampling.flags & SAMPLING_BLUR) == 0u) {
		return textureGrad(albedo_texture, uv, ddx, ddy).rgb;
	}

	// A different rotation of the pattern for every pixel and every moment of time:
	// this turns the banding of a few taps into noise.
	float angle0 = 6.2831853 * hash12(gl_FragCoord.xy + fract(sampling.time * 0.1) * 100.0);
	float radius = sampling.blur_radius * (0.6 + 0.4 * sin(sampling.time * 1.5));

	vec3 sum = vec3(0.0);
	for (int i = 0; i < BLUR_TAPS; ++i) {
		// Vogel disk: points on a spiral with the golden angle between them
		// cover a disk evenly.
		float r = radius * sqrt((float(i) + 0.5) / float(BLUR_TAPS));
		float a = angle0 + float(i) * 2.3999632;
		sum += textureGrad(albedo_texture, uv + r * vec2(cos(a), sin(a)), ddx, ddy).rgb;
	}

	return sum / float(BLUR_TAPS);
}

vec3 sampleAlbedoWithEffects(vec2 uv) {
	// The usual case: one sample. flags is the same for the whole draw call,
	// so this branch is taken by all the pixels together.
	if (sampling.flags == 0u) {
		return texture(albedo_texture, uv).rgb;
	}

	vec2 p = uv;

	if ((sampling.flags & SAMPLING_WAVES) != 0u) {
		// Two sine waves, which run in time, move the point along both axes.
		p += sampling.wave_amplitude * vec2(
			sin(sampling.wave_frequency * uv.y + 2.0 * sampling.time),
			sin(sampling.wave_frequency * uv.x + 1.5 * sampling.time));
	}

	// Footprint of the pixel in the texture (derivatives need all four pixels of the quad,
	// they are computed outside of any non-uniform branch).
	vec2 ddx = dFdx(p);
	vec2 ddy = dFdy(p);

	vec3 color;
	if ((sampling.flags & SAMPLING_ANAGLYPH) != 0u) {
		// The same image is sampled twice with opposite shifts along U, which breathe in
		// time. The left copy gives the red channel, the right copy gives green and blue:
		// with red-cyan glasses this is a stereo pair.
		vec2 shift = vec2(sampling.anaglyph_shift * (0.6 + 0.4 * sin(sampling.time)), 0.0);
		vec3 left = sampleAlbedo(p + shift, ddx, ddy);
		vec3 right = sampleAlbedo(p - shift, ddx, ddy);
		color = vec3(left.r, right.g, right.b);
	} else {
		color = sampleAlbedo(p, ddx, ddy);
	}

	if ((sampling.flags & SAMPLING_TINT) != 0u) {
		// Modulation: the colour of the image is multiplied by a colour which goes round the
		// colour wheel (three cosines shifted by a third of a period).
		vec3 palette = 0.5 + 0.5 * cos(sampling.time + vec3(0.0, 2.0944, 4.1888));
		color *= mix(vec3(1.0), palette, sampling.tint_strength);
	}

	return color;
}

// Light that arrives from the unit direction L (surface -> light) carrying `radiance`.
vec3 blinnPhong(vec3 L, vec3 V, vec3 N, vec3 radiance, vec3 kd, vec3 ks, float shininess) {
	float n_dot_l = max(dot(N, L), 0.0);
	if (n_dot_l <= 0.0) {
		return vec3(0.0);
	}

	vec3 H = normalize(L + V);
	float n_dot_h = max(dot(N, H), 0.0);

	vec3 diffuse = kd * n_dot_l;
	vec3 highlight = ks * pow(n_dot_h, shininess);

	return radiance * (diffuse + highlight);
}

// Inverse square law: doubling the distance gives a quarter of the light.
// The distance is clamped, so that the light does not blow up (1/0) when a
// surface touches the light source.
float inverseSquare(float distance_squared) {
	return 1.0 / max(distance_squared, 0.01);
}

void main() {
	vec3 N = normalize(in_world_normal);
	vec3 V = normalize(scene_uniforms.camera_position - in_world_position);

	// uv scale makes the picture repeat over big surfaces (the sampler's address mode
	// decides what happens outside of [0, 1]).
	vec2 uv = in_uv * model_uniforms.texture_params.xy;

	// The albedo texture replaces the colour of the vertices / the solid colour of lab 1 and 2.
	vec3 kd = sampleAlbedoWithEffects(uv) * model_uniforms.albedo.rgb;

	// A black texel of the specular map means: no highlight here.
	vec3 ks = texture(specular_texture, uv).rgb * model_uniforms.specular.rgb;
	float shininess = model_uniforms.specular.w;

	// Ambient: light that comes from everywhere, no direction, no falloff.
	vec3 color = scene_uniforms.ambient_light * kd;

	// Directional light: all rays are parallel, no falloff.
	vec3 L_directional = -normalize(scene_uniforms.directional_light_direction);
	color += blinnPhong(L_directional, V, N, scene_uniforms.directional_light_color, kd, ks, shininess);

	// Point lights.
	for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
		PointLight light = point_lights[i];

		vec3 to_light = light.position - in_world_position;
		float distance_squared = dot(to_light, to_light);
		vec3 L = to_light * inversesqrt(max(distance_squared, 1.0e-8));

		vec3 radiance = light.color * light.intensity * inverseSquare(distance_squared);
		color += blinnPhong(L, V, N, radiance, kd, ks, shininess);
	}

	// Spot lights: a point light which only shines inside a cone.
	for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
		SpotLight light = spot_lights[i];

		vec3 to_light = light.position - in_world_position;
		float distance_squared = dot(to_light, to_light);
		vec3 L = to_light * inversesqrt(max(distance_squared, 1.0e-8));

		// Cosine of the angle between the axis of the light and the ray that
		// goes from the light to this fragment (that is -L).
		float cos_angle = dot(-L, light.direction);

		// 1 inside the inner cone, 0 outside the outer cone and a smooth
		// transition in between. If both angles are equal the edge is hard.
		float t = clamp((cos_angle - light.outer_cos) / max(light.inner_cos - light.outer_cos, 1.0e-4),
		                0.0, 1.0);
		float cone = t * t * (3.0 - 2.0 * t);

		vec3 radiance = light.color * light.intensity * inverseSquare(distance_squared) * cone;
		color += blinnPhong(L, V, N, radiance, kd, ks, shininess);
	}

	// Emissive: the surface glows in the dark. It is added to the already lit colour,
	// so it skips the Blinn-Phong computation (no N.L, no distance, no shadowing).
	color += texture(emissive_texture, uv).rgb * model_uniforms.texture_params.z;

	out_color = vec4(color, 1.0);
}
