#version 450 core

// Blinn-Phong lighting, evaluated per fragment (lecture 4, slides 18-29):
//
//   C = Ia * Ka  +  sum over lights of  I * ( cos(theta) * Kd + Ks * cos(phi)^alpha )
//
//   Kd = albedo (optionally multiplied by the per-vertex colour)
//   Ks = specular colour,  alpha = shininess
//   cos(theta) = N . L,    cos(phi) = N . H,    H = normalize(L + V)
//
// Point and spot lights additionally fall off with the inverse of the squared
// distance, spot lights also with the angle to the axis of the cone.

layout(location = 0) in vec3 in_world_position;
layout(location = 1) in vec3 in_world_normal;
layout(location = 2) in vec3 in_color;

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
	vec3 albedo;
	float vertex_color_strength;
	vec3 specular;
	float shininess;
} model_uniforms;

// Light that arrives from the unit direction L (surface -> light) carrying `radiance`.
vec3 blinnPhong(vec3 L, vec3 V, vec3 N, vec3 radiance, vec3 kd) {
	float n_dot_l = max(dot(N, L), 0.0);
	if (n_dot_l <= 0.0) {
		return vec3(0.0);
	}

	vec3 H = normalize(L + V);
	float n_dot_h = max(dot(N, H), 0.0);

	vec3 diffuse = kd * n_dot_l;
	vec3 specular = model_uniforms.specular * pow(n_dot_h, model_uniforms.shininess);

	return radiance * (diffuse + specular);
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

	// Colour of the diffuse reflection and of the ambient one: the albedo,
	// optionally modulated by the procedural per-vertex colour (lab 1).
	vec3 kd = model_uniforms.albedo * mix(vec3(1.0), in_color, model_uniforms.vertex_color_strength);

	// Ambient: light that comes from everywhere, no direction, no falloff.
	vec3 color = scene_uniforms.ambient_light * kd;

	// Directional light: all rays are parallel, no falloff.
	vec3 L_directional = -normalize(scene_uniforms.directional_light_direction);
	color += blinnPhong(L_directional, V, N, scene_uniforms.directional_light_color, kd);

	// Point lights.
	for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
		PointLight light = point_lights[i];

		vec3 to_light = light.position - in_world_position;
		float distance_squared = dot(to_light, to_light);
		vec3 L = to_light * inversesqrt(max(distance_squared, 1.0e-8));

		vec3 radiance = light.color * light.intensity * inverseSquare(distance_squared);
		color += blinnPhong(L, V, N, radiance, kd);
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
		color += blinnPhong(L, V, N, radiance, kd);
	}

	out_color = vec4(color, 1.0);
}
