#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec3 out_color;

// set = 0: data shared by the whole scene (lecture 4, slide 31).
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	vec3 camera_position;
	uint point_light_count;
	vec3 directional_light_direction; // direction the light TRAVELS in
	uint spot_light_count;
	vec3 directional_light_color;     // colour * intensity
	vec3 ambient_light;
} scene_uniforms;

// set = 1: data of one model.
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	mat4 normal_matrix; // inverse transpose of the model matrix
	vec3 albedo;
	float vertex_color_strength;
	vec3 specular;
	float shininess;
} model_uniforms;

void main() {
	vec4 world_position = model_uniforms.model * vec4(in_position, 1.0);

	out_world_position = world_position.xyz;
	// Normals must be moved with the inverse transpose, otherwise a non-uniform
	// scale would tilt them away from being perpendicular to the surface.
	out_world_normal = mat3(model_uniforms.normal_matrix) * in_normal;
	out_color = in_color;

	gl_Position = scene_uniforms.view_projection * world_position;
}
