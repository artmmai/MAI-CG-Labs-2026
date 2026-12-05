#version 450 core

// Geometry which is NOT lit: markers of the light sources and the cones of the
// spot lights. Only the position is needed.

layout(location = 0) in vec3 in_position;

layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	vec3 camera_position;
	uint point_light_count;
	vec3 directional_light_direction;
	uint spot_light_count;
	vec3 directional_light_color;
	vec3 ambient_light;
} scene_uniforms;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	mat4 normal_matrix;
	vec3 albedo;
	float vertex_color_strength;
	vec3 specular;
	float shininess;
} model_uniforms;

void main() {
	gl_Position = scene_uniforms.view_projection * model_uniforms.model * vec4(in_position, 1.0);
}
