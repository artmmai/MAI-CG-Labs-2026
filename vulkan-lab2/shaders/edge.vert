#version 450 core

// Same transformation as object.vert, but the geometry is pulled slightly
// towards the camera so that the edges do not z-fight with the faces they lie on.

layout(location = 0) in vec3 in_position;
// Locations 1 (normal) and 2 (colour) exist in the shared vertex layout but are not needed here.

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
	vec4 position = scene_uniforms.view_projection * model_uniforms.model * vec4(in_position, 1.0);
	position.z -= 1.0e-4 * position.w; // shift depth by 1e-4 in NDC
	gl_Position = position;
}
