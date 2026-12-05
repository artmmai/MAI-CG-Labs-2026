#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec2 out_uv;

// set = 0: data shared by the whole scene.
layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	vec3 camera_position;
	uint point_light_count;
	vec3 directional_light_direction; // direction the light TRAVELS in
	uint spot_light_count;
	vec3 directional_light_color;     // colour * intensity
	vec3 ambient_light;
} scene_uniforms;

// set = 1: properties of one model. This is ONE dynamic uniform buffer holding an
// array of these structures; which element is read is decided by the offset that
// is given to vkCmdBindDescriptorSets, nothing changes in the shader.
layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	mat4 normal_matrix; // inverse transpose of the model matrix
	vec4 albedo;        // rgb: tint which multiplies the albedo texture
	vec4 specular;      // rgb: multiplies the specular texture, w: shininess
	vec4 texture_params;// xy: uv scale (tiling), z: strength of the emissive texture
} model_uniforms;

void main() {
	vec4 world_position = model_uniforms.model * vec4(in_position, 1.0);

	out_world_position = world_position.xyz;
	// Normals must be moved with the inverse transpose, otherwise a non-uniform
	// scale would tilt them away from being perpendicular to the surface.
	out_world_normal = mat3(model_uniforms.normal_matrix) * in_normal;
	// Texture coordinates are interpolated over the triangle by the rasterizer.
	out_uv = in_uv;

	gl_Position = scene_uniforms.view_projection * world_position;
}
