#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 0) out vec3 out_world_position;
layout(location = 1) out vec3 out_world_normal;
layout(location = 2) out vec2 out_uv;


layout(std140, set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	mat4 light_view_projection;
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
	vec4 albedo;        
	vec4 specular;      
	vec4 texture_params;
} model_uniforms;

void main() {
	vec4 world_position = model_uniforms.model * vec4(in_position, 1.0);

	out_world_position = world_position.xyz;
	out_world_normal = mat3(model_uniforms.normal_matrix) * in_normal;
	out_uv = in_uv;
	gl_Position = scene_uniforms.view_projection * world_position;
}
