#version 450 core

// Constant colour, no lighting at all: the colour is the albedo of the model.

layout(location = 0) out vec4 out_color;

layout(std140, set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	mat4 normal_matrix;
	vec4 albedo;
	vec4 specular;
	vec4 texture_params;
} model_uniforms;

void main() {
	out_color = vec4(model_uniforms.albedo.rgb, 1.0);
}
