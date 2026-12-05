#version 450 core

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;

layout(location = 0) out vec3 out_color;

// One uniform buffer / descriptor set per scene object.
layout(std140, set = 0, binding = 0) uniform ObjectUniforms {
	mat4 mvp;  // projection * model (column-major, as uploaded from the CPU)
	vec4 tint; // colour chosen in the UI; multiplies the per-vertex colour
} object_uniforms;

void main() {
	gl_Position = object_uniforms.mvp * vec4(in_position, 1.0);
	out_color = in_color * object_uniforms.tint.rgb;
}
