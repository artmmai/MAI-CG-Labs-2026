#version 450 core

// Same transformation as object.vert, but the geometry is pulled slightly
// towards the camera so that the edges do not z-fight with the faces they lie on.

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color; // unused, the vertex layout is shared

layout(std140, set = 0, binding = 0) uniform ObjectUniforms {
	mat4 mvp;
	vec4 tint;
} object_uniforms;

void main() {
	vec4 position = object_uniforms.mvp * vec4(in_position, 1.0);
	position.z -= 1.0e-4 * position.w; // shift depth by 1e-4 in NDC
	gl_Position = position;
}
