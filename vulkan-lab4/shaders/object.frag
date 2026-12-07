#version 450 core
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
	float inner_cos; 
	vec3 direction;  
	float outer_cos; 
};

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

layout(set = 2, binding = 0) uniform sampler2D albedo_texture;
layout(set = 2, binding = 1) uniform sampler2D specular_texture;
layout(set = 2, binding = 2) uniform sampler2D emissive_texture;

layout(set = 3, binding = 0) uniform sampler2DShadow shadow_map;

layout(push_constant) uniform SamplingParameters {
	uint flags;
	float time;            
	float wave_amplitude;  
	float wave_frequency;
	float blur_radius;     
	float anaglyph_shift;  
	float tint_strength;   
	float padding;
} sampling;

const uint SAMPLING_WAVES    = 1u; 
const uint SAMPLING_ANAGLYPH = 2u; 
const uint SAMPLING_BLUR     = 4u; 
const uint SAMPLING_TINT     = 8u; 

const int BLUR_TAPS = 16;

float hash12(vec2 p) {
	return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}


vec3 sampleAlbedo(vec2 uv, vec2 ddx, vec2 ddy) {
	if ((sampling.flags & SAMPLING_BLUR) == 0u) {
		return textureGrad(albedo_texture, uv, ddx, ddy).rgb;
	}

	float angle0 = 6.2831853 * hash12(gl_FragCoord.xy + fract(sampling.time * 0.1) * 100.0);
	float radius = sampling.blur_radius * (0.6 + 0.4 * sin(sampling.time * 1.5));

	vec3 sum = vec3(0.0);
	for (int i = 0; i < BLUR_TAPS; ++i) {
		
		
		float r = radius * sqrt((float(i) + 0.5) / float(BLUR_TAPS));
		float a = angle0 + float(i) * 2.3999632;
		sum += textureGrad(albedo_texture, uv + r * vec2(cos(a), sin(a)), ddx, ddy).rgb;
	}

	return sum / float(BLUR_TAPS);
}

vec3 sampleAlbedoWithEffects(vec2 uv) {
	
	
	if (sampling.flags == 0u) {
		return texture(albedo_texture, uv).rgb;
	}

	vec2 p = uv;

	if ((sampling.flags & SAMPLING_WAVES) != 0u) {
		
		p += sampling.wave_amplitude * vec2(
			sin(sampling.wave_frequency * uv.y + 2.0 * sampling.time),
			sin(sampling.wave_frequency * uv.x + 1.5 * sampling.time));
	}
	
	vec2 ddx = dFdx(p);
	vec2 ddy = dFdy(p);

	vec3 color;
	if ((sampling.flags & SAMPLING_ANAGLYPH) != 0u) {
		vec2 shift = vec2(sampling.anaglyph_shift * (0.6 + 0.4 * sin(sampling.time)), 0.0);
		vec3 left = sampleAlbedo(p + shift, ddx, ddy);
		vec3 right = sampleAlbedo(p - shift, ddx, ddy);
		color = vec3(left.r, right.g, right.b);
	} else {
		color = sampleAlbedo(p, ddx, ddy);
	}

	if ((sampling.flags & SAMPLING_TINT) != 0u) {
		
		
		vec3 palette = 0.5 + 0.5 * cos(sampling.time + vec3(0.0, 2.0944, 4.1888));
		color *= mix(vec3(1.0), palette, sampling.tint_strength);
	}

	return color;
}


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


float inverseSquare(float distance_squared) {
	return 1.0 / max(distance_squared, 0.01);
}

void main() {
	vec3 N = normalize(in_world_normal);
	vec3 V = normalize(scene_uniforms.camera_position - in_world_position);

	
	
	vec2 uv = in_uv * model_uniforms.texture_params.xy;

	
	vec3 kd = sampleAlbedoWithEffects(uv) * model_uniforms.albedo.rgb;

	
	vec3 ks = texture(specular_texture, uv).rgb * model_uniforms.specular.rgb;
	float shininess = model_uniforms.specular.w;

	
	vec3 color = scene_uniforms.ambient_light * kd;

	
	
	vec3 L_directional = -normalize(scene_uniforms.directional_light_direction);
	vec4 light_clip = scene_uniforms.light_view_projection * vec4(in_world_position, 1.0);
	vec3 light_ndc = light_clip.xyz / light_clip.w;
	vec2 shadow_uv = light_ndc.xy * 0.5 + 0.5;
	float sun_visibility = 1.0;
	if (light_ndc.x >= -1.0 && light_ndc.x <= 1.0 &&
	    light_ndc.y >= -1.0 && light_ndc.y <= 1.0 &&
	    light_ndc.z >= 0.0 && light_ndc.z <= 1.0) {
		sun_visibility = texture(shadow_map, vec3(shadow_uv, light_ndc.z - 0.0005));
	}
	color += sun_visibility * blinnPhong(L_directional, V, N,
	                                    scene_uniforms.directional_light_color, kd, ks, shininess);

	
	for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
		PointLight light = point_lights[i];

		vec3 to_light = light.position - in_world_position;
		float distance_squared = dot(to_light, to_light);
		vec3 L = to_light * inversesqrt(max(distance_squared, 1.0e-8));

		vec3 radiance = light.color * light.intensity * inverseSquare(distance_squared);
		color += blinnPhong(L, V, N, radiance, kd, ks, shininess);
	}

	
	for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
		SpotLight light = spot_lights[i];

		vec3 to_light = light.position - in_world_position;
		float distance_squared = dot(to_light, to_light);
		vec3 L = to_light * inversesqrt(max(distance_squared, 1.0e-8));
		
		float cos_angle = dot(-L, light.direction);

		float t = clamp((cos_angle - light.outer_cos) / max(light.inner_cos - light.outer_cos, 1.0e-4),
		                0.0, 1.0);
		float cone = t * t * (3.0 - 2.0 * t);

		vec3 radiance = light.color * light.intensity * inverseSquare(distance_squared) * cone;
		color += blinnPhong(L, V, N, radiance, kd, ks, shininess);
	}

	color += texture(emissive_texture, uv).rgb * model_uniforms.texture_params.z;

	out_color = vec4(color, 1.0);
}
