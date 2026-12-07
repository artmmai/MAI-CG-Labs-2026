#include "application.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include <imgui.h>

#include "gpu_resources.hpp"
#include "math.hpp"
#include "mesh.hpp"
#include "octahedron.hpp"

namespace application {

namespace {
constexpr uint32_t max_objects = 8;  
constexpr uint32_t max_lights = 16;  
constexpr uint32_t max_materials = 32;  
constexpr uint32_t max_model_slots = max_objects + 4 * max_lights;

struct Vertex {
	float position[3];
	float normal[3];
	float uv[2];
};

struct SceneUniforms {
	float view_projection[16];             
	float light_view_projection[16];       
	float camera_position[3];              
	uint32_t point_light_count;            
	float directional_light_direction[3];  
	uint32_t spot_light_count;             
	float directional_light_color[3];      
	float padding0;                        
	float ambient_light[3];                
	float padding1;                        
};
static_assert(sizeof(SceneUniforms) == 192, "SceneUniforms must match the std140 layout");
static_assert(offsetof(SceneUniforms, light_view_projection) == 64, "std140 offset");
static_assert(offsetof(SceneUniforms, camera_position) == 128, "std140 offset");
static_assert(offsetof(SceneUniforms, directional_light_direction) == 144, "std140 offset");
static_assert(offsetof(SceneUniforms, directional_light_color) == 160, "std140 offset");
static_assert(offsetof(SceneUniforms, ambient_light) == 176, "std140 offset");

struct ModelUniforms {
	float model[16];           
	float normal_matrix[16];   
	float albedo[4];           
	float specular[4];         
	float texture_params[4];   
};
static_assert(sizeof(ModelUniforms) == 176, "ModelUniforms must match the std140 layout");
static_assert(offsetof(ModelUniforms, albedo) == 128, "std140 offset");
static_assert(offsetof(ModelUniforms, specular) == 144, "std140 offset");
static_assert(offsetof(ModelUniforms, texture_params) == 160, "std140 offset");

struct GpuPointLight {
	float position[3];
	float intensity;
	float color[3];
	float padding;
};
static_assert(sizeof(GpuPointLight) == 32, "GpuPointLight must match the std430 layout");


struct GpuSpotLight {
	float position[3];
	float intensity;
	float color[3];
	float inner_cos;
	float direction[3];
	float outer_cos;
};
static_assert(sizeof(GpuSpotLight) == 48, "GpuSpotLight must match the std430 layout");

struct SamplingPush {
	uint32_t flags;
	float time;
	float wave_amplitude;
	float wave_frequency;
	float blur_radius;
	float anaglyph_shift;
	float tint_strength;
	float padding;
};
static_assert(sizeof(SamplingPush) == 32, "SamplingPush must match the push constant block");

constexpr uint32_t sampling_waves = 1u;     
constexpr uint32_t sampling_anaglyph = 2u;
constexpr uint32_t sampling_blur = 4u;
constexpr uint32_t sampling_tint = 8u;

enum MeshKind : int {
	mesh_octahedron = 0,
	mesh_box,
};

enum Trajectory : int {
	trajectory_circle = 0,
	trajectory_lissajous,
	trajectory_trefoil,
};

const char* const trajectory_names[] = {
	"Circle (tilted)",
	"Lissajous figure",
	"Trefoil knot",
};

const char* const object_names[max_objects] = {
	"Octahedron 1", "Octahedron 2", "Octahedron 3", "Octahedron 4",
	"Floor", "Back wall", "Left wall", "Right wall",
};


const char object_names_with_none[] =
	"None\0Octahedron 1\0Octahedron 2\0Octahedron 3\0Octahedron 4\0"
	"Floor\0Back wall\0Left wall\0Right wall\0";

struct SceneObject {
	MeshKind mesh = mesh_octahedron;
	bool enabled = true;

	float position[3] = {0.0f, 0.0f, 4.5f};
	float rotation_deg[3] = {0.0f, 0.0f, 0.0f};
	float scale[3] = {1.0f, 1.0f, 1.0f};

	const char* preferred_material = "";     
	int material = 0;                        
	float albedo[3] = {1.0f, 1.0f, 1.0f};    
	float specular[3] = {1.0f, 1.0f, 1.0f};  
	float shininess = 64.0f;                 
	float emissive_strength = 1.0f;          
	float uv_scale[2] = {1.0f, 1.0f};        

	bool animated = true;
	int trajectory = trajectory_trefoil;
	float radius = 1.2f;     
	float depth = 0.8f;      
	float spin_deg = 40.0f;  
	float phase = 0.0f;      
};

struct Projection {
	bool perspective = true;
	float fov_deg = 60.0f;      
	float ortho_height = 8.0f;  
	float near_plane = 0.1f;
	float far_plane = 100.0f;
};

struct Camera {
	float position[3] = {0.0f, -2.2f, -2.0f};
	float yaw_deg = 0.0f;     
	float pitch_deg = -14.0f; 
	float roll_deg = 0.0f;
	float move_speed = 4.0f;          
	float mouse_sensitivity = 0.15f;  
};

struct DirectionalLight {
	bool enabled = true;
	float color[3] = {1.0f, 0.97f, 0.92f};
	float intensity = 0.35f;
	float yaw_deg = 25.0f;     
	float pitch_deg = -50.0f;  
};

struct LightMotion {
	int attach_to = -1;  
	bool orbit = false;
	float orbit_radius = 2.0f;
	float orbit_speed = 1.0f;  
	float orbit_phase = 0.0f;
};

struct PointLightSettings {
	bool enabled = true;
	float position[3] = {0.0f, -2.0f, 4.0f};  
	float color[3] = {1.0f, 1.0f, 1.0f};
	float intensity = 8.0f;
	LightMotion motion;
};

struct SpotLightSettings {
	bool enabled = true;
	float position[3] = {0.0f, -4.0f, 5.0f};
	float color[3] = {1.0f, 1.0f, 1.0f};
	float intensity = 24.0f;
	LightMotion motion;

	float yaw_deg = 0.0f;
	float pitch_deg = -90.0f;  
	float inner_deg = 15.0f;   
	float outer_deg = 25.0f;   
	int track_object = -1;     
};

struct SamplerSettings {
	int mag_filter = 1;   
	int min_filter = 1;   
	int mipmap = 2;       
	int anisotropy = 8;   
	int address = 0;      
	float lod_bias = 0.0f;
};

struct SamplingEffect {
	bool enabled = true;
	int object = 0;              
	bool waves = true;           
	bool anaglyph = true;        
	bool blur = false;           
	bool tint = false;           
	float wave_amplitude = 0.03f;
	float wave_frequency = 20.0f;
	float blur_radius = 0.02f;
	float anaglyph_shift = 0.025f;
	float tint_strength = 0.8f;
	float speed = 1.0f;
	double time = 0.0;           
};

std::array<SceneObject, max_objects> objects;
std::array<math::Mat4, max_objects> object_matrices;
int selected_object = 0;

Camera camera;
Projection projection;

float ambient_color[3] = {0.05f, 0.05f, 0.06f};
DirectionalLight directional_light;
float shadow_area_size = 28.0f; 
float shadow_depth_bias = 1.25f;
std::vector<PointLightSettings> point_lights;
std::vector<SpotLightSettings> spot_lights;

bool animation_playing = true;
float animation_speed = 1.0f;
double animation_time = 0.0; 
double previous_time = -1.0;

SamplerSettings sampler_settings;
bool sampler_dirty = false;  
SamplingEffect sampling_effect;

bool show_edges = true;
bool smooth_shading = false;
bool show_light_markers = true;
bool show_spot_cones = true;
float marker_size = 0.12f;

constexpr float spot_cone_length = 2.5f;

void copy3(float destination[3], const float source[3]) {
	destination[0] = source[0];
	destination[1] = source[1];
	destination[2] = source[2];
}

void set3(float destination[3], float x, float y, float z) {
	destination[0] = x;
	destination[1] = y;
	destination[2] = z;
}

SceneObject makeDefaultObject(uint32_t index) {
	SceneObject o;
	o.phase = 1.7f * float(index);

	switch (index) {
	case 0:   
		o.preferred_material = "fractal";
		break;
	case 1:
		set3(o.position, -2.6f, -0.6f, 6.0f);
		o.preferred_material = "marble";
		o.trajectory = trajectory_circle;
		o.radius = 0.6f; o.depth = 0.0f;
		o.spin_deg = -60.0f;
		break;
	case 2:
		set3(o.position, 2.6f, 0.6f, 6.0f);
		o.preferred_material = "circuit";   
		o.emissive_strength = 1.4f;
		o.trajectory = trajectory_lissajous;
		o.radius = 0.8f; o.depth = 0.8f;
		o.spin_deg = 90.0f;
		break;
	case 3:
		set3(o.position, 0.0f, 2.0f, 7.0f);
		o.preferred_material = "lava";      
		o.emissive_strength = 1.6f;
		o.animated = false;
		set3(o.scale, 0.7f, 0.7f, 0.7f);
		break;

	
	case 4: 
		o.mesh = mesh_box;
		o.preferred_material = "wood";
		set3(o.position, 0.0f, 3.1f, 5.0f);
		set3(o.scale, 18.0f, 0.2f, 18.0f);
		o.shininess = 24.0f;
		o.uv_scale[0] = 6.0f; o.uv_scale[1] = 6.0f;
		o.animated = false;
		break;
	case 5: 
		o.mesh = mesh_box;
		o.preferred_material = "bricks";
		set3(o.position, 0.0f, -1.5f, 14.1f);
		set3(o.scale, 18.4f, 9.2f, 0.2f);
		set3(o.albedo, 0.95f, 0.92f, 0.88f);
		o.shininess = 16.0f;
		o.uv_scale[0] = 4.6f; o.uv_scale[1] = 2.3f;
		o.animated = false;
		break;
	case 6: 
		o.mesh = mesh_box;
		o.preferred_material = "bricks";
		set3(o.position, -9.1f, -1.5f, 5.0f);
		set3(o.scale, 0.2f, 9.2f, 18.0f);
		set3(o.albedo, 1.0f, 0.72f, 0.72f);  
		o.shininess = 16.0f;
		o.uv_scale[0] = 4.5f; o.uv_scale[1] = 2.3f;
		o.animated = false;
		break;
	case 7: 
	default:
		o.mesh = mesh_box;
		o.preferred_material = "bricks";
		set3(o.position, 9.1f, -1.5f, 5.0f);
		set3(o.scale, 0.2f, 9.2f, 18.0f);
		set3(o.albedo, 0.72f, 0.84f, 1.0f);  
		o.shininess = 16.0f;
		o.uv_scale[0] = 4.5f; o.uv_scale[1] = 2.3f;
		o.animated = false;
		break;
	}

	return o;
}

void makeDefaultLights() {
	point_lights.clear();
	spot_lights.clear();

	
	PointLightSettings warm;
	set3(warm.position, 0.0f, -2.0f, 5.5f);
	set3(warm.color, 1.0f, 0.7f, 0.4f);
	warm.intensity = 8.0f;
	warm.motion.orbit = true;
	warm.motion.orbit_radius = 4.5f;
	warm.motion.orbit_speed = 0.8f;
	point_lights.push_back(warm);

	
	PointLightSettings cold;
	set3(cold.position, 3.5f, -1.0f, 2.0f);
	set3(cold.color, 0.5f, 0.7f, 1.0f);
	cold.intensity = 8.0f;
	point_lights.push_back(cold);

	
	SpotLightSettings top;
	set3(top.position, 0.0f, -5.0f, 5.5f);
	set3(top.color, 1.0f, 0.95f, 0.8f);
	top.intensity = 24.0f;
	spot_lights.push_back(top);

	
	SpotLightSettings tracking;
	set3(tracking.position, -6.0f, -3.0f, 1.0f);
	set3(tracking.color, 1.0f, 0.4f, 0.8f);
	tracking.intensity = 40.0f;
	tracking.inner_deg = 8.0f;
	tracking.outer_deg = 14.0f;
	tracking.track_object = 0;
	spot_lights.push_back(tracking);
}

using gpu::Buffer;
using gpu::createMappedBuffer;
using gpu::uploadToBuffer;
using gpu::destroyBuffer;

struct GpuMesh {
	Buffer vertices;
	Buffer indices;
	uint32_t index_count = 0;
	Buffer edges;
	uint32_t edge_index_count = 0;
};

GpuMesh octahedron_flat;    
GpuMesh octahedron_smooth;  
GpuMesh box_mesh;           
GpuMesh sphere_mesh;        
GpuMesh cone_mesh;          

Buffer scene_buffer;
Buffer point_light_buffer;
Buffer spot_light_buffer;

Buffer model_buffer;
VkDeviceSize model_stride = 0;
VkDescriptorSet model_set = VK_NULL_HANDLE;

struct Material {
	std::string name;
	int albedo = 0;     
	int specular = 1;
	int emissive = 1;
	VkDescriptorSet set = VK_NULL_HANDLE;
};

std::vector<gpu::Texture> textures;  
std::vector<Material> materials;     
VkSampler sampler = VK_NULL_HANDLE;
float max_anisotropy_limit = 1.0f;

constexpr uint32_t shadow_map_size = 2048;
VkImage shadow_map_image = VK_NULL_HANDLE;
VmaAllocation shadow_map_allocation = VK_NULL_HANDLE;
VkImageView shadow_map_view = VK_NULL_HANDLE;
VkFormat shadow_map_format = VK_FORMAT_UNDEFINED;
VkSampler shadow_map_sampler = VK_NULL_HANDLE;
bool shadow_map_initialized = false;

VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout material_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout shadow_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;
VkDescriptorSet shadow_set = VK_NULL_HANDLE;

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

VkPipeline shadow_pipeline = VK_NULL_HANDLE;

enum PipelineKind : int {
	pipeline_lit = 0,         
	pipeline_edges,           
	pipeline_unlit_triangles, 
	pipeline_unlit_lines,     
	pipeline_count,
};
std::array<VkPipeline, pipeline_count> pipelines{};

struct DrawItem {
	PipelineKind pipeline;
	const GpuMesh* mesh;
	uint32_t slot;      
	uint32_t material;  
	bool effect;        
};

SceneUniforms scene_uniforms;
std::array<GpuPointLight, max_lights> gpu_point_lights;
std::array<GpuSpotLight, max_lights> gpu_spot_lights;
uint32_t gpu_point_light_count = 0;
uint32_t gpu_spot_light_count = 0;
std::array<ModelUniforms, max_model_slots> model_uniforms;
uint32_t model_slot_count = 0;
std::vector<DrawItem> draw_items;

bool createShadowMap() {
	auto& context = graphics::internal::context;

	const VkFormat candidates[] = {
		VK_FORMAT_D32_SFLOAT,
		VK_FORMAT_D24_UNORM_S8_UINT,
		VK_FORMAT_D16_UNORM,
	};
	const VkFormatFeatureFlags required = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
	                                     VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;

	for (VkFormat format : candidates) {
		VkFormatProperties properties{};
		vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &properties);
		if ((properties.optimalTilingFeatures & required) == required) {
			shadow_map_format = format;
			break;
		}
	}

	if (shadow_map_format == VK_FORMAT_UNDEFINED) {
		std::cerr << "No depth format supports both shadow rendering and sampling\n";
		return false;
	}

	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = shadow_map_format,
		.extent = {shadow_map_size, shadow_map_size, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
	                   &shadow_map_image, &shadow_map_allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create the shadow map image\n";
		return false;
	}

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_map_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = shadow_map_format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_map_view) != VK_SUCCESS) {
		std::cerr << "Failed to create the shadow map image view\n";
		return false;
	}

	VkFormatProperties format_properties{};
	vkGetPhysicalDeviceFormatProperties(context.physical_device, shadow_map_format, &format_properties);
	const bool linear_filtering =
		(format_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;

	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = linear_filtering ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
		.minFilter = linear_filtering ? VK_FILTER_LINEAR : VK_FILTER_NEAREST,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.mipLodBias = 0.0f,
		.anisotropyEnable = VK_FALSE,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.minLod = 0.0f,
		.maxLod = 0.0f,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
		.unnormalizedCoordinates = VK_FALSE,
	};

	if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_map_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create the shadow comparison sampler\n";
		return false;
	}

	return true;
}

void destroyShadowMap() {
	auto& context = graphics::internal::context;
	vkDestroySampler(context.device, shadow_map_sampler, nullptr);
	vkDestroyImageView(context.device, shadow_map_view, nullptr);
	if (shadow_map_image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, shadow_map_image, shadow_map_allocation);
	}
	shadow_map_sampler = VK_NULL_HANDLE;
	shadow_map_view = VK_NULL_HANDLE;
	shadow_map_image = VK_NULL_HANDLE;
	shadow_map_allocation = VK_NULL_HANDLE;
	shadow_map_format = VK_FORMAT_UNDEFINED;
	shadow_map_initialized = false;
}

void destroyGpuMesh(GpuMesh& mesh) {
	destroyBuffer(mesh.edges);
	destroyBuffer(mesh.indices);
	destroyBuffer(mesh.vertices);
	mesh.index_count = 0;
	mesh.edge_index_count = 0;
}

bool createGpuMesh(const geometry::Mesh& mesh, GpuMesh& out) {
	std::vector<Vertex> vertices(mesh.positions.size());
	for (size_t i = 0; i < vertices.size(); ++i) {
		for (size_t k = 0; k < 3; ++k) {
			vertices[i].position[k] = mesh.positions[i][k];
			vertices[i].normal[k] = i < mesh.normals.size() ? mesh.normals[i][k] : 0.0f;
		}
		for (size_t k = 0; k < 2; ++k) {
			vertices[i].uv[k] = i < mesh.uvs.size() ? mesh.uvs[i][k] : 0.0f;
		}
	}

	if (!gpu::createDeviceLocalBuffer(vertices.data(), sizeof(Vertex) * vertices.size(),
	                                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, out.vertices)) {
		return false;
	}

	
	if (!mesh.triangles.empty()) {
		if (!gpu::createDeviceLocalBuffer(mesh.triangles.data(), sizeof(uint32_t) * mesh.triangles.size(),
		                                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, out.indices)) {
			return false;
		}
		out.index_count = uint32_t(mesh.triangles.size());
	}

	if (!mesh.edges.empty()) {
		if (!gpu::createDeviceLocalBuffer(mesh.edges.data(), sizeof(uint32_t) * mesh.edges.size(),
		                                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT, out.edges)) {
			return false;
		}
		out.edge_index_count = uint32_t(mesh.edges.size());
	}

	return true;
}


int loadTextureIndex(const std::string& path, VkFormat format, int fallback) {
	if (path.empty()) {
		return fallback;
	}

	gpu::Texture texture;
	if (!gpu::loadTextureFile(path, format, texture)) {
		gpu::destroyTexture(texture);
		return fallback;
	}

	std::cout << "Loaded " << path << " (" << texture.width << "x" << texture.height
	          << ", " << texture.mip_levels << " mip levels)\n";
	textures.push_back(texture);
	return int(textures.size() - 1);
}

struct MaterialFiles {
	std::string albedo;
	std::string specular;
	std::string emissive;
};

bool endsWith(const std::string& text, const std::string& suffix) {
	return text.size() >= suffix.size() &&
	       text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}


std::map<std::string, MaterialFiles> findMaterialFiles(const std::string& directory) {
	std::map<std::string, MaterialFiles> result;

	std::error_code error;
	for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
		std::error_code entry_error;
		if (!entry.is_regular_file(entry_error)) {
			continue;
		}

		std::string extension = entry.path().extension().string();
		std::transform(extension.begin(), extension.end(), extension.begin(),
		               [](unsigned char c) { return char(std::tolower(c)); });

		const char* const supported[] = {".png", ".jpg", ".jpeg", ".bmp", ".tga", ".gif"};
		if (std::find(std::begin(supported), std::end(supported), extension) == std::end(supported)) {
			continue;
		}

		const std::string stem = entry.path().stem().string();
		const std::string path = entry.path().generic_string();

		if (endsWith(stem, "_albedo")) {
			result[stem.substr(0, stem.size() - 7)].albedo = path;
		} else if (endsWith(stem, "_specular")) {
			result[stem.substr(0, stem.size() - 9)].specular = path;
		} else if (endsWith(stem, "_emissive")) {
			result[stem.substr(0, stem.size() - 9)].emissive = path;
		} else {
			result[stem].albedo = path;
		}
	}

	if (error) {
		std::cerr << "Cannot read the directory '" << directory << "': " << error.message() << '\n';
	}

	return result;
}

bool createMaterials() {
	
	
	gpu::Texture white;
	gpu::Texture black;
	if (!gpu::createSolidTexture(255, 255, 255, VK_FORMAT_R8G8B8A8_SRGB, white)) {
		gpu::destroyTexture(white);
		return false;
	}
	textures.push_back(white);

	if (!gpu::createSolidTexture(0, 0, 0, VK_FORMAT_R8G8B8A8_UNORM, black)) {
		gpu::destroyTexture(black);
		return false;
	}
	textures.push_back(black);

	Material none;
	none.name = "None (white)";
	materials.push_back(none);

	for (const auto& [name, files] : findMaterialFiles("textures")) {
		if (materials.size() >= max_materials) {
			std::cerr << "Too many materials, the rest is ignored\n";
			break;
		}

		Material material;
		material.name = name;
		
		
		material.albedo = loadTextureIndex(files.albedo, VK_FORMAT_R8G8B8A8_SRGB, 0);
		material.specular = loadTextureIndex(files.specular, VK_FORMAT_R8G8B8A8_UNORM, 1);
		material.emissive = loadTextureIndex(files.emissive, VK_FORMAT_R8G8B8A8_SRGB, 1);
		materials.push_back(material);
	}

	return true;
}

int findMaterial(const std::string& name) {
	for (size_t i = 0; i < materials.size(); ++i) {
		if (materials[i].name == name) {
			return int(i);
		}
	}
	return 0;
}

void resetObject(int index) {
	objects[size_t(index)] = makeDefaultObject(uint32_t(index));
	objects[size_t(index)].material = findMaterial(objects[size_t(index)].preferred_material);
}


VkSampler createSampler(const SamplerSettings& settings) {
	auto& context = graphics::internal::context;

	const VkFilter mag_filter = settings.mag_filter == 0 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
	const VkFilter min_filter = settings.min_filter == 0 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;

	
	const VkSamplerMipmapMode mipmap_mode = settings.mipmap == 2 ? VK_SAMPLER_MIPMAP_MODE_LINEAR
	                                                              : VK_SAMPLER_MIPMAP_MODE_NEAREST;
	const float max_lod = settings.mipmap == 0 ? 0.0f : VK_LOD_CLAMP_NONE;

	
	const VkSamplerAddressMode address_modes[] = {
		VK_SAMPLER_ADDRESS_MODE_REPEAT,
		VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT,
		VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
	};
	const VkSamplerAddressMode address = address_modes[std::clamp(settings.address, 0, 3)];

	const float anisotropy = std::clamp(float(settings.anisotropy), 1.0f, max_anisotropy_limit);

	const VkSamplerCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = mag_filter,
		.minFilter = min_filter,
		.mipmapMode = mipmap_mode,
		.addressModeU = address,
		.addressModeV = address,
		.addressModeW = address,
		.mipLodBias = settings.lod_bias,
		.anisotropyEnable = anisotropy > 1.0f ? VK_TRUE : VK_FALSE,
		.maxAnisotropy = anisotropy,
		.minLod = 0.0f,
		.maxLod = max_lod,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK,
	};

	VkSampler result = VK_NULL_HANDLE;
	if (vkCreateSampler(context.device, &info, nullptr, &result) != VK_SUCCESS) {
		std::cerr << "Failed to create a sampler\n";
		return VK_NULL_HANDLE;
	}
	return result;
}


void writeMaterialDescriptors() {
	std::vector<VkDescriptorImageInfo> image_infos(materials.size() * 3);
	std::vector<VkWriteDescriptorSet> writes(materials.size() * 3);

	for (size_t m = 0; m < materials.size(); ++m) {
		const int texture_indices[3] = {materials[m].albedo, materials[m].specular, materials[m].emissive};

		for (uint32_t binding = 0; binding < 3; ++binding) {
			const size_t index = m * 3 + binding;

			image_infos[index] = {
				.sampler = sampler,
				.imageView = textures[size_t(texture_indices[binding])].view,
				.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
			};

			writes[index] = {
				.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
				.dstSet = materials[m].set,
				.dstBinding = binding,
				.dstArrayElement = 0,
				.descriptorCount = 1,
				.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
				.pImageInfo = &image_infos[index],
			};
		}
	}

	vkUpdateDescriptorSets(graphics::internal::context.device, uint32_t(writes.size()),
	                       writes.data(), 0, nullptr);
}


void applySamplerSettings() {
	VkSampler new_sampler = createSampler(sampler_settings);
	if (new_sampler == VK_NULL_HANDLE) {
		return;
	}

	vkDestroySampler(graphics::internal::context.device, sampler, nullptr);
	sampler = new_sampler;
	writeMaterialDescriptors();
}


SamplingPush makeSamplingPush(bool effect) {
	SamplingPush push{};
	if (!effect) {
		return push;
	}

	const SamplingEffect& e = sampling_effect;
	push.flags = (e.waves ? sampling_waves : 0u) | (e.anaglyph ? sampling_anaglyph : 0u) |
	             (e.blur ? sampling_blur : 0u) | (e.tint ? sampling_tint : 0u);
	push.time = float(e.time);
	push.wave_amplitude = e.wave_amplitude;
	push.wave_frequency = e.wave_frequency;
	push.blur_radius = e.blur_radius;
	push.anaglyph_shift = e.anaglyph_shift;
	push.tint_strength = e.tint_strength;
	return push;
}

VkShaderModule loadShader(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open shader '" << path
		          << "'. Is the working directory the project root and are shaders compiled?\n";
		return VK_NULL_HANDLE;
	}

	const size_t size = size_t(file.tellg());
	if (size == 0 || size % 4 != 0) {
		std::cerr << "Shader '" << path << "' is not a valid SPIR-V file\n";
		return VK_NULL_HANDLE;
	}

	std::vector<uint32_t> code(size / 4);
	file.seekg(0);
	file.read(reinterpret_cast<char*>(code.data()), std::streamsize(size));

	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = size,
		.pCode = code.data(),
	};

	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module from '" << path << "'\n";
		return VK_NULL_HANDLE;
	}

	return module;
}

bool createPipeline(const char* vertex_path, const char* fragment_path,
                    VkPrimitiveTopology topology, VkPipeline& out) {
	auto& context = graphics::internal::context;

	VkShaderModule vertex_shader = loadShader(vertex_path);
	VkShaderModule fragment_shader = loadShader(fragment_path);
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		return false;
	}

	const VkPipelineShaderStageCreateInfo stages[] = {
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};

	
	const VkVertexInputBindingDescription vertex_bindings[] = {
		{
			.binding = 0,
			.stride = sizeof(Vertex),
			.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
		},
	};

	const VkVertexInputAttributeDescription vertex_attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, normal),
		},
		{
			.location = 2,
			.binding = 0,
			.format = VK_FORMAT_R32G32_SFLOAT,
			.offset = offsetof(Vertex, uv),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = sizeof(vertex_bindings) / sizeof(vertex_bindings[0]),
		.pVertexBindingDescriptions = vertex_bindings,
		.vertexAttributeDescriptionCount = sizeof(vertex_attributes) / sizeof(vertex_attributes[0]),
		.pVertexAttributeDescriptions = vertex_attributes,
	};

	const VkPipelineInputAssemblyStateCreateInfo assembly_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = topology,
	};

	
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};

	const VkPipelineRasterizationStateCreateInfo raster_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,          
		.frontFace = VK_FRONT_FACE_CLOCKWISE,       
		.lineWidth = 1.0f,
	};

	const VkPipelineMultisampleStateCreateInfo multisample_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};

	const VkPipelineDepthStencilStateCreateInfo depth_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};

	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo blend_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};

	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = sizeof(stages) / sizeof(stages[0]),
		.pStages = stages,
		.pVertexInputState = &vertex_input_state,
		.pInputAssemblyState = &assembly_state,
		.pViewportState = &viewport_state,
		.pRasterizationState = &raster_state,
		.pMultisampleState = &multisample_state,
		.pDepthStencilState = &depth_state,
		.pColorBlendState = &blend_state,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipeline_info, nullptr, &out);

	
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline ('" << vertex_path << "')\n";
		return false;
	}

	return true;
}

bool createShadowPipeline() {
	auto& context = graphics::internal::context;

	VkShaderModule vertex_shader = loadShader("shaders/shadow.vert.spv");
	if (vertex_shader == VK_NULL_HANDLE) {
		return false;
	}

	const VkPipelineShaderStageCreateInfo stage = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		.stage = VK_SHADER_STAGE_VERTEX_BIT,
		.module = vertex_shader,
		.pName = "main",
	};

	const VkVertexInputBindingDescription vertex_binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};
	const VkVertexInputAttributeDescription vertex_attribute = {
		.location = 0,
		.binding = 0,
		.format = VK_FORMAT_R32G32B32_SFLOAT,
		.offset = offsetof(Vertex, position),
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &vertex_binding,
		.vertexAttributeDescriptionCount = 1,
		.pVertexAttributeDescriptions = &vertex_attribute,
	};
	const VkPipelineInputAssemblyStateCreateInfo assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo raster = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.depthClampEnable = VK_FALSE,
		.rasterizerDiscardEnable = VK_FALSE,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};
	const VkPipelineColorBlendStateCreateInfo color_blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 0,
	};
	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = sizeof(dynamic_states) / sizeof(dynamic_states[0]),
		.pDynamicStates = dynamic_states,
	};
	const VkPipelineRenderingCreateInfo rendering_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = shadow_map_format,
	};
	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &rendering_info,
		.stageCount = 1,
		.pStages = &stage,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &assembly,
		.pViewportState = &viewport,
		.pRasterizationState = &raster,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth,
		.pColorBlendState = &color_blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = VK_NULL_HANDLE,
	};

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                  &pipeline_info, nullptr, &shadow_pipeline);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create the dynamic-rendering shadow pipeline\n";
		return false;
	}
	return true;
}

void destroyResources() {
	auto& context = graphics::internal::context;

	vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
	shadow_pipeline = VK_NULL_HANDLE;
	for (VkPipeline& pipeline : pipelines) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);

	
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, shadow_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, material_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

	vkDestroySampler(context.device, sampler, nullptr);
	destroyShadowMap();
	for (gpu::Texture& texture : textures) {
		gpu::destroyTexture(texture);
	}
	textures.clear();
	materials.clear();

	destroyBuffer(model_buffer);
	destroyBuffer(spot_light_buffer);
	destroyBuffer(point_light_buffer);
	destroyBuffer(scene_buffer);

	destroyGpuMesh(cone_mesh);
	destroyGpuMesh(sphere_mesh);
	destroyGpuMesh(box_mesh);
	destroyGpuMesh(octahedron_smooth);
	destroyGpuMesh(octahedron_flat);

	gpu::shutdownUploader();

	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	material_set_layout = VK_NULL_HANDLE;
	shadow_set_layout = VK_NULL_HANDLE;
	model_set_layout = VK_NULL_HANDLE;
	scene_set_layout = VK_NULL_HANDLE;
	sampler = VK_NULL_HANDLE;
	scene_set = VK_NULL_HANDLE;
	shadow_set = VK_NULL_HANDLE;
	model_set = VK_NULL_HANDLE;
}


void trajectoryOffset(const SceneObject& o, float t, float out[3]) {
	switch (o.trajectory) {
	case trajectory_circle:
		out[0] = o.radius * std::cos(t);
		out[1] = o.radius * std::sin(t);
		out[2] = o.depth * std::sin(t);
		break;
	case trajectory_lissajous:
		out[0] = o.radius * std::sin(3.0f * t);
		out[1] = o.radius * std::sin(2.0f * t);
		out[2] = o.depth * std::cos(t);
		break;
	case trajectory_trefoil:
	default:
		out[0] = o.radius * (std::sin(t) + 2.0f * std::sin(2.0f * t)) / 3.0f;
		out[1] = o.radius * (std::cos(t) - 2.0f * std::cos(2.0f * t)) / 3.0f;
		out[2] = o.depth * -std::sin(3.0f * t);
		break;
	}
}


math::Mat4 makeModelMatrix(const SceneObject& o, double time) {
	float offset[3] = {0.0f, 0.0f, 0.0f};
	math::Mat4 spin = math::Mat4::identity();

	if (o.animated) {
		const float t = float(time) + o.phase;
		trajectoryOffset(o, t, offset);

		const float angle = math::radians(o.spin_deg) * float(time);
		spin = math::rotationY(angle) * math::rotationX(0.5f * angle);
	}

	const math::Mat4 translate = math::translation(o.position[0] + offset[0],
	                                               o.position[1] + offset[1],
	                                               o.position[2] + offset[2]);

	const math::Mat4 rotate = math::rotationZ(math::radians(o.rotation_deg[2])) *
	                          math::rotationY(math::radians(o.rotation_deg[1])) *
	                          math::rotationX(math::radians(o.rotation_deg[0]));

	const math::Mat4 scale = math::scaling(o.scale[0], o.scale[1], o.scale[2]);

	return translate * spin * rotate * scale;
}


math::Mat4 makeProjectionMatrix(float aspect) {
	if (projection.perspective) {
		return math::perspective(math::radians(projection.fov_deg), aspect,
		                         projection.near_plane, projection.far_plane);
	}

	const float half_height = 0.5f * projection.ortho_height;
	const float half_width = half_height * aspect;
	
	return math::orthographic(-half_width, half_width, -half_height, half_height,
	                          projection.near_plane, projection.far_plane);
}


struct CameraBasis {
	math::Vec3 right;
	math::Vec3 down;
	math::Vec3 forward;
};


CameraBasis cameraBasis(const Camera& c) {
	CameraBasis basis;
	basis.forward = math::directionFromAngles(math::radians(c.yaw_deg), math::radians(c.pitch_deg));
	const math::Vec3 world_down = {0.0f, 1.0f, 0.0f};
	const math::Vec3 right = math::normalize(math::cross(world_down, basis.forward));
	const math::Vec3 down = math::cross(basis.forward, right);

	const float roll = math::radians(c.roll_deg);
	basis.right = right * std::cos(roll) + down * std::sin(roll);
	basis.down = down * std::cos(roll) - right * std::sin(roll);

	return basis;
}

math::Vec3 cameraPosition() {
	return {camera.position[0], camera.position[1], camera.position[2]};
}


void updateCameraInput(double dt) {
	ImGuiIO& io = ImGui::GetIO();

	if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
		camera.yaw_deg += io.MouseDelta.x * camera.mouse_sensitivity;
		camera.pitch_deg -= io.MouseDelta.y * camera.mouse_sensitivity;
	}

	
	if (camera.yaw_deg > 180.0f) camera.yaw_deg -= 360.0f;
	if (camera.yaw_deg < -180.0f) camera.yaw_deg += 360.0f;
	camera.pitch_deg = std::clamp(camera.pitch_deg, -89.0f, 89.0f);

	if (io.WantTextInput) {
		return;
	}

	const CameraBasis basis = cameraBasis(camera);
	const math::Vec3 world_up = {0.0f, -1.0f, 0.0f};

	math::Vec3 move;
	if (ImGui::IsKeyDown(ImGuiKey_W)) move = move + basis.forward;
	if (ImGui::IsKeyDown(ImGuiKey_S)) move = move - basis.forward;
	if (ImGui::IsKeyDown(ImGuiKey_D)) move = move + basis.right;
	if (ImGui::IsKeyDown(ImGuiKey_A)) move = move - basis.right;
	if (ImGui::IsKeyDown(ImGuiKey_E)) move = move + world_up;
	if (ImGui::IsKeyDown(ImGuiKey_Q)) move = move - world_up;

	move = math::normalize(move);

	const float boost = ImGui::IsKeyDown(ImGuiKey_LeftShift) ? 3.0f : 1.0f;
	const math::Vec3 delta = move * (camera.move_speed * boost * float(dt));

	camera.position[0] += delta.x;
	camera.position[1] += delta.y;
	camera.position[2] += delta.z;
}


math::Vec3 objectPosition(int index) {
	const math::Mat4& m = object_matrices[size_t(index)];
	return {m.at(0, 3), m.at(1, 3), m.at(2, 3)};
}

bool validObject(int index) {
	return index >= 0 && index < int(max_objects);
}


math::Vec3 lightPosition(const float base[3], const LightMotion& motion) {
	math::Vec3 position = {base[0], base[1], base[2]};

	if (validObject(motion.attach_to)) {
		position = position + objectPosition(motion.attach_to);
	}

	if (motion.orbit) {
		const float angle = float(animation_time) * motion.orbit_speed + motion.orbit_phase;
		position.x += motion.orbit_radius * std::cos(angle);
		position.z += motion.orbit_radius * std::sin(angle);
	}

	return position;
}


math::Vec3 spotDirection(const SpotLightSettings& light, const math::Vec3& position) {
	if (validObject(light.track_object)) {
		const math::Vec3 to_target = objectPosition(light.track_object) - position;
		if (math::length(to_target) > 1.0e-4f) {
			return math::normalize(to_target);
		}
	}

	return math::directionFromAngles(math::radians(light.yaw_deg), math::radians(light.pitch_deg));
}



void markerColor(const float light_color[3], float out[3]) {
	const float brightest = std::max({light_color[0], light_color[1], light_color[2]});
	if (brightest < 1.0e-4f) {
		set3(out, 0.3f, 0.3f, 0.3f);
		return;
	}
	for (int k = 0; k < 3; ++k) {
		out[k] = light_color[k] / brightest;
	}
}


uint32_t pushModel(const math::Mat4& model, const float albedo[3], const float specular[3],
                   float shininess, float emissive_strength, const float uv_scale[2]) {
	if (model_slot_count >= max_model_slots) {
		return UINT32_MAX;
	}

	const uint32_t slot = model_slot_count++;
	ModelUniforms& u = model_uniforms[slot];

	const math::Mat4 normal = math::normalMatrix(model);
	std::memcpy(u.model, model.e, sizeof(u.model));
	std::memcpy(u.normal_matrix, normal.e, sizeof(u.normal_matrix));

	copy3(u.albedo, albedo);
	u.albedo[3] = 1.0f;
	copy3(u.specular, specular);
	u.specular[3] = shininess;
	u.texture_params[0] = uv_scale[0];
	u.texture_params[1] = uv_scale[1];
	u.texture_params[2] = emissive_strength;
	u.texture_params[3] = 0.0f;

	return slot;
}

void pushDraw(PipelineKind pipeline, const GpuMesh& mesh, uint32_t slot,
              uint32_t material = 0, bool effect = false) {
	if (slot != UINT32_MAX) {
		draw_items.push_back({pipeline, &mesh, slot, material, effect});
	}
}


uint32_t pushUnlitModel(const math::Mat4& model, const float color[3]) {
	const float no_specular[3] = {0.0f, 0.0f, 0.0f};
	const float unit_uv[2] = {1.0f, 1.0f};
	return pushModel(model, color, no_specular, 1.0f, 0.0f, unit_uv);
}

void buildFrame() {
	draw_items.clear();
	model_slot_count = 0;

	
	const VkExtent2D extent = graphics::internal::context.swapchain_extent;
	const float aspect = extent.height > 0 ? float(extent.width) / float(extent.height) : 1.0f;

	if (projection.far_plane < projection.near_plane + 1.0f) {
		projection.far_plane = projection.near_plane + 1.0f;
	}

	const CameraBasis basis = cameraBasis(camera);
	const math::Mat4 view = math::viewMatrix(cameraPosition(), basis.right, basis.down, basis.forward);
	const math::Mat4 view_projection = makeProjectionMatrix(aspect) * view; 

	
	for (size_t i = 0; i < max_objects; ++i) {
		object_matrices[i] = makeModelMatrix(objects[i], animation_time);
	}

	
	std::memset(&scene_uniforms, 0, sizeof(scene_uniforms));

	std::memcpy(scene_uniforms.view_projection, view_projection.e, sizeof(scene_uniforms.view_projection));
	copy3(scene_uniforms.camera_position, camera.position);
	copy3(scene_uniforms.ambient_light, ambient_color);

	const math::Vec3 sun = math::directionFromAngles(math::radians(directional_light.yaw_deg),
	                                                 math::radians(directional_light.pitch_deg));
	set3(scene_uniforms.directional_light_direction, sun.x, sun.y, sun.z);

	
	
	const math::Vec3 shadow_target = {0.0f, 0.0f, 6.0f};
	const math::Vec3 shadow_eye = shadow_target - sun * 35.0f;
	const math::Mat4 light_view = math::lookAt(shadow_eye, shadow_target, {0.0f, 1.0f, 0.0f});
	const float shadow_half_size = std::max(shadow_area_size * 0.5f, 1.0f);
	const math::Mat4 light_projection = math::orthographic(-shadow_half_size, shadow_half_size,
	                                                       -shadow_half_size, shadow_half_size,
	                                                       0.1f, 80.0f);
	const math::Mat4 light_view_projection = light_projection * light_view;
	std::memcpy(scene_uniforms.light_view_projection, light_view_projection.e,
	            sizeof(scene_uniforms.light_view_projection));

	const float sun_scale = directional_light.enabled ? directional_light.intensity : 0.0f;
	for (size_t k = 0; k < 3; ++k) {
		scene_uniforms.directional_light_color[k] = directional_light.color[k] * sun_scale;
	}

	
	for (size_t i = 0; i < max_objects; ++i) {
		const SceneObject& o = objects[i];
		if (!o.enabled) {
			continue;
		}

		const uint32_t slot = pushModel(object_matrices[i], o.albedo, o.specular,
		                                o.shininess, o.emissive_strength, o.uv_scale);

		const GpuMesh& mesh = o.mesh == mesh_box
		                          ? box_mesh
		                          : (smooth_shading ? octahedron_smooth : octahedron_flat);

		
		const bool effect = sampling_effect.enabled && int(i) == sampling_effect.object;
		const uint32_t material = uint32_t(std::clamp(o.material, 0, int(materials.size()) - 1));

		pushDraw(pipeline_lit, mesh, slot, material, effect);
		if (show_edges) {
			pushDraw(pipeline_edges, mesh, slot); 
		}
	}

	
	gpu_point_light_count = 0;
	for (const PointLightSettings& light : point_lights) {
		if (!light.enabled || gpu_point_light_count >= max_lights) {
			continue;
		}

		const math::Vec3 position = lightPosition(light.position, light.motion);

		GpuPointLight& gpu = gpu_point_lights[gpu_point_light_count++];
		set3(gpu.position, position.x, position.y, position.z);
		gpu.intensity = light.intensity;
		copy3(gpu.color, light.color);
		gpu.padding = 0.0f;

		if (show_light_markers) {
			float color[3];
			markerColor(light.color, color);
			const math::Mat4 model = math::translation(position.x, position.y, position.z) *
			                         math::scaling(marker_size, marker_size, marker_size);
			pushDraw(pipeline_unlit_triangles, sphere_mesh, pushUnlitModel(model, color));
		}
	}

	
	gpu_spot_light_count = 0;
	for (const SpotLightSettings& light : spot_lights) {
		if (!light.enabled || gpu_spot_light_count >= max_lights) {
			continue;
		}

		const math::Vec3 position = lightPosition(light.position, light.motion);
		const math::Vec3 direction = spotDirection(light, position);

		GpuSpotLight& gpu = gpu_spot_lights[gpu_spot_light_count++];
		set3(gpu.position, position.x, position.y, position.z);
		gpu.intensity = light.intensity;
		copy3(gpu.color, light.color);
		set3(gpu.direction, direction.x, direction.y, direction.z);
		
		gpu.inner_cos = std::cos(math::radians(light.inner_deg));
		gpu.outer_cos = std::cos(math::radians(light.outer_deg));

		const math::Mat4 aim = math::translation(position.x, position.y, position.z) *
		                       math::rotationFromZ(direction);

		if (show_light_markers) {
			
			float color[3];
			markerColor(light.color, color);
			const float side = 2.0f * marker_size;
			const math::Mat4 model = aim * math::scaling(side, side, side);
			pushDraw(pipeline_unlit_triangles, box_mesh, pushUnlitModel(model, color));
		}

		if (show_spot_cones) {
			
			
			const float white[3] = {1.0f, 1.0f, 1.0f};
			const float grey[3] = {0.55f, 0.55f, 0.55f};
			const float angles[2] = {light.outer_deg, light.inner_deg};

			for (int c = 0; c < 2; ++c) {
				const float radius = spot_cone_length * std::tan(math::radians(angles[c]));
				const math::Mat4 model = aim * math::scaling(radius, radius, spot_cone_length);
				pushDraw(pipeline_unlit_lines, cone_mesh, pushUnlitModel(model, c == 0 ? white : grey));
			}
		}
	}

	scene_uniforms.point_light_count = gpu_point_light_count;
	scene_uniforms.spot_light_count = gpu_spot_light_count;
}


bool objectCombo(const char* label, int& object_index) {
	int item = object_index + 1;
	const bool changed = ImGui::Combo(label, &item, object_names_with_none);
	object_index = item - 1;
	return changed;
}


bool materialCombo(const char* label, int& material_index) {
	material_index = std::clamp(material_index, 0, int(materials.size()) - 1);

	bool changed = false;
	if (ImGui::BeginCombo(label, materials[size_t(material_index)].name.c_str())) {
		for (size_t i = 0; i < materials.size(); ++i) {
			const bool selected = int(i) == material_index;
			if (ImGui::Selectable(materials[i].name.c_str(), selected)) {
				material_index = int(i);
				changed = true;
			}
			if (selected) {
				ImGui::SetItemDefaultFocus();
			}
		}
		ImGui::EndCombo();
	}
	return changed;
}

void drawMotionUI(LightMotion& motion) {
	objectCombo("Attach to", motion.attach_to);
	ImGui::Checkbox("Orbit", &motion.orbit);
	if (motion.orbit) {
		ImGui::SliderFloat("Orbit radius", &motion.orbit_radius, 0.0f, 10.0f);
		ImGui::SliderFloat("Orbit speed (rad/s)", &motion.orbit_speed, -5.0f, 5.0f);
		ImGui::SliderFloat("Orbit phase", &motion.orbit_phase, 0.0f, 2.0f * math::pi);
	}
}

void drawSceneWindow() {
	const ImVec2 display = ImGui::GetIO().DisplaySize;

	ImGui::SetNextWindowPos(ImVec2(10.0f, 10.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(390.0f, std::min(display.y - 20.0f, 700.0f)), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 2: Scene");

	ImGui::Text("%.1f FPS", double(ImGui::GetIO().Framerate));

	
	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position (Y down)", camera.position, 0.02f);
		ImGui::SliderFloat("Yaw (deg)", &camera.yaw_deg, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch (deg, + is up)", &camera.pitch_deg, -89.0f, 89.0f);
		ImGui::SliderFloat("Roll (deg)", &camera.roll_deg, -180.0f, 180.0f);

		if (projection.perspective) {
			ImGui::SliderFloat("Vertical FOV (deg)", &projection.fov_deg, 20.0f, 120.0f);
		}

		ImGui::SliderFloat("Move speed", &camera.move_speed, 0.5f, 20.0f);
		ImGui::SliderFloat("Mouse sensitivity", &camera.mouse_sensitivity, 0.02f, 0.5f);

		if (ImGui::Button("Reset camera")) {
			camera = Camera();
		}
		ImGui::TextDisabled("WASD / QE (+Shift) move, hold the right mouse button to look");
	}

	
	if (ImGui::CollapsingHeader("Projection")) {
		if (ImGui::RadioButton("Perspective", projection.perspective)) {
			projection.perspective = true;
		}
		ImGui::SameLine();
		if (ImGui::RadioButton("Orthographic", !projection.perspective)) {
			projection.perspective = false;
		}

		if (!projection.perspective) {
			ImGui::SliderFloat("View height", &projection.ortho_height, 1.0f, 30.0f);
		}

		ImGui::SliderFloat("Near", &projection.near_plane, 0.01f, 5.0f, "%.2f");
		ImGui::SliderFloat("Far", &projection.far_plane, 10.0f, 200.0f, "%.0f");
	}

	
	if (ImGui::CollapsingHeader("Animation")) {
		if (ImGui::Button(animation_playing ? "Pause" : "Play")) {
			animation_playing = !animation_playing;
		}
		ImGui::SameLine();
		if (ImGui::Button("Restart")) {
			animation_time = 0.0;
		}
		ImGui::SliderFloat("Speed", &animation_speed, 0.0f, 5.0f, "%.2fx");
		ImGui::TextDisabled("Orbiting lights use the same clock");
	}

	
	if (ImGui::CollapsingHeader("Display")) {
		ImGui::Checkbox("Show edges", &show_edges);
		ImGui::Checkbox("Smooth shading (octahedra)", &smooth_shading);
		ImGui::Checkbox("Show light markers", &show_light_markers);
		ImGui::Checkbox("Show spot light cones", &show_spot_cones);
		ImGui::SliderFloat("Marker size", &marker_size, 0.02f, 0.5f);
	}

	
	ImGui::Separator();
	ImGui::Combo("Object", &selected_object, object_names, int(max_objects));
	SceneObject& o = objects[size_t(selected_object)];

	ImGui::Checkbox("Enabled", &o.enabled);
	ImGui::SameLine();
	if (ImGui::Button("Reset object")) {
		resetObject(selected_object);
	}

	if (ImGui::CollapsingHeader("Transform", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position (Y down)", o.position, 0.02f);
		ImGui::DragFloat3("Rotation (deg)", o.rotation_deg, 0.5f);
		ImGui::DragFloat3("Scale", o.scale, 0.01f, 0.05f, 40.0f);

		float uniform_scale = (o.scale[0] + o.scale[1] + o.scale[2]) / 3.0f;
		if (ImGui::SliderFloat("Uniform scale", &uniform_scale, 0.05f, 4.0f)) {
			o.scale[0] = o.scale[1] = o.scale[2] = uniform_scale;
		}
	}

	
	if (ImGui::CollapsingHeader("Material", ImGuiTreeNodeFlags_DefaultOpen)) {
		materialCombo("Texture", o.material);

		const Material& material = materials[size_t(o.material)];
		const gpu::Texture& albedo_texture = textures[size_t(material.albedo)];
		ImGui::TextDisabled("albedo %ux%u, %u mip levels | specular map: %s | emissive map: %s",
		                    albedo_texture.width, albedo_texture.height, albedo_texture.mip_levels,
		                    material.specular == 1 ? "no" : "yes", material.emissive == 1 ? "no" : "yes");

		ImGui::ColorEdit3("Albedo tint", o.albedo);
		ImGui::ColorEdit3("Specular tint", o.specular);
		ImGui::SliderFloat("Shininess", &o.shininess, 1.0f, 1024.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
		ImGui::SliderFloat("Emissive strength", &o.emissive_strength, 0.0f, 5.0f);
		ImGui::DragFloat2("UV scale (tiling)", o.uv_scale, 0.05f, 0.1f, 50.0f);
		ImGui::TextDisabled("Diffuse = albedo texture * tint; highlight = specular texture * tint");
	}

	
	if (ImGui::CollapsingHeader("Trajectory")) {
		ImGui::Checkbox("Animate this object", &o.animated);
		ImGui::Combo("Type", &o.trajectory, trajectory_names,
		             int(sizeof(trajectory_names) / sizeof(trajectory_names[0])));
		ImGui::SliderFloat("Radius (XY)", &o.radius, 0.0f, 4.0f);
		ImGui::SliderFloat("Depth (Z)", &o.depth, 0.0f, 3.0f);
		ImGui::SliderFloat("Spin (deg/s)", &o.spin_deg, -360.0f, 360.0f);
		ImGui::SliderFloat("Phase", &o.phase, 0.0f, 2.0f * math::pi);
	}

	ImGui::End();
}

void drawTexturesWindow() {
	ImGui::SetNextWindowPos(ImVec2(410.0f, 10.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(390.0f, 520.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 3: Textures");

	
	if (ImGui::CollapsingHeader("Sampler", ImGuiTreeNodeFlags_DefaultOpen)) {
		SamplerSettings& sampler_ui = sampler_settings;

		const char* const filters[] = {"Nearest", "Linear"};
		const char* const mipmaps[] = {"Off (finest level only)", "Nearest level", "Linear (trilinear)"};
		const char* const addresses[] = {"Repeat", "Mirrored repeat", "Clamp to edge", "Clamp to border (black)"};

		bool changed = false;
		changed |= ImGui::Combo("Magnification", &sampler_ui.mag_filter, filters, 2);
		changed |= ImGui::Combo("Minification", &sampler_ui.min_filter, filters, 2);
		changed |= ImGui::Combo("Mip maps", &sampler_ui.mipmap, mipmaps, 3);
		changed |= ImGui::SliderInt("Anisotropy", &sampler_ui.anisotropy, 1, std::max(int(max_anisotropy_limit), 1));
		changed |= ImGui::Combo("Address mode", &sampler_ui.address, addresses, 4);
		changed |= ImGui::SliderFloat("LOD bias", &sampler_ui.lod_bias, -2.0f, 4.0f);

		if (changed) {
			sampler_dirty = true; 
		}

		ImGui::TextDisabled("Look at the floor from a low angle: mip maps remove the shimmering,");
		ImGui::TextDisabled("anisotropy keeps the far planks sharp. One sampler for all materials.");
	}

	
	if (ImGui::CollapsingHeader("Non-trivial sampling", ImGuiTreeNodeFlags_DefaultOpen)) {
		SamplingEffect& e = sampling_effect;

		ImGui::Checkbox("Enabled##effect", &e.enabled);
		ImGui::Combo("Object##effect", &e.object, object_names, int(max_objects));

		ImGui::Checkbox("Waves: distorted coordinates", &e.waves);
		if (e.waves) {
			ImGui::SliderFloat("Wave amplitude", &e.wave_amplitude, 0.0f, 0.1f, "%.3f");
			ImGui::SliderFloat("Wave frequency", &e.wave_frequency, 1.0f, 60.0f);
		}

		ImGui::Checkbox("Anaglyph: two samples, red / cyan", &e.anaglyph);
		if (e.anaglyph) {
			ImGui::SliderFloat("Stereo shift", &e.anaglyph_shift, 0.0f, 0.1f, "%.3f");
		}

		ImGui::Checkbox("Noisy blur: 16 samples", &e.blur);
		if (e.blur) {
			ImGui::SliderFloat("Blur radius", &e.blur_radius, 0.0f, 0.1f, "%.3f");
		}

		ImGui::Checkbox("Colour modulation", &e.tint);
		if (e.tint) {
			ImGui::SliderFloat("Modulation strength", &e.tint_strength, 0.0f, 1.0f);
		}

		ImGui::SliderFloat("Effect speed", &e.speed, 0.0f, 5.0f);
		ImGui::TextDisabled("All of it depends on time. The flags and the parameters are push constants,");
		ImGui::TextDisabled("they are written into the command buffer for the chosen object only.");
	}

	
	if (ImGui::CollapsingHeader("Loaded materials")) {
		for (const Material& material : materials) {
			const gpu::Texture& albedo_texture = textures[size_t(material.albedo)];
			ImGui::Text("%s: %ux%u%s%s", material.name.c_str(), albedo_texture.width, albedo_texture.height,
			            material.specular != 1 ? " +specular" : "", material.emissive != 1 ? " +emissive" : "");
		}
		ImGui::TextDisabled("Put name_albedo.png (+ name_specular.png, name_emissive.png) into textures/");
	}

	ImGui::End();
}

void drawLightingWindow() {
	const ImVec2 display = ImGui::GetIO().DisplaySize;

	ImGui::SetNextWindowPos(ImVec2(std::max(display.x - 410.0f, 10.0f), 10.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(400.0f, std::min(display.y - 20.0f, 700.0f)), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 2: Lighting");

	
	if (ImGui::CollapsingHeader("Ambient light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient", ambient_color, ImGuiColorEditFlags_Float);
	}

	
	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		DirectionalLight& d = directional_light;
		ImGui::Checkbox("Enabled##directional", &d.enabled);
		ImGui::ColorEdit3("Colour##directional", d.color);
		ImGui::DragFloat("Intensity##directional", &d.intensity, 0.01f, 0.0f, 20.0f, "%.2f");
		ImGui::SliderFloat("Yaw (deg)##directional", &d.yaw_deg, -180.0f, 180.0f);
		ImGui::SliderFloat("Pitch (deg)##directional", &d.pitch_deg, -89.0f, 89.0f);

		const math::Vec3 v = math::directionFromAngles(math::radians(d.yaw_deg), math::radians(d.pitch_deg));
		ImGui::TextDisabled("Rays travel along (%.2f, %.2f, %.2f)", double(v.x), double(v.y), double(v.z));
		ImGui::SliderFloat("Shadow area size", &shadow_area_size, 6.0f, 48.0f, "%.1f units");
		ImGui::SliderFloat("Shadow depth bias", &shadow_depth_bias, 0.0f, 4.0f, "%.2f");
		ImGui::TextDisabled("The shadow map is rendered from the sun every frame");
	}

	
	char title[64];
	std::snprintf(title, sizeof(title), "Point lights (%d / %d)###point_lights",
	              int(point_lights.size()), int(max_lights));
	if (ImGui::CollapsingHeader(title, ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("point_lights");

		ImGui::BeginDisabled(point_lights.size() >= max_lights);
		if (ImGui::Button("Add point light")) {
			PointLightSettings light;
			copy3(light.position, camera.position);
			point_lights.push_back(light);
		}
		ImGui::EndDisabled();

		int remove = -1;
		for (size_t i = 0; i < point_lights.size(); ++i) {
			PointLightSettings& light = point_lights[i];

			ImGui::PushID(int(i));
			char label[48];
			std::snprintf(label, sizeof(label), "Point light #%d%s###node", int(i), light.enabled ? "" : " (off)");

			if (ImGui::TreeNode(label)) {
				ImGui::Checkbox("Enabled", &light.enabled);
				ImGui::SameLine();
				if (ImGui::Button("Remove")) {
					remove = int(i);
				}

				ImGui::DragFloat3(light.motion.attach_to >= 0 ? "Offset" : "Position (Y down)",
				                  light.position, 0.02f);
				ImGui::ColorEdit3("Colour", light.color);
				ImGui::DragFloat("Intensity", &light.intensity, 0.05f, 0.0f, 1000.0f, "%.2f",
				                 ImGuiSliderFlags_Logarithmic);
				drawMotionUI(light.motion);
				ImGui::TreePop();
			}
			ImGui::PopID();
		}

		if (remove >= 0) {
			point_lights.erase(point_lights.begin() + remove);
		}

		ImGui::PopID();
	}

	std::snprintf(title, sizeof(title), "Spot lights (%d / %d)###spot_lights",
	              int(spot_lights.size()), int(max_lights));
	if (ImGui::CollapsingHeader(title, ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::PushID("spot_lights");

		ImGui::BeginDisabled(spot_lights.size() >= max_lights);
		if (ImGui::Button("Add spot light")) {
			SpotLightSettings light;
			copy3(light.position, camera.position);
			spot_lights.push_back(light);
		}
		ImGui::EndDisabled();

		int remove = -1;
		for (size_t i = 0; i < spot_lights.size(); ++i) {
			SpotLightSettings& light = spot_lights[i];

			ImGui::PushID(int(i));
			char label[48];
			std::snprintf(label, sizeof(label), "Spot light #%d%s###node", int(i), light.enabled ? "" : " (off)");

			if (ImGui::TreeNode(label)) {
				ImGui::Checkbox("Enabled", &light.enabled);
				ImGui::SameLine();
				if (ImGui::Button("Remove")) {
					remove = int(i);
				}

				ImGui::DragFloat3(light.motion.attach_to >= 0 ? "Offset" : "Position (Y down)",
				                  light.position, 0.02f);
				ImGui::ColorEdit3("Colour", light.color);
				ImGui::DragFloat("Intensity", &light.intensity, 0.05f, 0.0f, 1000.0f, "%.2f",
				                 ImGuiSliderFlags_Logarithmic);
				drawMotionUI(light.motion);

				objectCombo("Aim at", light.track_object);
				ImGui::BeginDisabled(light.track_object >= 0);
				ImGui::SliderFloat("Yaw (deg)", &light.yaw_deg, -180.0f, 180.0f);
				ImGui::SliderFloat("Pitch (deg, + is up)", &light.pitch_deg, -90.0f, 90.0f);
				ImGui::EndDisabled();

				
				ImGui::SliderFloat("Outer angle (deg)", &light.outer_deg, 1.0f, 80.0f);
				light.inner_deg = std::min(light.inner_deg, light.outer_deg);
				ImGui::SliderFloat("Inner angle (deg)", &light.inner_deg, 0.0f, light.outer_deg);
				ImGui::TextDisabled("Soft edge: between the inner and the outer angle");

				ImGui::TreePop();
			}
			ImGui::PopID();
		}

		if (remove >= 0) {
			spot_lights.erase(spot_lights.begin() + remove);
		}

		ImGui::PopID();
	}

	ImGui::End();
}

} 

bool initialize() {
	auto& context = graphics::internal::context;

	for (uint32_t i = 0; i < max_objects; ++i) {
		objects[i] = makeDefaultObject(i);
	}
	makeDefaultLights();

	if (!gpu::initializeUploader()) {
		destroyResources();
		return false;
	}

	
	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);

	max_anisotropy_limit = std::max(properties.limits.maxSamplerAnisotropy, 1.0f);
	sampler_settings.anisotropy = std::min(sampler_settings.anisotropy, int(max_anisotropy_limit));

	
	
	const VkDeviceSize alignment = std::max<VkDeviceSize>(properties.limits.minUniformBufferOffsetAlignment, 1);
	model_stride = (sizeof(ModelUniforms) + alignment - 1) / alignment * alignment;

	
	
	
	const geometry::Mesh octahedron = geometry::makeOctahedron();
	const geometry::Mesh octahedron_uv = geometry::withOctahedralUVs(geometry::withFlatNormals(octahedron));
	const geometry::Mesh box = geometry::withBoxUVs(geometry::withFlatNormals(geometry::makeBox()));

	if (!createGpuMesh(octahedron_uv, octahedron_flat) ||
	    !createGpuMesh(geometry::withSmoothNormalsByPosition(octahedron_uv), octahedron_smooth) ||
	    !createGpuMesh(box, box_mesh) ||
	    !createGpuMesh(geometry::makeSphere(), sphere_mesh) ||
	    !createGpuMesh(geometry::makeConeLines(), cone_mesh)) {
		std::cerr << "Failed to create geometry buffers\n";
		destroyResources();
		return false;
	}

	
	if (!createMappedBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, scene_buffer) ||
	    !createMappedBuffer(sizeof(GpuPointLight) * max_lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                        point_light_buffer) ||
	    !createMappedBuffer(sizeof(GpuSpotLight) * max_lights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
	                        spot_light_buffer) ||
	    !createMappedBuffer(model_stride * max_model_slots, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, model_buffer)) {
		destroyResources();
		return false;
	}

	
	if (!createMaterials()) {
		std::cerr << "Failed to create the service textures\n";
		destroyResources();
		return false;
	}

	sampler = createSampler(sampler_settings);
	if (sampler == VK_NULL_HANDLE || !createShadowMap()) {
		destroyResources();
		return false;
	}

	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	
	const VkDescriptorSetLayoutBinding model_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	
	const VkDescriptorSetLayoutBinding material_bindings[] = {
		{
			.binding = 0,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
		{
			.binding = 2,
			.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		},
	};

	const VkDescriptorSetLayoutBinding shadow_binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(scene_bindings) / sizeof(scene_bindings[0]),
		.pBindings = scene_bindings,
	};

	const VkDescriptorSetLayoutCreateInfo model_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(model_bindings) / sizeof(model_bindings[0]),
		.pBindings = model_bindings,
	};

	const VkDescriptorSetLayoutCreateInfo material_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = sizeof(material_bindings) / sizeof(material_bindings[0]),
		.pBindings = material_bindings,
	};

	const VkDescriptorSetLayoutCreateInfo shadow_layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &shadow_binding,
	};

	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
	                                &scene_set_layout) != VK_SUCCESS ||
	    vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr,
	                                &model_set_layout) != VK_SUCCESS ||
	    vkCreateDescriptorSetLayout(context.device, &material_layout_info, nullptr,
	                                &material_set_layout) != VK_SUCCESS ||
	    vkCreateDescriptorSetLayout(context.device, &shadow_layout_info, nullptr,
	                                &shadow_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layouts\n";
		destroyResources();
		return false;
	}

	
	const VkDescriptorSetLayout set_layouts[] = {
		scene_set_layout, model_set_layout, material_set_layout, shadow_set_layout
	};

	
	const VkPushConstantRange push_constant_range = {
		.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
		.offset = 0,
		.size = sizeof(SamplingPush),
	};

	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = sizeof(set_layouts) / sizeof(set_layouts[0]),
		.pSetLayouts = set_layouts,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_constant_range,
	};

	if (vkCreatePipelineLayout(context.device, &pipeline_layout_info, nullptr,
	                           &pipeline_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create pipeline layout\n";
		destroyResources();
		return false;
	}

	
	const VkDescriptorPoolSize descriptor_pool_sizes[] = {
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         
			.descriptorCount = 1,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 
			.descriptorCount = 1,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         
			.descriptorCount = 2,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 
			.descriptorCount = 3 * max_materials + 1,
		},
	};

	const VkDescriptorPoolCreateInfo descriptor_pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 3 + max_materials,
		.poolSizeCount = sizeof(descriptor_pool_sizes) / sizeof(descriptor_pool_sizes[0]),
		.pPoolSizes = descriptor_pool_sizes,
	};

	if (vkCreateDescriptorPool(context.device, &descriptor_pool_info, nullptr,
	                           &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		destroyResources();
		return false;
	}

	
	const VkDescriptorSetAllocateInfo scene_set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &scene_set_layout,
	};

	const VkDescriptorSetAllocateInfo model_set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &model_set_layout,
	};

	const VkDescriptorSetAllocateInfo shadow_set_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = &shadow_set_layout,
	};

	std::vector<VkDescriptorSetLayout> material_set_layouts(materials.size(), material_set_layout);
	std::vector<VkDescriptorSet> material_sets(materials.size());

	const VkDescriptorSetAllocateInfo material_sets_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = uint32_t(materials.size()),
		.pSetLayouts = material_set_layouts.data(),
	};

	if (vkAllocateDescriptorSets(context.device, &scene_set_info, &scene_set) != VK_SUCCESS ||
	    vkAllocateDescriptorSets(context.device, &model_set_info, &model_set) != VK_SUCCESS ||
	    vkAllocateDescriptorSets(context.device, &shadow_set_info, &shadow_set) != VK_SUCCESS ||
	    vkAllocateDescriptorSets(context.device, &material_sets_info, material_sets.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor sets\n";
		destroyResources();
		return false;
	}

	for (size_t i = 0; i < materials.size(); ++i) {
		materials[i].set = material_sets[i];
	}

	
	const VkDescriptorBufferInfo scene_infos[] = {
		{.buffer = scene_buffer.buffer, .offset = 0, .range = sizeof(SceneUniforms)},
		{.buffer = point_light_buffer.buffer, .offset = 0, .range = VK_WHOLE_SIZE},
		{.buffer = spot_light_buffer.buffer, .offset = 0, .range = VK_WHOLE_SIZE},
	};

	
	
	const VkDescriptorBufferInfo model_info = {
		.buffer = model_buffer.buffer,
		.offset = 0,
		.range = sizeof(ModelUniforms),
	};

	const VkWriteDescriptorSet writes[] = {
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &scene_infos[0],
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set,
			.dstBinding = 1,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &scene_infos[1],
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set,
			.dstBinding = 2,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.pBufferInfo = &scene_infos[2],
		},
		{
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = model_set,
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
			.pBufferInfo = &model_info,
		},
	};

	vkUpdateDescriptorSets(context.device, sizeof(writes) / sizeof(writes[0]), writes, 0, nullptr);
	writeMaterialDescriptors();

	const VkDescriptorImageInfo shadow_image_info = {
		.sampler = shadow_map_sampler,
		.imageView = shadow_map_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
	};
	const VkWriteDescriptorSet shadow_write = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = shadow_set,
		.dstBinding = 0,
		.dstArrayElement = 0,
		.descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &shadow_image_info,
	};
	vkUpdateDescriptorSets(context.device, 1, &shadow_write, 0, nullptr);

	
	if (!createPipeline("shaders/object.vert.spv", "shaders/object.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, pipelines[pipeline_lit]) ||
	    !createPipeline("shaders/edge.vert.spv", "shaders/edge.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_LINE_LIST, pipelines[pipeline_edges]) ||
	    !createPipeline("shaders/unlit.vert.spv", "shaders/unlit.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, pipelines[pipeline_unlit_triangles]) ||
	    !createPipeline("shaders/unlit.vert.spv", "shaders/unlit.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_LINE_LIST, pipelines[pipeline_unlit_lines]) ||
	    !createShadowPipeline()) {
		destroyResources();
		return false;
	}

	
	for (int i = 0; i < int(max_objects); ++i) {
		objects[size_t(i)].material = findMaterial(objects[size_t(i)].preferred_material);
	}

	return true;
}

void shutdown() {
	auto& context = graphics::internal::context;
	vkQueueWaitIdle(context.graphics_queue);

	destroyResources();
}

void update(double time) {
	double dt = previous_time < 0.0 ? 0.0 : time - previous_time;
	previous_time = time;
	if (dt > 0.1) dt = 0.1;

	if (animation_playing) {
		animation_time += dt * double(animation_speed);
		
		sampling_effect.time += dt * double(animation_speed) * double(sampling_effect.speed);
	}

	updateCameraInput(dt);
	drawSceneWindow();
	drawLightingWindow();
	drawTexturesWindow();
	buildFrame();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;

	if (sampler_dirty) {
		applySamplerSettings();
		sampler_dirty = false;
	}

	uploadToBuffer(scene_buffer, &scene_uniforms, sizeof(SceneUniforms));

	if (gpu_point_light_count > 0) {
		uploadToBuffer(point_light_buffer, gpu_point_lights.data(),
		               sizeof(GpuPointLight) * gpu_point_light_count);
	}
	if (gpu_spot_light_count > 0) {
		uploadToBuffer(spot_light_buffer, gpu_spot_lights.data(),
		               sizeof(GpuSpotLight) * gpu_spot_light_count);
	}

	
	if (model_slot_count > 0) {
		uint8_t* elements = static_cast<uint8_t*>(model_buffer.mapped);
		for (uint32_t i = 0; i < model_slot_count; ++i) {
			std::memcpy(elements + size_t(i) * size_t(model_stride), &model_uniforms[i], sizeof(ModelUniforms));
		}
		vmaFlushAllocation(context.allocator, model_buffer.allocation, 0, VK_WHOLE_SIZE);
	}

	vkResetCommandBuffer(fd.command_buffer, 0);

	const VkCommandBufferBeginInfo begin = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(fd.command_buffer, &begin);

	VkClearValue clear_values[2]{};

	clear_values[0].color.float32[0] = 0.10f;
	clear_values[0].color.float32[1] = 0.11f;
	clear_values[0].color.float32[2] = 0.14f;
	clear_values[0].color.float32[3] = 1.0f;

	clear_values[1].depthStencil.depth = 1.0f;
	clear_values[1].depthStencil.stencil = 0;

	const VkImageMemoryBarrier shadow_to_depth = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = shadow_map_initialized ? VK_ACCESS_SHADER_READ_BIT : 0,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
		                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = shadow_map_initialized ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
		                                    : VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_map_image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(fd.command_buffer,
	                     shadow_map_initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
	                                            : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
	                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &shadow_to_depth);

	
	
	const VkRenderingAttachmentInfo shadow_depth_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_map_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = {.depthStencil = {.depth = 1.0f, .stencil = 0}},
	};
	const VkRenderingInfo shadow_rendering_info = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {.extent = {shadow_map_size, shadow_map_size}},
		.layerCount = 1,
		.colorAttachmentCount = 0,
		.pColorAttachments = nullptr,
		.pDepthAttachment = &shadow_depth_attachment,
	};

	vkCmdBeginRendering(fd.command_buffer, &shadow_rendering_info);

	const VkViewport shadow_viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(shadow_map_size),
		.height = float(shadow_map_size),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D shadow_scissor = {.extent = {shadow_map_size, shadow_map_size}};
	vkCmdSetViewport(fd.command_buffer, 0, 1, &shadow_viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &shadow_scissor);
	vkCmdSetDepthBias(fd.command_buffer, shadow_depth_bias, 0.0f, shadow_depth_bias * 1.5f);
	vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        pipeline_layout, 0, 1, &scene_set, 0, nullptr);

	
	
	for (const DrawItem& item : draw_items) {
		if (item.pipeline != pipeline_lit || item.mesh->index_count == 0) {
			continue;
		}

		const VkDeviceSize vertex_buffer_offset = 0;
		vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &item.mesh->vertices.buffer,
		                       &vertex_buffer_offset);
		vkCmdBindIndexBuffer(fd.command_buffer, item.mesh->indices.buffer, 0, VK_INDEX_TYPE_UINT32);
		const uint32_t dynamic_offset = uint32_t(VkDeviceSize(item.slot) * model_stride);
		vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
		                        pipeline_layout, 1, 1, &model_set, 1, &dynamic_offset);
		vkCmdDrawIndexed(fd.command_buffer, item.mesh->index_count, 1, 0, 0, 0);
	}

	vkCmdEndRendering(fd.command_buffer);

	const VkImageMemoryBarrier shadow_to_sample = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_map_image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
			.baseMipLevel = 0,
			.levelCount = 1,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};
	vkCmdPipelineBarrier(fd.command_buffer,
	                     VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
	                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
	                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
	                     0, 0, nullptr, 0, nullptr, 1, &shadow_to_sample);
	shadow_map_initialized = true;

	const VkRenderPassBeginInfo pass = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.extent = context.swapchain_extent},
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};

	vkCmdBeginRenderPass(fd.command_buffer, &pass, VK_SUBPASS_CONTENTS_INLINE);

	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {.extent = context.swapchain_extent};

	vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        pipeline_layout, 0, 1, &scene_set, 0, nullptr);
	vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
	                        pipeline_layout, 3, 1, &shadow_set, 0, nullptr);

	for (int p = 0; p < pipeline_count; ++p) {
		const bool lines = p == pipeline_edges || p == pipeline_unlit_lines;
		bool pipeline_bound = false;
		int bound_material = -1;

		for (const DrawItem& item : draw_items) {
			if (int(item.pipeline) != p) {
				continue;
			}

			const Buffer& index_buffer = lines ? item.mesh->edges : item.mesh->indices;
			const uint32_t index_count = lines ? item.mesh->edge_index_count : item.mesh->index_count;
			if (index_count == 0) {
				continue; 
			}

			if (!pipeline_bound) {
				vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelines[size_t(p)]);
				pipeline_bound = true;
			}

			const VkDeviceSize vertex_buffer_offset = 0;
			vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &item.mesh->vertices.buffer,
			                       &vertex_buffer_offset);
			vkCmdBindIndexBuffer(fd.command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT32);

			
			
			const uint32_t dynamic_offset = uint32_t(VkDeviceSize(item.slot) * model_stride);
			vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
			                        pipeline_layout, 1, 1, &model_set, 1, &dynamic_offset);

			if (p == pipeline_lit) {
				
				if (int(item.material) != bound_material) {
					vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
					                        pipeline_layout, 2, 1, &materials[item.material].set, 0, nullptr);
					bound_material = int(item.material);
				}

				
				
				const SamplingPush push = makeSamplingPush(item.effect);
				vkCmdPushConstants(fd.command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT,
				                   0, sizeof(push), &push);
			}

			vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
		}
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} 
