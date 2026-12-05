#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#include <imgui.h>

#include "math.hpp"
#include "mesh.hpp"
#include "octahedron.hpp"

namespace application {

namespace {
constexpr uint32_t max_objects = 8;  
constexpr uint32_t max_lights = 16;  
constexpr uint32_t max_model_slots = max_objects + 4 * max_lights;

struct Vertex {
	float position[3];
	float normal[3];
	float color[3];
};

struct SceneUniforms {
	float view_projection[16];             
	float camera_position[3];              
	uint32_t point_light_count;            
	float directional_light_direction[3];  
	uint32_t spot_light_count;             
	float directional_light_color[3];      
	float padding0;                        
	float ambient_light[3];                
	float padding1;                        
};
static_assert(sizeof(SceneUniforms) == 128, "SceneUniforms must match the std140 layout");
static_assert(offsetof(SceneUniforms, camera_position) == 64, "std140 offset");
static_assert(offsetof(SceneUniforms, directional_light_direction) == 80, "std140 offset");
static_assert(offsetof(SceneUniforms, directional_light_color) == 96, "std140 offset");
static_assert(offsetof(SceneUniforms, ambient_light) == 112, "std140 offset");


struct ModelUniforms {
	float model[16];                
	float normal_matrix[16];        
	float albedo[3];                
	float vertex_color_strength;    
	float specular[3];              
	float shininess;                
};
static_assert(sizeof(ModelUniforms) == 160, "ModelUniforms must match the std140 layout");
static_assert(offsetof(ModelUniforms, albedo) == 128, "std140 offset");
static_assert(offsetof(ModelUniforms, specular) == 144, "std140 offset");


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

	float albedo[3] = {1.0f, 1.0f, 1.0f};    
	float specular[3] = {0.6f, 0.6f, 0.6f};  
	float shininess = 64.0f;                 
	
	float vertex_color_strength = 1.0f;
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

std::array<SceneObject, max_objects> objects;
std::array<math::Mat4, max_objects> object_matrices;
int selected_object = 0;

Camera camera;
Projection projection;

float ambient_color[3] = {0.05f, 0.05f, 0.06f};
DirectionalLight directional_light;
std::vector<PointLightSettings> point_lights;
std::vector<SpotLightSettings> spot_lights;

bool animation_playing = true;
float animation_speed = 1.0f;
double animation_time = 0.0; 
double previous_time = -1.0;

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
		break; 
	case 1:
		set3(o.position, -2.6f, -0.6f, 6.0f);
		set3(o.albedo, 1.0f, 0.65f, 0.4f);
		o.trajectory = trajectory_circle;
		o.radius = 0.6f; o.depth = 0.0f;
		o.spin_deg = -60.0f;
		break;
	case 2:
		set3(o.position, 2.6f, 0.6f, 6.0f);
		set3(o.albedo, 0.5f, 0.8f, 1.0f);
		o.trajectory = trajectory_lissajous;
		o.radius = 0.8f; o.depth = 0.8f;
		o.spin_deg = 90.0f;
		break;
	case 3:
		set3(o.position, 0.0f, 2.0f, 7.0f);
		set3(o.albedo, 0.6f, 1.0f, 0.6f);
		o.animated = false;
		set3(o.scale, 0.7f, 0.7f, 0.7f);
		break;

	
	case 4: 
		o.mesh = mesh_box;
		set3(o.position, 0.0f, 3.1f, 5.0f);
		set3(o.scale, 18.0f, 0.2f, 18.0f);
		set3(o.albedo, 0.55f, 0.55f, 0.58f);
		set3(o.specular, 0.25f, 0.25f, 0.25f);
		o.shininess = 24.0f;
		o.vertex_color_strength = 0.0f;
		o.animated = false;
		break;
	case 5: 
		o.mesh = mesh_box;
		set3(o.position, 0.0f, -1.5f, 14.1f);
		set3(o.scale, 18.4f, 9.2f, 0.2f);
		set3(o.albedo, 0.72f, 0.68f, 0.62f);
		set3(o.specular, 0.1f, 0.1f, 0.1f);
		o.shininess = 12.0f;
		o.vertex_color_strength = 0.0f;
		o.animated = false;
		break;
	case 6: 
		o.mesh = mesh_box;
		set3(o.position, -9.1f, -1.5f, 5.0f);
		set3(o.scale, 0.2f, 9.2f, 18.0f);
		set3(o.albedo, 0.75f, 0.35f, 0.35f);
		set3(o.specular, 0.1f, 0.1f, 0.1f);
		o.shininess = 12.0f;
		o.vertex_color_strength = 0.0f;
		o.animated = false;
		break;
	case 7: 
	default:
		o.mesh = mesh_box;
		set3(o.position, 9.1f, -1.5f, 5.0f);
		set3(o.scale, 0.2f, 9.2f, 18.0f);
		set3(o.albedo, 0.35f, 0.55f, 0.78f);
		set3(o.specular, 0.1f, 0.1f, 0.1f);
		o.shininess = 12.0f;
		o.vertex_color_strength = 0.0f;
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

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr; 
};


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


std::array<Buffer, max_model_slots> model_buffers;

VkDescriptorSetLayout scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;
std::array<VkDescriptorSet, max_model_slots> model_sets{};

VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;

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
};



SceneUniforms scene_uniforms;
std::array<GpuPointLight, max_lights> gpu_point_lights;
std::array<GpuSpotLight, max_lights> gpu_spot_lights;
uint32_t gpu_point_light_count = 0;
uint32_t gpu_spot_light_count = 0;
std::array<ModelUniforms, max_model_slots> model_uniforms;
uint32_t model_slot_count = 0;
std::vector<DrawItem> draw_items;


bool createMappedBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.flags = VMA_ALLOCATION_CREATE_MAPPED_BIT |
		         VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
		.usage = VMA_MEMORY_USAGE_AUTO,
	};

	VmaAllocationInfo info{};
	if (vmaCreateBuffer(graphics::internal::context.allocator, &buffer_info, &allocation_info,
	                    &out.buffer, &out.allocation, &info) != VK_SUCCESS) {
		std::cerr << "Failed to create and allocate Vulkan buffer\n";
		return false;
	}

	out.mapped = info.pMappedData;
	return out.mapped != nullptr;
}

bool uploadToBuffer(Buffer& buffer, const void* data, size_t size) {
	std::memcpy(buffer.mapped, data, size);
	
	return vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation,
	                          0, VK_WHOLE_SIZE) == VK_SUCCESS;
}

void destroyBuffer(Buffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
	}
	buffer = {};
}

void destroyGpuMesh(GpuMesh& mesh) {
	destroyBuffer(mesh.edges);
	destroyBuffer(mesh.indices);
	destroyBuffer(mesh.vertices);
	mesh.index_count = 0;
	mesh.edge_index_count = 0;
}

bool createGpuMesh(const geometry::Mesh& mesh, GpuMesh& out) {
	float extent = 1.0e-6f;
	for (const auto& p : mesh.positions) {
		for (size_t k = 0; k < 3; ++k) {
			extent = std::max(extent, std::abs(p[k]));
		}
	}

	std::vector<Vertex> vertices(mesh.positions.size());
	for (size_t i = 0; i < vertices.size(); ++i) {
		for (size_t k = 0; k < 3; ++k) {
			vertices[i].position[k] = mesh.positions[i][k];
			vertices[i].normal[k] = i < mesh.normals.size() ? mesh.normals[i][k] : 0.0f;
			vertices[i].color[k] = 0.5f + 0.5f * mesh.positions[i][k] / extent;
		}
	}

	const VkDeviceSize vertices_size = sizeof(Vertex) * vertices.size();
	if (!createMappedBuffer(vertices_size, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, out.vertices) ||
	    !uploadToBuffer(out.vertices, vertices.data(), size_t(vertices_size))) {
		return false;
	}

	
	if (!mesh.triangles.empty()) {
		const VkDeviceSize size = sizeof(uint32_t) * mesh.triangles.size();
		if (!createMappedBuffer(size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, out.indices) ||
		    !uploadToBuffer(out.indices, mesh.triangles.data(), size_t(size))) {
			return false;
		}
		out.index_count = uint32_t(mesh.triangles.size());
	}

	if (!mesh.edges.empty()) {
		const VkDeviceSize size = sizeof(uint32_t) * mesh.edges.size();
		if (!createMappedBuffer(size, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, out.edges) ||
		    !uploadToBuffer(out.edges, mesh.edges.data(), size_t(size))) {
			return false;
		}
		out.edge_index_count = uint32_t(mesh.edges.size());
	}

	return true;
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
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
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

void destroyResources() {
	auto& context = graphics::internal::context;

	for (VkPipeline& pipeline : pipelines) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);

	
	vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
	vkDestroyDescriptorSetLayout(context.device, model_set_layout, nullptr);
	vkDestroyDescriptorSetLayout(context.device, scene_set_layout, nullptr);

	for (Buffer& b : model_buffers) {
		destroyBuffer(b);
	}
	destroyBuffer(spot_light_buffer);
	destroyBuffer(point_light_buffer);
	destroyBuffer(scene_buffer);

	destroyGpuMesh(cone_mesh);
	destroyGpuMesh(sphere_mesh);
	destroyGpuMesh(box_mesh);
	destroyGpuMesh(octahedron_smooth);
	destroyGpuMesh(octahedron_flat);

	pipeline_layout = VK_NULL_HANDLE;
	descriptor_pool = VK_NULL_HANDLE;
	model_set_layout = VK_NULL_HANDLE;
	scene_set_layout = VK_NULL_HANDLE;
	scene_set = VK_NULL_HANDLE;
	model_sets.fill(VK_NULL_HANDLE);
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
                   float shininess, float vertex_color_strength) {
	if (model_slot_count >= max_model_slots) {
		return UINT32_MAX;
	}

	const uint32_t slot = model_slot_count++;
	ModelUniforms& u = model_uniforms[slot];

	const math::Mat4 normal = math::normalMatrix(model);
	std::memcpy(u.model, model.e, sizeof(u.model));
	std::memcpy(u.normal_matrix, normal.e, sizeof(u.normal_matrix));
	copy3(u.albedo, albedo);
	copy3(u.specular, specular);
	u.shininess = shininess;
	u.vertex_color_strength = vertex_color_strength;

	return slot;
}

void pushDraw(PipelineKind pipeline, const GpuMesh& mesh, uint32_t slot) {
	if (slot != UINT32_MAX) {
		draw_items.push_back({pipeline, &mesh, slot});
	}
}


uint32_t pushUnlitModel(const math::Mat4& model, const float color[3]) {
	const float no_specular[3] = {0.0f, 0.0f, 0.0f};
	return pushModel(model, color, no_specular, 1.0f, 0.0f);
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
		                                o.shininess, o.vertex_color_strength);

		const GpuMesh& mesh = o.mesh == mesh_box
		                          ? box_mesh
		                          : (smooth_shading ? octahedron_smooth : octahedron_flat);

		pushDraw(pipeline_lit, mesh, slot);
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
		o = makeDefaultObject(uint32_t(selected_object));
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
		ImGui::ColorEdit3("Albedo", o.albedo);
		ImGui::ColorEdit3("Specular colour", o.specular);
		ImGui::SliderFloat("Shininess", &o.shininess, 1.0f, 1024.0f, "%.1f", ImGuiSliderFlags_Logarithmic);
		ImGui::SliderFloat("Vertex colour", &o.vertex_color_strength, 0.0f, 1.0f);
		ImGui::TextDisabled("Diffuse colour = albedo * mix(1, vertex colour, amount)");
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

	
	const geometry::Mesh octahedron = geometry::makeOctahedron();

	if (!createGpuMesh(geometry::withFlatNormals(octahedron), octahedron_flat) ||
	    !createGpuMesh(geometry::withSmoothNormals(octahedron), octahedron_smooth) ||
	    !createGpuMesh(geometry::withFlatNormals(geometry::makeBox()), box_mesh) ||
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
	                        spot_light_buffer)) {
		destroyResources();
		return false;
	}

	for (Buffer& b : model_buffers) {
		if (!createMappedBuffer(sizeof(ModelUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, b)) {
			destroyResources();
			return false;
		}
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
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.descriptorCount = 1,
			.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		},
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

	if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
	                                &scene_set_layout) != VK_SUCCESS ||
	    vkCreateDescriptorSetLayout(context.device, &model_layout_info, nullptr,
	                                &model_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor set layouts\n";
		destroyResources();
		return false;
	}

	
	const VkDescriptorSetLayout set_layouts[] = {scene_set_layout, model_set_layout};

	const VkPipelineLayoutCreateInfo pipeline_layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = sizeof(set_layouts) / sizeof(set_layouts[0]),
		.pSetLayouts = set_layouts,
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
			.descriptorCount = 1 + max_model_slots,
		},
		{
			.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
			.descriptorCount = 2,
		},
	};

	const VkDescriptorPoolCreateInfo descriptor_pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1 + max_model_slots,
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

	std::array<VkDescriptorSetLayout, max_model_slots> model_set_layouts;
	model_set_layouts.fill(model_set_layout);

	const VkDescriptorSetAllocateInfo model_sets_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = max_model_slots,
		.pSetLayouts = model_set_layouts.data(),
	};

	if (vkAllocateDescriptorSets(context.device, &scene_set_info, &scene_set) != VK_SUCCESS ||
	    vkAllocateDescriptorSets(context.device, &model_sets_info, model_sets.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor sets\n";
		destroyResources();
		return false;
	}

	
	const VkDescriptorBufferInfo scene_infos[] = {
		{.buffer = scene_buffer.buffer, .offset = 0, .range = sizeof(SceneUniforms)},
		{.buffer = point_light_buffer.buffer, .offset = 0, .range = VK_WHOLE_SIZE},
		{.buffer = spot_light_buffer.buffer, .offset = 0, .range = VK_WHOLE_SIZE},
	};

	const VkDescriptorType scene_types[] = {
		VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
		VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	};

	std::array<VkDescriptorBufferInfo, max_model_slots> model_infos;
	std::array<VkWriteDescriptorSet, 3 + max_model_slots> writes;

	for (uint32_t i = 0; i < 3; ++i) {
		writes[i] = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = scene_set,
			.dstBinding = i,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = scene_types[i],
			.pBufferInfo = &scene_infos[i],
		};
	}

	for (uint32_t i = 0; i < max_model_slots; ++i) {
		model_infos[i] = {
			.buffer = model_buffers[i].buffer,
			.offset = 0,
			.range = sizeof(ModelUniforms),
		};

		writes[3 + i] = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = model_sets[i],
			.dstBinding = 0,
			.dstArrayElement = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &model_infos[i],
		};
	}

	vkUpdateDescriptorSets(context.device, uint32_t(writes.size()), writes.data(), 0, nullptr);

	
	if (!createPipeline("shaders/object.vert.spv", "shaders/object.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, pipelines[pipeline_lit]) ||
	    !createPipeline("shaders/edge.vert.spv", "shaders/edge.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_LINE_LIST, pipelines[pipeline_edges]) ||
	    !createPipeline("shaders/unlit.vert.spv", "shaders/unlit.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, pipelines[pipeline_unlit_triangles]) ||
	    !createPipeline("shaders/unlit.vert.spv", "shaders/unlit.frag.spv",
	                    VK_PRIMITIVE_TOPOLOGY_LINE_LIST, pipelines[pipeline_unlit_lines])) {
		destroyResources();
		return false;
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
	}

	updateCameraInput(dt);

	drawSceneWindow();
	drawLightingWindow();
	buildFrame();
}

void render(const graphics::internal::FrameData& fd) {
	auto& context = graphics::internal::context;
	uploadToBuffer(scene_buffer, &scene_uniforms, sizeof(SceneUniforms));

	if (gpu_point_light_count > 0) {
		uploadToBuffer(point_light_buffer, gpu_point_lights.data(),
		               sizeof(GpuPointLight) * gpu_point_light_count);
	}
	if (gpu_spot_light_count > 0) {
		uploadToBuffer(spot_light_buffer, gpu_spot_lights.data(),
		               sizeof(GpuSpotLight) * gpu_spot_light_count);
	}

	for (uint32_t i = 0; i < model_slot_count; ++i) {
		uploadToBuffer(model_buffers[i], &model_uniforms[i], sizeof(ModelUniforms));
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

	for (int p = 0; p < pipeline_count; ++p) {
		const bool lines = p == pipeline_edges || p == pipeline_unlit_lines;
		bool pipeline_bound = false;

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

			
			vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
			                        pipeline_layout, 1, 1, &model_sets[item.slot], 0, nullptr);

			vkCmdDrawIndexed(fd.command_buffer, index_count, 1, 0, 0, 0);
		}
	}

	vkCmdEndRenderPass(fd.command_buffer);
	vkEndCommandBuffer(fd.command_buffer);
}

} 
