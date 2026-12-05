#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>

#include "graphics_internal.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

namespace gpu {

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr; 
};


inline bool createMappedBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& out) {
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

inline bool uploadToBuffer(Buffer& buffer, const void* data, size_t size) {
	std::memcpy(buffer.mapped, data, size);
	
	return vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation,
	                          0, VK_WHOLE_SIZE) == VK_SUCCESS;
}

inline void destroyBuffer(Buffer& buffer) {
	if (buffer.buffer != VK_NULL_HANDLE) {
		vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
	}
	buffer = {};
}


inline VkCommandPool upload_pool = VK_NULL_HANDLE;
inline VkFence upload_fence = VK_NULL_HANDLE;

inline bool initializeUploader() {
	auto& context = graphics::internal::context;

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, 
		.queueFamilyIndex = context.graphics_queue_index,
	};

	const VkFenceCreateInfo fence_info = {
		.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
	};

	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &upload_pool) != VK_SUCCESS ||
	    vkCreateFence(context.device, &fence_info, nullptr, &upload_fence) != VK_SUCCESS) {
		std::cerr << "Failed to create the pool / fence for uploading data\n";
		return false;
	}

	return true;
}

inline void shutdownUploader() {
	auto& context = graphics::internal::context;

	vkDestroyFence(context.device, upload_fence, nullptr);
	vkDestroyCommandPool(context.device, upload_pool, nullptr);
	upload_fence = VK_NULL_HANDLE;
	upload_pool = VK_NULL_HANDLE;
}

inline VkCommandBuffer beginOneTimeCommands() {
	auto& context = graphics::internal::context;

	const VkCommandBufferAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = upload_pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};

	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(context.device, &allocate_info, &command_buffer) != VK_SUCCESS) {
		return VK_NULL_HANDLE;
	}

	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, 
	};

	if (vkBeginCommandBuffer(command_buffer, &begin_info) != VK_SUCCESS) {
		vkFreeCommandBuffers(context.device, upload_pool, 1, &command_buffer);
		return VK_NULL_HANDLE;
	}

	return command_buffer;
}

inline bool endOneTimeCommands(VkCommandBuffer command_buffer) {
	auto& context = graphics::internal::context;

	bool ok = vkEndCommandBuffer(command_buffer) == VK_SUCCESS;

	if (ok) {
		const VkSubmitInfo submit_info = {
			.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
			.commandBufferCount = 1,
			.pCommandBuffers = &command_buffer,
		};

		ok = vkQueueSubmit(context.graphics_queue, 1, &submit_info, upload_fence) == VK_SUCCESS &&
		     vkWaitForFences(context.device, 1, &upload_fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
		vkResetFences(context.device, 1, &upload_fence);
	}

	vkFreeCommandBuffers(context.device, upload_pool, 1, &command_buffer);
	return ok;
}


inline bool createDeviceLocalBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage,
                                    Buffer& out) {
	auto& context = graphics::internal::context;

	Buffer staging;
	if (!createMappedBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging) ||
	    !uploadToBuffer(staging, data, size_t(size))) {
		destroyBuffer(staging);
		return false;
	}

	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 
	};

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info, &out.buffer,
	                    &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to allocate a buffer in VRAM\n";
		destroyBuffer(staging);
		return false;
	}
	out.mapped = nullptr;

	VkCommandBuffer command_buffer = beginOneTimeCommands();
	if (command_buffer == VK_NULL_HANDLE) {
		destroyBuffer(staging);
		return false;
	}

	const VkBufferCopy region = {.srcOffset = 0, .dstOffset = 0, .size = size};
	vkCmdCopyBuffer(command_buffer, staging.buffer, out.buffer, 1, &region);

	const bool ok = endOneTimeCommands(command_buffer);
	destroyBuffer(staging);
	return ok;
}

struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	uint32_t width = 0;
	uint32_t height = 0;
	uint32_t mip_levels = 1;
	VkFormat format = VK_FORMAT_UNDEFINED;
};

inline void destroyTexture(Texture& texture) {
	auto& context = graphics::internal::context;

	vkDestroyImageView(context.device, texture.view, nullptr);
	if (texture.image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
	}
	texture = {};
}

namespace detail {



inline void transitionImage(VkCommandBuffer command_buffer, VkImage image,
                            uint32_t base_mip, uint32_t level_count,
                            VkImageLayout old_layout, VkImageLayout new_layout,
                            VkAccessFlags src_access, VkAccessFlags dst_access,
                            VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
	const VkImageMemoryBarrier barrier = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = src_access,
		.dstAccessMask = dst_access,
		.oldLayout = old_layout,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = image,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = base_mip,
			.levelCount = level_count,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	vkCmdPipelineBarrier(command_buffer, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

} 


inline bool createTexture(const uint8_t* rgba, uint32_t width, uint32_t height, VkFormat format,
                          bool generate_mips, Texture& out) {
	auto& context = graphics::internal::context;

	
	
	VkFormatProperties format_properties{};
	vkGetPhysicalDeviceFormatProperties(context.physical_device, format, &format_properties);
	const VkFormatFeatureFlags blit_features = VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
	                                           VK_FORMAT_FEATURE_BLIT_SRC_BIT |
	                                           VK_FORMAT_FEATURE_BLIT_DST_BIT;
	const bool can_blit = (format_properties.optimalTilingFeatures & blit_features) == blit_features;

	
	const uint32_t mip_levels = (generate_mips && can_blit)
	                                ? uint32_t(std::bit_width(std::max(width, height)))
	                                : 1u;

	out.width = width;
	out.height = height;
	out.mip_levels = mip_levels;
	out.format = format;

	
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = format,
		.extent = {.width = width, .height = height, .depth = 1},
		.mipLevels = mip_levels,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL, 
		
		.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
		         VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};

	const VmaAllocationCreateInfo allocation_info = {
		.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
	};

	if (vmaCreateImage(context.allocator, &image_info, &allocation_info, &out.image,
	                   &out.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create a texture image\n";
		return false;
	}

	
	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = format,
		.subresourceRange = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.baseMipLevel = 0,
			.levelCount = mip_levels,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
	};

	if (vkCreateImageView(context.device, &view_info, nullptr, &out.view) != VK_SUCCESS) {
		std::cerr << "Failed to create a texture image view\n";
		return false;
	}

	
	const VkDeviceSize pixels_size = VkDeviceSize(width) * height * 4;

	Buffer staging;
	if (!createMappedBuffer(pixels_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging) ||
	    !uploadToBuffer(staging, rgba, size_t(pixels_size))) {
		destroyBuffer(staging);
		return false;
	}

	
	VkCommandBuffer command_buffer = beginOneTimeCommands();
	if (command_buffer == VK_NULL_HANDLE) {
		destroyBuffer(staging);
		return false;
	}

	
	detail::transitionImage(command_buffer, out.image, 0, mip_levels,
	                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
	                        0, VK_ACCESS_TRANSFER_WRITE_BIT,
	                        VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

	
	const VkBufferImageCopy copy_region = {
		.bufferOffset = 0,
		.bufferRowLength = 0,   
		.bufferImageHeight = 0,
		.imageSubresource = {
			.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
			.mipLevel = 0,
			.baseArrayLayer = 0,
			.layerCount = 1,
		},
		.imageOffset = {0, 0, 0},
		.imageExtent = {width, height, 1},
	};
	vkCmdCopyBufferToImage(command_buffer, staging.buffer, out.image,
	                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

	
	
	int32_t level_width = int32_t(width);
	int32_t level_height = int32_t(height);

	for (uint32_t level = 1; level < mip_levels; ++level) {
		
		detail::transitionImage(command_buffer, out.image, level - 1, 1,
		                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
		                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

		const int32_t next_width = std::max(level_width / 2, 1);
		const int32_t next_height = std::max(level_height / 2, 1);

		const VkImageBlit blit = {
			.srcSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = level - 1,
				.baseArrayLayer = 0,
				.layerCount = 1,
			},
			.srcOffsets = {{0, 0, 0}, {level_width, level_height, 1}},
			.dstSubresource = {
				.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
				.mipLevel = level,
				.baseArrayLayer = 0,
				.layerCount = 1,
			},
			.dstOffsets = {{0, 0, 0}, {next_width, next_height, 1}},
		};
		vkCmdBlitImage(command_buffer, out.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
		               out.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);

		
		detail::transitionImage(command_buffer, out.image, level - 1, 1,
		                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		                        VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
		                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

		level_width = next_width;
		level_height = next_height;
	}

	
	detail::transitionImage(command_buffer, out.image, mip_levels - 1, 1,
	                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	                        VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
	                        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

	const bool ok = endOneTimeCommands(command_buffer);
	destroyBuffer(staging);
	return ok;
}


inline bool loadTextureFile(const std::string& path, VkFormat format, Texture& out) {
	int width = 0;
	int height = 0;
	int channels_in_file = 0;

	
	stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels_in_file, 4);
	if (pixels == nullptr) {
		std::cerr << "Failed to load image '" << path << "': " << stbi_failure_reason() << '\n';
		return false;
	}

	const bool ok = createTexture(pixels, uint32_t(width), uint32_t(height), format, true, out);
	stbi_image_free(pixels);
	return ok;
}

inline bool createSolidTexture(uint8_t r, uint8_t g, uint8_t b, VkFormat format, Texture& out) {
	const uint8_t pixel[4] = {r, g, b, 255};
	return createTexture(pixel, 1, 1, format, false, out);
}

} 
