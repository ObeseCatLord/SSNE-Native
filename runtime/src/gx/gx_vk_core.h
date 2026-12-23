// Vulkan basics for the renderer (gx_vk.cpp): function loading, device, memory, images, submissions, uploads.
#pragma once
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ssne/gx_vk.h"

#define SSNE_VK_INSTANCE_FUNCS(X) \
    X(vkDestroyInstance) X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceProperties2) \
    X(vkGetPhysicalDeviceFeatures2) X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceQueueFamilyProperties) \
    X(vkGetPhysicalDeviceFormatProperties) X(vkEnumerateDeviceExtensionProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr)
#define SSNE_VK_DEVICE_FUNCS(X) \
    X(vkDestroyDevice) X(vkGetDeviceQueue) X(vkDeviceWaitIdle) X(vkQueueSubmit2) X(vkAllocateMemory) X(vkFreeMemory) \
    X(vkMapMemory) X(vkCreateBuffer) X(vkDestroyBuffer) X(vkGetBufferMemoryRequirements) X(vkBindBufferMemory) \
    X(vkCreateImage) X(vkDestroyImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) X(vkCreateImageView) \
    X(vkDestroyImageView) X(vkCreateSampler) X(vkDestroySampler) X(vkCreateSemaphore) X(vkDestroySemaphore) \
    X(vkWaitSemaphores) X(vkGetSemaphoreCounterValue) X(vkCreateCommandPool) X(vkDestroyCommandPool) \
    X(vkResetCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) X(vkEndCommandBuffer) \
    X(vkCreateDescriptorSetLayout) X(vkDestroyDescriptorSetLayout) X(vkCreatePipelineLayout) X(vkDestroyPipelineLayout) \
    X(vkCreateDescriptorPool) X(vkDestroyDescriptorPool) X(vkResetDescriptorPool) X(vkAllocateDescriptorSets) \
    X(vkUpdateDescriptorSets) X(vkCreateShaderModule) X(vkDestroyShaderModule) X(vkCreateGraphicsPipelines) \
    X(vkDestroyPipeline) X(vkCreatePipelineCache) X(vkDestroyPipelineCache) X(vkGetPipelineCacheData) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) X(vkCmdResetQueryPool) X(vkCmdWriteTimestamp2) \
    X(vkCmdPipelineBarrier2) X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdBindPipeline) \
    X(vkCmdBindDescriptorSets) X(vkCmdBindVertexBuffers) X(vkCmdBindIndexBuffer) X(vkCmdSetViewport) X(vkCmdSetScissor) \
    X(vkCmdSetCullMode) X(vkCmdSetDepthTestEnable) X(vkCmdSetDepthWriteEnable) X(vkCmdSetDepthCompareOp) \
    X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCmdClearAttachments) X(vkCmdClearColorImage) X(vkCmdCopyImage) \
    X(vkCmdBlitImage) X(vkCmdResolveImage) X(vkCmdCopyBufferToImage) X(vkCmdCopyImageToBuffer)

namespace ssne::vk {

#define X(f) extern PFN_##f f;
SSNE_VK_INSTANCE_FUNCS(X)
SSNE_VK_DEVICE_FUNCS(X)
#undef X

extern VkrContext g_ctx;
extern VkPhysicalDeviceLimits g_limits;
extern bool g_logic_op, g_dual_source;

struct Mem { VkDeviceMemory mem = VK_NULL_HANDLE; VkDeviceSize off = 0, size = 0; int block = -1; uint8_t* map = nullptr; };
struct Buf { VkBuffer buf = VK_NULL_HANDLE; Mem mem; VkDeviceSize size = 0; };
struct Img {
    VkImage img = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;    // every level and layer, as a 2D array (2D when `flat2d`)
    VkImageView target = VK_NULL_HANDLE;  // level 0, to render to (the same as view for single-level arrays)
    Mem mem;
    int w = 0, h = 0, layers = 1, mips = 1, samples = 1;
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    // what the commands recorded so far left it in
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkPipelineStageFlags2 stage = 0;
    VkAccessFlags2 access = 0;
    explicit operator bool() const { return img != VK_NULL_HANDLE; }
};

bool core_init(const VkrInit& init, std::string& err);
void core_shutdown();

bool create_buffer(Buf& b, VkDeviceSize size, VkBufferUsageFlags usage, bool readback = false);  // host visible, mapped
bool create_image(Img& i, int w, int h, int layers, int mips, int samples, VkFormat fmt, VkImageUsageFlags usage, bool flat2d = false);
void destroy(Buf& b);   // once the commands recorded so far have run
void destroy(Img& i);
void defer(std::function<void()> f);

// Moves an image to a layout for the given use, waiting for what used it before. Not inside rendering.
void use(Img& i, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access, bool discard = false);
void use_sampled(Img& i);
void use_color(Img& i, bool discard = false);
void use_depth(Img& i, bool discard = false);

// The submission being recorded.
extern VkCommandBuffer g_cmd;
extern uint64_t g_submit;       // its number
bool core_begin();
void core_end(VkSemaphore wait, VkSemaphore signal);
bool core_lost();
uint64_t core_done();           // submissions that have finished
bool core_gpu_time(double& ms, int& n);

struct Up { VkBuffer buf; VkDeviceSize off; uint8_t* ptr; VkDescriptorSet uniforms; };
constexpr VkDeviceSize kUniformRange[3] = {1024, 2048, 1024};
Up upload(VkDeviceSize size, VkDeviceSize align);    // memory for this submission
extern VkDescriptorSetLayout g_dsl_uniforms, g_dsl_textures;
VkDescriptorSet texture_set(const VkImageView view[8], const VkSampler smp[8]);

} // namespace ssne::vk
