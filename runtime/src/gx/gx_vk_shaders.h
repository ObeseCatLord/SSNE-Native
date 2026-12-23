// Shaders and pipelines of the Vulkan renderer (gx_vk_shaders.cpp).
#pragma once
#include <atomic>
#include <string>

#include "gx_vk_core.h"

namespace ssne::vk {

extern VkPipelineLayout g_layout;

struct Pipe { std::atomic<VkPipeline> pipe{VK_NULL_HANDLE}; std::atomic<bool> failed{false}; };

// What a pipeline depends on besides the shader setup (appended to its key; no padding).
struct PipeState {
    uint32_t blend;       // PE blend mode bits that matter
    uint8_t dst_alpha;
    uint8_t panel;        // HUD on a transparent layer
    uint8_t stereo;       // both eyes at once
    uint8_t samples;
    uint8_t rate;         // shading rate attachment (foveation)
    uint8_t pad[3];
};

void shaders_init(const std::string& cache_dir, bool sync);
void shaders_shutdown();
void shaders_save();
void shaders_progress(int& done, int& total, int& compiled);

VkPipeline pipeline_for(const std::string& key);   // null while it is being compiled

struct FixedKey {
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    uint32_t mask = 15;
    int32_t targets = 1, samples = 1;
    uint32_t depth = 0, stereo = 0, blend = 0, rate = 0, mesh = 0;   // mesh: 16-byte vertices (VkrMesh); depth, rate: attachments of the pass it is used in
};
VkPipeline fixed_pipeline(const FixedKey& k, const char* vs, const char* fs);

} // namespace ssne::vk
