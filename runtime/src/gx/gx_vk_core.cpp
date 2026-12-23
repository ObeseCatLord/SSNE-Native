// Vulkan basics for the renderer (see gx_vk_core.h).
#include "gx_vk_core.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "ssne/runtime.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ssne::vk {

#define X(f) PFN_##f f;
SSNE_VK_INSTANCE_FUNCS(X)
SSNE_VK_DEVICE_FUNCS(X)
#undef X

VkrContext g_ctx;
VkPhysicalDeviceLimits g_limits{};
bool g_logic_op = false, g_dual_source = false;
VkCommandBuffer g_cmd = VK_NULL_HANDLE;
uint64_t g_submit = 0;
VkDescriptorSetLayout g_dsl_uniforms = VK_NULL_HANDLE, g_dsl_textures = VK_NULL_HANDLE;

namespace {

VkPhysicalDeviceMemoryProperties g_memprops{};
bool g_lost = false;
VkSemaphore g_timeline = VK_NULL_HANDLE;
VkDebugUtilsMessengerEXT g_messenger = VK_NULL_HANDLE;

PFN_vkGetInstanceProcAddr load_loader() {
#ifdef _WIN32
    HMODULE m = LoadLibraryA("vulkan-1.dll");
    return m ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(reinterpret_cast<void*>(GetProcAddress(m, "vkGetInstanceProcAddr"))) : nullptr;
#else
    void* m = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!m) m = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    return m ? reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(m, "vkGetInstanceProcAddr")) : nullptr;
#endif
}

VKAPI_ATTR VkBool32 VKAPI_CALL on_message(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                          const VkDebugUtilsMessengerCallbackDataEXT* d, void*) {
    static int n = 0;
    if (n++ < 60) log_message(std::string("[vulkan] ") + d->pMessage);
    return VK_FALSE;
}

// ---- memory: 64 MB blocks per memory type, buffers and images apart; big resources get their own
constexpr VkDeviceSize kBlock = 64ull << 20;
struct Block {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* map = nullptr;
    uint32_t type = 0;
    bool image = false, own = false;
    std::vector<std::pair<VkDeviceSize, VkDeviceSize>> free;  // offset, size; sorted
};
std::vector<Block> g_blocks;

int new_block(uint32_t type, bool image, VkDeviceSize size, bool own) {
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, size, type};
    Block b;
    if (vkAllocateMemory(g_ctx.device, &ai, nullptr, &b.mem) != VK_SUCCESS) return -1;
    if (g_memprops.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        void* p = nullptr;
        if (vkMapMemory(g_ctx.device, b.mem, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS) b.map = static_cast<uint8_t*>(p);
    }
    b.type = type; b.image = image; b.own = own;
    b.free.push_back({0, size});
    for (size_t i = 0; i < g_blocks.size(); i++)
        if (!g_blocks[i].mem) { g_blocks[i] = std::move(b); return int(i); }
    g_blocks.push_back(std::move(b));
    return int(g_blocks.size() - 1);
}

bool allocate(Mem& out, const VkMemoryRequirements& req, bool image, std::initializer_list<VkMemoryPropertyFlags> prefer) {
    for (VkMemoryPropertyFlags want : prefer)
        for (uint32_t t = 0; t < g_memprops.memoryTypeCount; t++) {
            if (!(req.memoryTypeBits >> t & 1) || (g_memprops.memoryTypes[t].propertyFlags & want) != want) continue;
            auto take = [&](int bi) {
                Block& b = g_blocks[size_t(bi)];
                for (size_t i = 0; i < b.free.size(); i++) {
                    auto [o, s] = b.free[i];
                    VkDeviceSize a = (o + req.alignment - 1) / req.alignment * req.alignment;
                    if (a + req.size > o + s) continue;
                    b.free.erase(b.free.begin() + long(i));
                    if (o + s > a + req.size) b.free.insert(b.free.begin() + long(i), {a + req.size, o + s - a - req.size});
                    if (a > o) b.free.insert(b.free.begin() + long(i), {o, a - o});
                    out = {b.mem, a, req.size, bi, b.map ? b.map + a : nullptr};
                    return true;
                }
                return false;
            };
            const bool own = req.size > kBlock / 4;
            if (!own)
                for (size_t i = 0; i < g_blocks.size(); i++)
                    if (g_blocks[i].mem && !g_blocks[i].own && g_blocks[i].type == t && g_blocks[i].image == image && take(int(i))) return true;
            int bi = new_block(t, image, own ? req.size : kBlock, own);
            if (bi >= 0 && take(bi)) return true;
        }
    log_message("[vulkan] out of memory (" + std::to_string(req.size >> 10) + " KB)");
    return false;
}

void release(Mem& m) {
    if (m.block < 0) return;
    Block& b = g_blocks[size_t(m.block)];
    if (b.own) { vkFreeMemory(g_ctx.device, b.mem, nullptr); b = Block{}; m = Mem{}; return; }
    auto it = std::lower_bound(b.free.begin(), b.free.end(), std::make_pair(m.off, VkDeviceSize(0)));
    it = b.free.insert(it, {m.off, m.size});
    if (it + 1 != b.free.end() && it->first + it->second == (it + 1)->first) { it->second += (it + 1)->second; b.free.erase(it + 1); }
    if (it != b.free.begin() && (it - 1)->first + (it - 1)->second == it->first) { (it - 1)->second += it->second; b.free.erase(it); }
    m = Mem{};
}

// ---- submissions
constexpr int kSlots = 2;
struct Chunk { Buf buf; VkDescriptorSet uniforms = VK_NULL_HANDLE; VkDeviceSize used = 0; };
struct Slot {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint64_t value = 0;
    std::vector<Chunk> chunks;
    size_t chunk = 0;
    std::vector<VkDescriptorPool> dpools;
    size_t dpool = 0;
    std::unordered_map<std::string, VkDescriptorSet> sets;
    VkQueryPool queries = VK_NULL_HANDLE;
    bool timed = false;
} g_slots[kSlots];
int g_slot = 0;
VkDescriptorPool g_uniform_pool = VK_NULL_HANDLE;
struct Garbage { uint64_t at; std::function<void()> f; };
std::vector<Garbage> g_garbage;
double g_gpu_ms = 0;
int g_gpu_n = 0;
bool g_timestamps = false;

void collect(uint64_t done) {
    size_t n = 0;
    while (n < g_garbage.size() && g_garbage[n].at <= done) n++;
    std::vector<Garbage> now(std::make_move_iterator(g_garbage.begin()), std::make_move_iterator(g_garbage.begin() + long(n)));
    g_garbage.erase(g_garbage.begin(), g_garbage.begin() + long(n));
    for (auto& g : now) g.f();
}

bool has_ext(const std::vector<VkExtensionProperties>& l, const char* n) {
    for (auto& e : l) if (!strcmp(e.extensionName, n)) return true;
    return false;
}

} // namespace

bool core_init(const VkrInit& init, std::string& err) {
    g_ctx = {};
    g_lost = false;
    auto gipa = load_loader();
    if (!gipa) { err = "no Vulkan driver found"; return false; }
    g_ctx.get_proc = gipa;
    auto enum_version = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(gipa(nullptr, "vkEnumerateInstanceVersion"));
    uint32_t version = VK_API_VERSION_1_0;
    if (enum_version) enum_version(&version);
    if (version < VK_API_VERSION_1_3) { err = "Vulkan 1.3 is needed"; return false; }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "SSNE-Native", 1, "SSNE-Native", 1, VK_API_VERSION_1_3};
    std::vector<const char*> iext = init.instance_extensions, layers;
    const char* val = getenv("SSNE_VK_VALIDATE");
    const bool validate = val && *val == '1';
    if (validate) { layers.push_back("VK_LAYER_KHRONOS_validation"); iext.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME); }
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = uint32_t(iext.size()); ici.ppEnabledExtensionNames = iext.data();
    ici.enabledLayerCount = uint32_t(layers.size()); ici.ppEnabledLayerNames = layers.data();
    auto create_instance = reinterpret_cast<PFN_vkCreateInstance>(gipa(nullptr, "vkCreateInstance"));
    VkResult r = init.create_instance ? init.create_instance(gipa, &ici, &g_ctx.instance) : create_instance(&ici, nullptr, &g_ctx.instance);
    if (r != VK_SUCCESS) { err = "vkCreateInstance failed (" + std::to_string(r) + ")"; return false; }
#define X(f) f = reinterpret_cast<PFN_##f>(gipa(g_ctx.instance, #f)); if (!f) { err = "missing " #f; return false; }
    SSNE_VK_INSTANCE_FUNCS(X)
#undef X
    if (validate) {
        auto make = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(gipa(g_ctx.instance, "vkCreateDebugUtilsMessengerEXT"));
        VkDebugUtilsMessengerCreateInfoEXT mi{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        mi.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        mi.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT;
        mi.pfnUserCallback = on_message;
        if (make) make(g_ctx.instance, &mi, nullptr, &g_messenger);
    }
    // the GPU
    if (init.pick_device) g_ctx.physical = init.pick_device(g_ctx.instance);
    else {
        uint32_t n = 0;
        vkEnumeratePhysicalDevices(g_ctx.instance, &n, nullptr);
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(g_ctx.instance, &n, devs.data());
        int best = -1;
        for (uint32_t i = 0; i < n; i++) {
            VkPhysicalDeviceProperties p;
            vkGetPhysicalDeviceProperties(devs[i], &p);
            if (p.apiVersion < VK_API_VERSION_1_3) continue;
            int score = p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 3 : p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ? 2 :
                        p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU ? 1 : 0;
            if (init.device_index == int(i)) score = 9;
            if (score > best) { best = score; g_ctx.physical = devs[i]; }
        }
    }
    if (!g_ctx.physical) { err = "no GPU with Vulkan 1.3"; return false; }
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(g_ctx.physical, &props);
    if (props.apiVersion < VK_API_VERSION_1_3) { err = std::string(props.deviceName) + " has no Vulkan 1.3"; return false; }
    g_limits = props.limits;
    vkGetPhysicalDeviceMemoryProperties(g_ctx.physical, &g_memprops);
    uint32_t n = 0;
    vkEnumerateDeviceExtensionProperties(g_ctx.physical, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> exts(n);
    vkEnumerateDeviceExtensionProperties(g_ctx.physical, nullptr, &n, exts.data());
    // features
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR fsr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    const bool fsr_ext = has_ext(exts, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
    if (fsr_ext) f13.pNext = &fsr;
    vkGetPhysicalDeviceFeatures2(g_ctx.physical, &f2);
    const char* missing = !f13.dynamicRendering ? "dynamicRendering" : !f13.synchronization2 ? "synchronization2" :
                          !f12.timelineSemaphore ? "timelineSemaphore" : !f12.uniformBufferStandardLayout ? "uniformBufferStandardLayout" :
                          !f11.multiview ? "multiview" : !f2.features.shaderClipDistance ? "shaderClipDistance" :
                          !f2.features.depthClamp ? "depthClamp" : !f2.features.dualSrcBlend ? "dualSrcBlend" : nullptr;
    if (missing) { err = std::string(props.deviceName) + " lacks the Vulkan feature " + missing; return false; }
    g_logic_op = f2.features.logicOp;
    g_ctx.shading_rate = fsr_ext && fsr.attachmentFragmentShadingRate && fsr.pipelineFragmentShadingRate;
    VkPhysicalDeviceFragmentShadingRateFeaturesKHR ufsr{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR};
    ufsr.pipelineFragmentShadingRate = ufsr.attachmentFragmentShadingRate = VK_TRUE;
    VkPhysicalDeviceVulkan13Features u13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    if (g_ctx.shading_rate) u13.pNext = &ufsr;
    u13.dynamicRendering = u13.synchronization2 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features u12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &u13};
    u12.timelineSemaphore = u12.uniformBufferStandardLayout = VK_TRUE;
    VkPhysicalDeviceVulkan11Features u11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &u12};
    u11.multiview = VK_TRUE;
    VkPhysicalDeviceFeatures2 u2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &u11};
    u2.features.shaderClipDistance = u2.features.depthClamp = u2.features.dualSrcBlend = VK_TRUE;
    u2.features.logicOp = f2.features.logicOp;
    u2.features.samplerAnisotropy = f2.features.samplerAnisotropy;
    if (!f2.features.samplerAnisotropy) g_limits.maxSamplerAnisotropy = 1;
    // one queue for everything
    vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.physical, &n, nullptr);
    std::vector<VkQueueFamilyProperties> fams(n);
    vkGetPhysicalDeviceQueueFamilyProperties(g_ctx.physical, &n, fams.data());
    g_ctx.queue_family = UINT32_MAX;
    for (uint32_t i = 0; i < n; i++)
        if (fams[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { g_ctx.queue_family = i; g_timestamps = fams[i].timestampValidBits >= 32; break; }
    if (g_ctx.queue_family == UINT32_MAX) { err = "no graphics queue"; return false; }
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, g_ctx.queue_family, 1, &prio};
    std::vector<const char*> dext;
    for (const char* e : init.device_extensions) {
        if (!has_ext(exts, e)) { err = std::string(props.deviceName) + " lacks " + e; return false; }
        dext.push_back(e);
    }
    if (g_ctx.shading_rate) dext.push_back(VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME);
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &u2};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qi;
    dci.enabledExtensionCount = uint32_t(dext.size()); dci.ppEnabledExtensionNames = dext.data();
    r = init.create_device ? init.create_device(gipa, g_ctx.physical, &dci, &g_ctx.device) : vkCreateDevice(g_ctx.physical, &dci, nullptr, &g_ctx.device);
    if (r != VK_SUCCESS) { err = "vkCreateDevice failed (" + std::to_string(r) + ")"; return false; }
#define X(f) f = reinterpret_cast<PFN_##f>(vkGetDeviceProcAddr(g_ctx.device, #f)); if (!f) { err = "missing " #f; return false; }
    SSNE_VK_DEVICE_FUNCS(X)
#undef X
    vkGetDeviceQueue(g_ctx.device, g_ctx.queue_family, 0, &g_ctx.queue);
    // submissions
    VkSemaphoreTypeCreateInfo sti{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, nullptr, VK_SEMAPHORE_TYPE_TIMELINE, 0};
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &sti};
    vkCreateSemaphore(g_ctx.device, &sci, nullptr, &g_timeline);
    g_submit = 1;
    for (Slot& s : g_slots) {
        s = Slot{};
        VkCommandPoolCreateInfo cpi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, g_ctx.queue_family};
        vkCreateCommandPool(g_ctx.device, &cpi, nullptr, &s.pool);
        VkCommandBufferAllocateInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, s.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
        vkAllocateCommandBuffers(g_ctx.device, &cbi, &s.cmd);
        VkQueryPoolCreateInfo qpi{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
        if (g_timestamps) vkCreateQueryPool(g_ctx.device, &qpi, nullptr, &s.queries);
    }
    // descriptors: set 0 = three uniform blocks (dynamic offsets), set 1 = eight textures
    const VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkDescriptorSetLayoutBinding ub[3], tb{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    for (uint32_t i = 0; i < 3; i++) ub[i] = {i, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, both, nullptr};
    VkDescriptorSetLayoutCreateInfo dli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 3, ub};
    vkCreateDescriptorSetLayout(g_ctx.device, &dli, nullptr, &g_dsl_uniforms);
    dli.bindingCount = 1; dli.pBindings = &tb;
    vkCreateDescriptorSetLayout(g_ctx.device, &dli, nullptr, &g_dsl_textures);
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 3 * 256};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 256, 1, &ps};
    vkCreateDescriptorPool(g_ctx.device, &dpi, nullptr, &g_uniform_pool);
    return true;
}

bool create_buffer(Buf& b, VkDeviceSize size, VkBufferUsageFlags usage, bool readback) {
    VkBufferCreateInfo ci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, nullptr, 0, size, usage, VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(g_ctx.device, &ci, nullptr, &b.buf) != VK_SUCCESS) return false;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(g_ctx.device, b.buf, &req);
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    bool ok = readback ? allocate(b.mem, req, false, {host | VK_MEMORY_PROPERTY_HOST_CACHED_BIT, host})
                       : allocate(b.mem, req, false, {host | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, host});
    if (!ok) { vkDestroyBuffer(g_ctx.device, b.buf, nullptr); b = Buf{}; return false; }
    vkBindBufferMemory(g_ctx.device, b.buf, b.mem.mem, b.mem.off);
    b.size = size;
    return true;
}

bool create_image(Img& i, int w, int h, int layers, int mips, int samples, VkFormat fmt, VkImageUsageFlags usage, bool flat2d) {
    i = Img{};
    i.w = w; i.h = h; i.layers = layers; i.mips = mips; i.samples = samples; i.fmt = fmt;
    i.aspect = fmt == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D; ci.format = fmt;
    ci.extent = {uint32_t(w), uint32_t(h), 1};
    ci.mipLevels = uint32_t(mips); ci.arrayLayers = uint32_t(layers); ci.samples = VkSampleCountFlagBits(samples);
    ci.usage = usage;
    if (vkCreateImage(g_ctx.device, &ci, nullptr, &i.img) != VK_SUCCESS) { i = Img{}; return false; }
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(g_ctx.device, i.img, &req);
    if (!allocate(i.mem, req, true, {VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0})) { vkDestroyImage(g_ctx.device, i.img, nullptr); i = Img{}; return false; }
    vkBindImageMemory(g_ctx.device, i.img, i.mem.mem, i.mem.off);
    if (!(usage & ~VkImageUsageFlags(VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT))) return true;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = i.img; vi.format = fmt;
    vi.viewType = flat2d ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vi.subresourceRange = {i.aspect, 0, uint32_t(mips), 0, uint32_t(layers)};
    vkCreateImageView(g_ctx.device, &vi, nullptr, &i.view);
    if (mips > 1 || flat2d) {
        vi.subresourceRange.levelCount = 1;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        vkCreateImageView(g_ctx.device, &vi, nullptr, &i.target);
    } else i.target = i.view;
    return true;
}

void defer(std::function<void()> f) { g_garbage.push_back({g_submit, std::move(f)}); }

void destroy(Buf& b) {
    if (!b.buf) return;
    defer([b]() mutable { vkDestroyBuffer(g_ctx.device, b.buf, nullptr); release(b.mem); });
    b = Buf{};
}
void destroy(Img& i) {
    if (!i.img) return;
    defer([i]() mutable {
        if (i.target && i.target != i.view) vkDestroyImageView(g_ctx.device, i.target, nullptr);
        if (i.view) vkDestroyImageView(g_ctx.device, i.view, nullptr);
        vkDestroyImage(g_ctx.device, i.img, nullptr);
        release(i.mem);
    });
    i = Img{};
}

void use(Img& i, VkImageLayout layout, VkPipelineStageFlags2 stage, VkAccessFlags2 access, bool discard) {
    constexpr VkAccessFlags2 kReads = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                      VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR;
    if (i.layout == layout && !((i.access | access) & ~kReads) && (i.stage & stage) == stage) return;
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = i.stage ? i.stage : VK_PIPELINE_STAGE_2_NONE; b.srcAccessMask = i.access & ~kReads;
    b.dstStageMask = stage; b.dstAccessMask = access;
    b.oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : i.layout; b.newLayout = layout;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = i.img;
    b.subresourceRange = {i.aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1; d.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(g_cmd, &d);
    i.layout = layout; i.stage = stage; i.access = access;
}
void use_sampled(Img& i) {
    use(i, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
}
void use_color(Img& i, bool discard) {
    use(i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, discard);
}
void use_depth(Img& i, bool discard) {
    use(i, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL, VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT, discard);
}

bool core_lost() { return g_lost; }
uint64_t core_done() {
    uint64_t v = 0;
    vkGetSemaphoreCounterValue(g_ctx.device, g_timeline, &v);
    return v;
}

bool core_begin() {
    if (g_lost || g_cmd) return !g_lost;
    g_slot = (g_slot + 1) % kSlots;
    Slot& s = g_slots[g_slot];
    if (s.value) {
        VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, nullptr, 0, 1, &g_timeline, &s.value};
        VkResult r = vkWaitSemaphores(g_ctx.device, &wi, 5'000'000'000ull);
        if (r != VK_SUCCESS) { g_lost = true; log_message("[vulkan] the GPU stopped responding (" + std::to_string(r) + ")"); return false; }
        if (s.timed) {
            uint64_t t[2] = {};
            if (vkGetQueryPoolResults(g_ctx.device, s.queries, 0, 2, sizeof(t), t, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS && t[1] > t[0]) {
                g_gpu_ms += double(t[1] - t[0]) * double(g_limits.timestampPeriod) * 1e-6;
                g_gpu_n++;
            }
            s.timed = false;
        }
    }
    collect(core_done());
    vkResetCommandPool(g_ctx.device, s.pool, 0);
    for (auto p : s.dpools) vkResetDescriptorPool(g_ctx.device, p, 0);
    s.dpool = 0;
    s.sets.clear();
    for (auto& c : s.chunks) c.used = 0;
    s.chunk = 0;
    g_cmd = s.cmd;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    vkBeginCommandBuffer(g_cmd, &bi);
    if (s.queries) {
        vkCmdResetQueryPool(g_cmd, s.queries, 0, 2);
        vkCmdWriteTimestamp2(g_cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, s.queries, 0);
    }
    return true;
}

void core_end(VkSemaphore wait, VkSemaphore signal) {
    if (!g_cmd) return;
    Slot& s = g_slots[g_slot];
    if (s.queries) { vkCmdWriteTimestamp2(g_cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, s.queries, 1); s.timed = true; }
    vkEndCommandBuffer(g_cmd);
    VkCommandBufferSubmitInfo ci{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, g_cmd, 0};
    VkSemaphoreSubmitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, wait, 0, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};
    VkSemaphoreSubmitInfo si[2] = {{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, g_timeline, g_submit, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0},
                                   {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, signal, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0}};
    VkSubmitInfo2 sub{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    sub.waitSemaphoreInfoCount = wait ? 1 : 0; sub.pWaitSemaphoreInfos = &wi;
    sub.commandBufferInfoCount = 1; sub.pCommandBufferInfos = &ci;
    sub.signalSemaphoreInfoCount = signal ? 2 : 1; sub.pSignalSemaphoreInfos = si;
    VkResult r = vkQueueSubmit2(g_ctx.queue, 1, &sub, VK_NULL_HANDLE);
    if (r != VK_SUCCESS) { g_lost = true; log_message("[vulkan] vkQueueSubmit2 failed (" + std::to_string(r) + ")"); }
    s.value = g_submit++;
    g_cmd = VK_NULL_HANDLE;
}

bool core_gpu_time(double& ms, int& n) {
    ms = g_gpu_ms; n = g_gpu_n;
    g_gpu_ms = 0; g_gpu_n = 0;
    return g_timestamps;
}

Up upload(VkDeviceSize size, VkDeviceSize align) {
    Slot& s = g_slots[g_slot];
    constexpr VkDeviceSize kChunk = 4ull << 20, kTail = 2048;  // (tail: a uniform block's full range stays inside)
    for (;; s.chunk++) {
        if (s.chunk == s.chunks.size()) {
            Chunk c;
            VkDeviceSize want = std::max(kChunk, size + kTail);
            if (!create_buffer(c.buf, want, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) { g_lost = true; abort(); }
            VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g_uniform_pool, 1, &g_dsl_uniforms};
            if (vkAllocateDescriptorSets(g_ctx.device, &ai, &c.uniforms) == VK_SUCCESS) {
                VkDescriptorBufferInfo bi[3];
                VkWriteDescriptorSet w[3];
                for (uint32_t i = 0; i < 3; i++) {
                    bi[i] = {c.buf.buf, 0, kUniformRange[i]};
                    w[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, c.uniforms, i, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, nullptr, &bi[i], nullptr};
                }
                vkUpdateDescriptorSets(g_ctx.device, 3, w, 0, nullptr);
            }
            s.chunks.push_back(c);
        }
        Chunk& c = s.chunks[s.chunk];
        VkDeviceSize o = (c.used + align - 1) / align * align;
        if (o + size + kTail > c.buf.size) continue;
        c.used = o + size;
        return {c.buf.buf, o, c.buf.mem.map + o, c.uniforms};
    }
}

VkDescriptorSet texture_set(const VkImageView view[8], const VkSampler smp[8]) {
    Slot& s = g_slots[g_slot];
    static std::string key;
    key.assign(reinterpret_cast<const char*>(view), sizeof(VkImageView) * 8);
    key.append(reinterpret_cast<const char*>(smp), sizeof(VkSampler) * 8);
    auto it = s.sets.find(key);
    if (it != s.sets.end()) return it->second;
    VkDescriptorSet set = VK_NULL_HANDLE;
    for (; !set; s.dpool++) {
        if (s.dpool == s.dpools.size()) {
            VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 8 * 512};
            VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 512, 1, &ps};
            VkDescriptorPool p = VK_NULL_HANDLE;
            if (vkCreateDescriptorPool(g_ctx.device, &pi, nullptr, &p) != VK_SUCCESS) { g_lost = true; abort(); }
            s.dpools.push_back(p);
        }
        VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, s.dpools[s.dpool], 1, &g_dsl_textures};
        if (vkAllocateDescriptorSets(g_ctx.device, &ai, &set) == VK_SUCCESS) break;
        set = VK_NULL_HANDLE;
    }
    VkDescriptorImageInfo ii[8];
    for (int i = 0; i < 8; i++) ii[i] = {smp[i], view[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, ii, nullptr, nullptr};
    vkUpdateDescriptorSets(g_ctx.device, 1, &w, 0, nullptr);
    s.sets[key] = set;
    return set;
}

void core_shutdown() {
    if (!g_ctx.device) { if (g_ctx.instance && vkDestroyInstance) vkDestroyInstance(g_ctx.instance, nullptr); g_ctx = {}; return; }
    vkDeviceWaitIdle(g_ctx.device);
    collect(UINT64_MAX);
    for (Slot& s : g_slots) {
        for (auto& c : s.chunks) { vkDestroyBuffer(g_ctx.device, c.buf.buf, nullptr); release(c.buf.mem); }
        for (auto p : s.dpools) vkDestroyDescriptorPool(g_ctx.device, p, nullptr);
        if (s.queries) vkDestroyQueryPool(g_ctx.device, s.queries, nullptr);
        if (s.pool) vkDestroyCommandPool(g_ctx.device, s.pool, nullptr);
        s = Slot{};
    }
    vkDestroyDescriptorPool(g_ctx.device, g_uniform_pool, nullptr);
    vkDestroyDescriptorSetLayout(g_ctx.device, g_dsl_uniforms, nullptr);
    vkDestroyDescriptorSetLayout(g_ctx.device, g_dsl_textures, nullptr);
    vkDestroySemaphore(g_ctx.device, g_timeline, nullptr);
    for (auto& b : g_blocks) if (b.mem) vkFreeMemory(g_ctx.device, b.mem, nullptr);
    g_blocks.clear();
    vkDestroyDevice(g_ctx.device, nullptr);
    if (g_messenger) {
        auto kill = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(g_ctx.get_proc(g_ctx.instance, "vkDestroyDebugUtilsMessengerEXT"));
        if (kill) kill(g_ctx.instance, g_messenger, nullptr);
        g_messenger = VK_NULL_HANDLE;
    }
    vkDestroyInstance(g_ctx.instance, nullptr);
    g_ctx = {};
    g_cmd = VK_NULL_HANDLE;
}

} // namespace ssne::vk
