#include "cabin.h"
#include "video.h"

#include "ssne/runtime.h"

#include <SDL_opengl.h>
#include <SDL_vulkan.h>
#include <imgui.h>
#include <imgui_impl_opengl3.h>
#include <imgui_impl_sdl2.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <unordered_map>

#ifdef SSNE_VULKAN
#include <imgui_impl_vulkan.h>
#endif

namespace port::gfx {

namespace {
bool g_vk = false;
#ifdef SSNE_VULKAN
ssne::VkrSettings g_set;
int g_scale = 2, g_native = 0;
bool g_open = false;        // vkr_begin was called
bool g_skip_flat = false, g_flat_due = false;
double g_max_ms = 0;
bool g_lost = false;

#define SSNE_WINDOW_VK(X) \
    X(vkCreateSwapchainKHR) X(vkDestroySwapchainKHR) X(vkGetSwapchainImagesKHR) X(vkAcquireNextImageKHR) X(vkQueuePresentKHR) \
    X(vkCreateImageView) X(vkDestroyImageView) X(vkCreateSemaphore) X(vkDestroySemaphore) X(vkCreateDescriptorPool) \
    X(vkDestroyDescriptorPool) X(vkCmdBeginRendering) X(vkCmdEndRendering) X(vkCmdPipelineBarrier2) X(vkCmdClearColorImage)
#define X(f) PFN_##f f = nullptr;
SSNE_WINDOW_VK(X)
X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) X(vkGetPhysicalDeviceSurfaceFormatsKHR) X(vkGetPhysicalDeviceSurfacePresentModesKHR)
X(vkGetPhysicalDeviceSurfaceSupportKHR) X(vkDestroySurfaceKHR)
#undef X

VkSurfaceKHR g_surface = VK_NULL_HANDLE;
struct Swapchain {
    VkSwapchainKHR sc = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    int w = 0, h = 0;
    bool sync = true;
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    std::vector<VkSemaphore> done;      // per image: drawn, can be shown
} g_sc;
VkSemaphore g_acquired[4] = {};
int g_acquire = 0;
VkDescriptorPool g_ui_pool = VK_NULL_HANDLE;
ssne::VkrImage g_canvas;

void destroy_swapchain() {
    if (g_sc.sc) ssne::vkr_wait_idle();
    VkDevice d = ssne::vkr_context().device;
    for (VkImageView v : g_sc.views) vkDestroyImageView(d, v, nullptr);
    for (VkSemaphore s : g_sc.done) vkDestroySemaphore(d, s, nullptr);
    if (g_sc.sc) vkDestroySwapchainKHR(d, g_sc.sc, nullptr);
    g_sc = Swapchain{};
}

bool create_swapchain(SDL_Window* win, bool sync) {
    const ssne::VkrContext& c = ssne::vkr_context();
    destroy_swapchain();
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(c.physical, g_surface, &caps) != VK_SUCCESS) return false;
    int w = int(caps.currentExtent.width), h = int(caps.currentExtent.height);
    if (caps.currentExtent.width == 0xFFFFFFFFu) SDL_Vulkan_GetDrawableSize(win, &w, &h);
    if (w <= 0 || h <= 0) return false;  // minimized
    uint32_t n = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(c.physical, g_surface, &n, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(n);
    vkGetPhysicalDeviceSurfaceFormatsKHR(c.physical, g_surface, &n, formats.data());
    if (formats.empty()) return false;
    VkSurfaceFormatKHR pick = formats[0];
    for (const auto& f : formats)
        if ((f.format == VK_FORMAT_B8G8R8A8_UNORM || f.format == VK_FORMAT_R8G8B8A8_UNORM) && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) { pick = f; break; }
    vkGetPhysicalDeviceSurfacePresentModesKHR(c.physical, g_surface, &n, nullptr);
    std::vector<VkPresentModeKHR> modes(n);
    vkGetPhysicalDeviceSurfacePresentModesKHR(c.physical, g_surface, &n, modes.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;  // (always there)
    if (!sync)
        for (VkPresentModeKHR m : {VK_PRESENT_MODE_IMMEDIATE_KHR, VK_PRESENT_MODE_MAILBOX_KHR, VK_PRESENT_MODE_FIFO_RELAXED_KHR})
            if (std::find(modes.begin(), modes.end(), m) != modes.end()) { mode = m; break; }
    VkSwapchainCreateInfoKHR ci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    ci.surface = g_surface;
    ci.minImageCount = std::max(mode == VK_PRESENT_MODE_MAILBOX_KHR ? 3u : 2u, caps.minImageCount);
    if (caps.maxImageCount) ci.minImageCount = std::min(ci.minImageCount, caps.maxImageCount);
    ci.imageFormat = pick.format; ci.imageColorSpace = pick.colorSpace;
    ci.imageExtent = {uint32_t(w), uint32_t(h)};
    ci.imageArrayLayers = 1;
    ci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    ci.preTransform = caps.currentTransform;
    ci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    if (!(caps.supportedCompositeAlpha & ci.compositeAlpha)) ci.compositeAlpha = VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    ci.presentMode = mode;
    ci.clipped = VK_TRUE;
    if (vkCreateSwapchainKHR(c.device, &ci, nullptr, &g_sc.sc) != VK_SUCCESS) { g_sc.sc = VK_NULL_HANDLE; return false; }
    g_sc.format = pick.format; g_sc.w = w; g_sc.h = h; g_sc.sync = sync;
    vkGetSwapchainImagesKHR(c.device, g_sc.sc, &n, nullptr);
    g_sc.images.resize(n);
    vkGetSwapchainImagesKHR(c.device, g_sc.sc, &n, g_sc.images.data());
    for (VkImage i : g_sc.images) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = i; vi.viewType = VK_IMAGE_VIEW_TYPE_2D; vi.format = pick.format;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        VkImageView v = VK_NULL_HANDLE;
        vkCreateImageView(c.device, &vi, nullptr, &v);
        g_sc.views.push_back(v);
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore s = VK_NULL_HANDLE;
        vkCreateSemaphore(c.device, &si, nullptr, &s);
        g_sc.done.push_back(s);
    }
    return true;
}

// The window system took the surface away (a graphics driver restart, some Wayland compositors): make another one.
void renew_surface(SDL_Window* win) {
    const ssne::VkrContext& c = ssne::vkr_context();
    destroy_swapchain();
    ssne::vkr_wait_idle();
    if (g_surface) vkDestroySurfaceKHR(c.instance, g_surface, nullptr);
    g_surface = VK_NULL_HANDLE;
    ssne::log_message("[vulkan] the window's surface was lost: making a new one");
    if (!SDL_Vulkan_CreateSurface(win, c.instance, &g_surface)) { g_surface = VK_NULL_HANDLE; g_lost = true; }
}

void image_barrier(VkImage img, VkImageLayout from, VkImageLayout to, VkAccessFlags2 src, VkAccessFlags2 dst) {
    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
    b.srcAccessMask = src; b.dstAccessMask = dst;
    b.oldLayout = from; b.newLayout = to;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    d.imageMemoryBarrierCount = 1; d.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(ssne::vkr_cmd(), &d);
}

void apply_scale() {
    if (g_native > 0) { g_set.sy = g_native / 448.0; g_set.sx = g_native / 480.0; }
    else g_set.sx = g_set.sy = g_scale;
    ssne::vkr_set(g_set);
}
#endif
bool g_gl_ui = false;
} // namespace

bool vulkan() { return g_vk; }

#ifndef SSNE_VULKAN
#define VK_OR(vk, gl) return gl
#else
#define VK_OR(vk, gl) do { if (g_vk) return vk; return gl; } while (0)

uint32_t window_flags() { return SDL_WINDOW_VULKAN; }
bool lost() { return g_vk && g_lost; }

bool start(SDL_Window* win, ssne::VkrInit init, std::string& err) {
    unsigned n = 0;
    if (!SDL_Vulkan_GetInstanceExtensions(win, &n, nullptr)) { err = std::string("the window has no Vulkan support: ") + SDL_GetError(); return false; }
    std::vector<const char*> ext(n);
    SDL_Vulkan_GetInstanceExtensions(win, &n, ext.data());
    for (const char* e : ext) init.instance_extensions.push_back(e);
    init.device_extensions.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (!ssne::vkr_init(init, err)) return false;
    const ssne::VkrContext& c = ssne::vkr_context();
    bool ok = true;
#define X(f) ok &= (f = reinterpret_cast<PFN_##f>(c.get_proc(c.instance, #f))) != nullptr;
    SSNE_WINDOW_VK(X)
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR) X(vkGetPhysicalDeviceSurfaceFormatsKHR) X(vkGetPhysicalDeviceSurfacePresentModesKHR)
    X(vkGetPhysicalDeviceSurfaceSupportKHR) X(vkDestroySurfaceKHR)
#undef X
    VkBool32 can = VK_FALSE;
    if (!ok) err = "the Vulkan driver lacks window functions";
    else if (!SDL_Vulkan_CreateSurface(win, c.instance, &g_surface)) { err = std::string("SDL_Vulkan_CreateSurface: ") + SDL_GetError(); ok = false; }
    else if (vkGetPhysicalDeviceSurfaceSupportKHR(c.physical, c.queue_family, g_surface, &can) != VK_SUCCESS || !can) { err = "the graphics card can't draw to this window"; ok = false; }
    else if (!create_swapchain(win, true)) { err = "no swapchain for the window"; ok = false; }
    if (!ok) { stop(); return false; }
    for (VkSemaphore& s : g_acquired) {
        VkSemaphoreCreateInfo si{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        vkCreateSemaphore(c.device, &si, nullptr, &s);
    }
    g_vk = true;
    apply_scale();
    return true;
}

void stop() {
    if (!ssne::vkr_ready()) return;
    flush();
    ssne::vkr_wait_idle();
    const ssne::VkrContext c = ssne::vkr_context();
    destroy_swapchain();
    for (VkSemaphore& s : g_acquired) { if (s) vkDestroySemaphore(c.device, s, nullptr); s = VK_NULL_HANDLE; }
    if (g_surface) vkDestroySurfaceKHR(c.instance, g_surface, nullptr);
    g_surface = VK_NULL_HANDLE;
    g_canvas = {};
    g_vk = false;
    port::cabin::forget();
    ssne::vkr_shutdown();
}

void begin() {
    if (g_open || g_lost) return;
    g_open = ssne::vkr_begin();
    if (!g_open) g_lost = true;
}
void flush() {
    if (g_open) ssne::vkr_end();
    g_open = false;
}
void skip_flat(bool on) { g_skip_flat = on; }
bool draw_flat() {
    if (!g_flat_due || !ssne::vkr_has_frame()) return false;
    begin();
    ssne::vkr_draw_flat();
    g_flat_due = false;
    return true;
}

static bool run_vk(int max_frames) {
    bool any = false;
    for (int i = 0; i < max_frames; i++) {
        if (!ssne::vkr_frames_queued()) break;
        const uint64_t t0 = SDL_GetPerformanceCounter();
        begin();
        if (!g_open) return false;
        if (!ssne::vkr_next_frame()) break;
        g_flat_due = true;
        if (!g_skip_flat || !ssne::vkr_frame_tag().valid) draw_flat();
        g_max_ms = std::max(g_max_ms, double(SDL_GetPerformanceCounter() - t0) * 1000.0 / double(SDL_GetPerformanceFrequency()));
        any = true;
    }
    return any;
}

Canvas compose(int w, int h, ImDrawData* ui, bool game_image, bool black) {
    begin();
    if (!g_open || w <= 0 || h <= 0) return {};
    if (g_canvas.w != w || g_canvas.h != h) {
        ssne::vkr_free_image(g_canvas);
        g_canvas = ssne::vkr_make_image(w, h, 1, VK_FORMAT_R8G8B8A8_UNORM);
        if (!g_canvas.view) return {};
    }
    const float clear[4] = {0, 0, 0, black ? 1.f : 0.f};
    ssne::vkr_clear_image(g_canvas, clear);
    if (game_image) {
        const ssne::VkrOutput o = ssne::vkr_flat_output();
        // The GameCube image is 4:3 whatever its line count; widescreen gameplay is shown wider by its factor.
        const float W = float(w), H = float(h), aspect = 4.f / 3.f * std::max(1.f, o.wide);
        float gw = W, gh = W / aspect;
        if (gh > H) { gh = H; gw = H * aspect; }
        ssne::VkrBlit b{};
        b.dst = g_canvas.view; b.format = g_canvas.format; b.w = w; b.h = h;
        b.uv[2] = b.uv[3] = 1; b.opaque = true;
        if (o.fill && gw < W - 1.f && black) {  // 4:3 image on a wider window: its blurred version fills the sides
            const float fh = W * 0.75f, cut = std::max(0.f, (fh - H) * 0.5f / fh);
            b.src = o.fill; b.x0 = 0; b.x1 = W; b.y0 = std::max(0.f, (H - fh) * 0.5f); b.y1 = H - b.y0;
            b.uv[1] = cut; b.uv[3] = 1 - cut;
            ssne::vkr_blit(b);
            b.uv[1] = 0; b.uv[3] = 1;
        }
        b.src = o.view; b.x0 = (W - gw) * 0.5f; b.x1 = b.x0 + gw; b.y0 = (H - gh) * 0.5f; b.y1 = b.y0 + gh;
        ssne::vkr_blit(b);
    }
    if (ui && ui->TotalVtxCount > 0) {
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = g_canvas.view; a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD; a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        VkRenderingInfo i{VK_STRUCTURE_TYPE_RENDERING_INFO};
        i.renderArea = {{0, 0}, {uint32_t(w), uint32_t(h)}};
        i.layerCount = 1; i.colorAttachmentCount = 1; i.pColorAttachments = &a;
        ssne::vkr_use_image(g_canvas, false);  // (after the pictures above)
        vkCmdBeginRendering(ssne::vkr_cmd(), &i);
        ImGui_ImplVulkan_RenderDrawData(ui, ssne::vkr_cmd());
        vkCmdEndRendering(ssne::vkr_cmd());
    }
    ssne::vkr_use_image(g_canvas, true);
    return {g_canvas.view, w, h};
}

void present(SDL_Window* win, VkImageView src, const float uv[4], float aspect, bool sync) {
    begin();
    if (!g_open) return;
    int w = 0, h = 0;
    SDL_Vulkan_GetDrawableSize(win, &w, &h);
    if (!g_sc.sc || g_sc.w != w || g_sc.h != h || g_sc.sync != sync) {
        flush();
        if (!create_swapchain(win, sync)) return;
        begin();
        if (!g_open) return;
    }
    uint32_t idx = 0;
    VkSemaphore got = g_acquired[g_acquire];
    const ssne::VkrContext& c = ssne::vkr_context();
    VkResult r = vkAcquireNextImageKHR(c.device, g_sc.sc, sync ? 1000000000ull : 0, got, VK_NULL_HANDLE, &idx);
    if (r == VK_ERROR_SURFACE_LOST_KHR) { flush(); renew_surface(win); return; }
    if (r == VK_ERROR_OUT_OF_DATE_KHR) { flush(); destroy_swapchain(); return; }
    if (r == VK_ERROR_DEVICE_LOST) g_lost = true;
    if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR) { flush(); return; }  // not ready
    g_acquire = (g_acquire + 1) % 4;
    image_barrier(g_sc.images[idx], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, 0, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);
    ssne::VkrBlit b{};
    b.src = src; b.dst = g_sc.views[idx]; b.format = g_sc.format; b.w = g_sc.w; b.h = g_sc.h;
    const float W = float(g_sc.w), H = float(g_sc.h);
    float pw = W, ph = H;
    if (aspect > 0) { ph = W / aspect; if (ph > H) { ph = H; pw = H * aspect; } }
    b.x0 = (W - pw) * .5f; b.x1 = b.x0 + pw; b.y0 = (H - ph) * .5f; b.y1 = b.y0 + ph;
    {   // black around it
        VkRenderingAttachmentInfo a{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = g_sc.views[idx]; a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR; a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.clearValue.color.float32[3] = 1;
        VkRenderingInfo i{VK_STRUCTURE_TYPE_RENDERING_INFO};
        i.renderArea = {{0, 0}, {uint32_t(g_sc.w), uint32_t(g_sc.h)}};
        i.layerCount = 1; i.colorAttachmentCount = 1; i.pColorAttachments = &a;
        vkCmdBeginRendering(ssne::vkr_cmd(), &i);
        vkCmdEndRendering(ssne::vkr_cmd());
    }
    memcpy(b.uv, uv, 16);
    b.opaque = true;
    ssne::vkr_blit(b);
    image_barrier(g_sc.images[idx], VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT, 0);
    ssne::vkr_end(got, g_sc.done[idx]);
    g_open = false;
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1; pi.pWaitSemaphores = &g_sc.done[idx];
    pi.swapchainCount = 1; pi.pSwapchains = &g_sc.sc; pi.pImageIndices = &idx;
    r = vkQueuePresentKHR(c.queue, &pi);
    if (r == VK_ERROR_SURFACE_LOST_KHR) renew_surface(win);
    else if (r == VK_ERROR_OUT_OF_DATE_KHR || r == VK_SUBOPTIMAL_KHR) {
        // (Suboptimal without a new size, e.g. a rotated screen: keep it.)
        int nw = 0, nh = 0;
        SDL_Vulkan_GetDrawableSize(win, &nw, &nh);
        if (r != VK_SUBOPTIMAL_KHR || nw != g_sc.w || nh != g_sc.h) destroy_swapchain();
    } else if (r == VK_ERROR_DEVICE_LOST) g_lost = true;
}

void save_eye(int eye, const char* bmp) {
    flush();
    std::vector<uint32_t> px;
    int w = 0, h = 0;
    if (!ssne::vkr_read_eye(eye, px, w, h)) return;
    SDL_Surface* sf = SDL_CreateRGBSurfaceWithFormatFrom(px.data(), w, h, 32, w * 4, SDL_PIXELFORMAT_ABGR8888);
    if (sf) { SDL_SaveBMP(sf, bmp); SDL_FreeSurface(sf); }
}

void save_window(const char* bmp) {
    flush();
    std::vector<uint32_t> px;
    if (!ssne::vkr_read_image(g_canvas, 0, px)) return;
    SDL_Surface* sf = SDL_CreateRGBSurfaceWithFormatFrom(px.data(), g_canvas.w, g_canvas.h, 32, g_canvas.w * 4, SDL_PIXELFORMAT_ABGR8888);
    if (sf) { SDL_SaveBMP(sf, bmp); SDL_FreeSurface(sf); }
}
#endif

bool run(int max_frames) { VK_OR(run_vk(max_frames), ssne::gpu_renderer_run(max_frames)); }
bool wait(int ms) { VK_OR(ssne::vkr_wait_frame(ms), ssne::gpu_renderer_wait(ms)); }

Output output() {
#ifdef SSNE_VULKAN
    if (g_vk) {
        const ssne::VkrOutput o = ssne::vkr_flat_output();
        return {o.view != VK_NULL_HANDLE, 0, 0, o.w, o.h, o.seq, o.wide};
    }
#endif
    const ssne::GpuOutput o = ssne::gpu_renderer_output();
    return {o.texture != 0, o.texture, o.fill, o.w, o.h, o.seq, o.wide};
}

void set_scale(int s) {
#ifdef SSNE_VULKAN
    if (g_vk) { g_scale = std::clamp(s, 1, 8); g_native = 0; apply_scale(); return; }
#endif
    ssne::gpu_renderer_set_scale(s);
}
int scale() { VK_OR(g_native > 0 ? std::max(1, int(std::lround(g_set.sy))) : g_scale, ssne::gpu_renderer_scale()); }
void set_native(int h) {
#ifdef SSNE_VULKAN
    if (g_vk) { g_native = std::clamp(h, 224, 448 * 8); apply_scale(); return; }
#endif
    ssne::gpu_renderer_set_native(h);
}
int native() { VK_OR(g_native, ssne::gpu_renderer_native()); }
void set_antialiasing(int m, bool fxaa, bool smooth) {
#ifdef SSNE_VULKAN
    if (g_vk) {
        g_set.msaa = 1;
        while (g_set.msaa * 2 <= std::min(m, ssne::vkr_max_msaa())) g_set.msaa *= 2;
        g_set.fxaa = fxaa; g_set.smooth = smooth;
        apply_scale();
        return;
    }
#endif
    ssne::gpu_renderer_set_antialiasing(m, fxaa, smooth);
}
int msaa() { VK_OR(g_set.msaa, ssne::gpu_renderer_msaa()); }
void set_anisotropy(int l) {
#ifdef SSNE_VULKAN
    if (g_vk) { g_set.aniso = 1; while (g_set.aniso * 2 <= std::min(l, ssne::vkr_max_aniso())) g_set.aniso *= 2; apply_scale(); return; }
#endif
    ssne::gpu_renderer_set_anisotropy(l);
}
int anisotropy() { VK_OR(g_set.aniso, ssne::gpu_renderer_anisotropy()); }
void set_side_fill(bool on) {
#ifdef SSNE_VULKAN
    if (g_vk) { g_set.side_fill = on; apply_scale(); return; }
#endif
    ssne::gpu_renderer_set_side_fill(on);
}
bool read_output(std::vector<uint32_t>& rgba, int& w, int& h) {
#ifdef SSNE_VULKAN
    if (g_vk) { draw_flat(); flush(); return ssne::vkr_read_flat(rgba, w, h); }
#endif
    return ssne::gpu_renderer_read_output(rgba, w, h);
}
std::string info() { VK_OR(ssne::vkr_info(), ssne::gpu_renderer_info()); }
std::string phase() { VK_OR(std::string("Vulkan"), ssne::gpu_renderer_phase()); }
double take_max_frame_ms() {
#ifdef SSNE_VULKAN
    if (g_vk) { double m = g_max_ms; g_max_ms = 0; return m; }
#endif
    return ssne::gpu_renderer_take_max_frame_ms();
}
bool take_gpu_time(double& ms, int& n) { VK_OR(ssne::vkr_take_gpu_time(ms, n), ssne::gpu_renderer_take_gpu_time(ms, n)); }
ssne::GpuStats stats() { VK_OR(ssne::vkr_stats(), ssne::gpu_renderer_stats()); }
bool shader_progress(int& d, int& t) { VK_OR(ssne::vkr_progress(d, t), ssne::gpu_renderer_shader_progress(d, t)); }
void request_dump(const std::string& dir) { if (!g_vk) ssne::gpu_renderer_request_dump(dir); }

void drawable_size(SDL_Window* win, int* w, int* h) {
    if (SDL_GetWindowFlags(win) & SDL_WINDOW_VULKAN) SDL_Vulkan_GetDrawableSize(win, w, h);
    else SDL_GL_GetDrawableSize(win, w, h);
}

// ---------------------------------------------------------------- Dear ImGui

void ui_init(SDL_Window* win, void* gl, const char* glsl) {
#ifdef SSNE_VULKAN
    if (g_vk) {
        const ssne::VkrContext& c = ssne::vkr_context();
        const VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 32};
        VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pi.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        pi.maxSets = 32; pi.poolSizeCount = 1; pi.pPoolSizes = &size;
        vkCreateDescriptorPool(c.device, &pi, nullptr, &g_ui_pool);
        ImGui_ImplSDL2_InitForVulkan(win);
        ImGui_ImplVulkan_LoadFunctions([](const char* name, void*) -> PFN_vkVoidFunction {
            const ssne::VkrContext& x = ssne::vkr_context();
            if (!strcmp(name, "vkGetInstanceProcAddr")) return reinterpret_cast<PFN_vkVoidFunction>(x.get_proc);
            if (!strcmp(name, "vkCmdBeginRenderingKHR")) name = "vkCmdBeginRendering";
            if (!strcmp(name, "vkCmdEndRenderingKHR")) name = "vkCmdEndRendering";
            return x.get_proc(x.instance, name);
        });
        static const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
        ImGui_ImplVulkan_InitInfo i{};
        i.Instance = c.instance; i.PhysicalDevice = c.physical; i.Device = c.device;
        i.QueueFamily = c.queue_family; i.Queue = c.queue;
        i.DescriptorPool = g_ui_pool;
        i.MinImageCount = 2; i.ImageCount = 4;
        i.UseDynamicRendering = true;
        i.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        i.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
        i.PipelineRenderingCreateInfo.pColorAttachmentFormats = &format;
        ImGui_ImplVulkan_Init(&i);
        return;
    }
#endif
    g_gl_ui = true;
    ImGui_ImplSDL2_InitForOpenGL(win, gl);
    ImGui_ImplOpenGL3_Init(glsl);
}
void ui_new_frame() {
#ifdef SSNE_VULKAN
    if (g_vk) { ImGui_ImplVulkan_NewFrame(); ImGui_ImplSDL2_NewFrame(); return; }
#endif
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplSDL2_NewFrame();
}
void ui_rebuild_fonts() {
#ifdef SSNE_VULKAN
    if (g_vk) { flush(); ssne::vkr_wait_idle(); ImGui_ImplVulkan_DestroyFontsTexture(); ImGui_ImplVulkan_CreateFontsTexture(); return; }
#endif
    ImGui_ImplOpenGL3_DestroyFontsTexture();
    ImGui_ImplOpenGL3_CreateFontsTexture();
}
void ui_shutdown() {
#ifdef SSNE_VULKAN
    if (g_vk) {
        flush();
        ssne::vkr_wait_idle();
        ImGui_ImplVulkan_Shutdown();
        vkDestroyDescriptorPool(ssne::vkr_context().device, g_ui_pool, nullptr);
        ImGui_ImplSDL2_Shutdown();
        return;
    }
#endif
    if (g_gl_ui) ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplSDL2_Shutdown();
}

void ui_texture(uint64_t& id, int w, int h, const void* rgba) {
#ifdef SSNE_VULKAN
    if (g_vk) {
        begin();
        static std::unordered_map<uint64_t, VkImageView> views;
        if (id) {  // replaced: the pool has room for 32
            flush();
            ssne::vkr_wait_idle();
            ImGui_ImplVulkan_RemoveTexture(reinterpret_cast<VkDescriptorSet>(uintptr_t(id)));
            begin();
            ssne::vkr_free_texture(views[id]);
            views.erase(id);
        }
        VkImageView v = ssne::vkr_texture(w, h, rgba);
        id = v ? uint64_t(uintptr_t(ImGui_ImplVulkan_AddTexture(ssne::vkr_linear_sampler(), v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL))) : 0;
        if (id) views[id] = v;
        return;
    }
#endif
    GLuint t = GLuint(id);
    if (!t) glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    id = t;
}

} // namespace port::gfx
