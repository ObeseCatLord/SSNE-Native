// Vulkan renderer for recorded GX frames: the flat image for the window and, in one multiview pass, both eyes of a
// headset. Vulkan 1.3 (dynamic rendering, synchronization2) with multiview; loaded at runtime. Render thread only.
#pragma once
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "ssne/gx_gpu.h"
#include "ssne/vr.h"

namespace ssne {

namespace gx { struct GpuFrame; }

struct VkrInit {
    std::vector<const char*> instance_extensions, device_extensions;  // needed by the window / OpenXR
    // OpenXR creates the instance and device itself (xrCreateVulkanInstanceKHR ...); empty: done here.
    std::function<VkResult(PFN_vkGetInstanceProcAddr, const VkInstanceCreateInfo*, VkInstance*)> create_instance;
    std::function<VkPhysicalDevice(VkInstance)> pick_device;
    std::function<VkResult(PFN_vkGetInstanceProcAddr, VkPhysicalDevice, const VkDeviceCreateInfo*, VkDevice*)> create_device;
    std::string cache_dir;       // compiled shaders and pipelines (empty: not kept)
    bool sync_pipelines = false; // wait for every pipeline instead of skipping draws while it compiles (tests)
    int device_index = -1;       // -1: a discrete GPU if there is one
};
struct VkrContext {
    PFN_vkGetInstanceProcAddr get_proc = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    bool shading_rate = false;   // foveation with a shading rate image is available
};
bool vkr_init(const VkrInit& init, std::string& err);
void vkr_shutdown();
bool vkr_ready();
const VkrContext& vkr_context();

struct VkrSettings {
    double sx = 2, sy = 2;       // internal pixels per EFB pixel of the flat image
    int msaa = 1;
    bool fxaa = false, smooth = false, side_fill = true;
    int aniso = 1;
};
void vkr_set(const VkrSettings& s);
int vkr_max_msaa();
int vkr_max_aniso();

// Command recording: everything between begin and end goes into one submission.
bool vkr_begin();                // false: device lost
VkCommandBuffer vkr_cmd();
void vkr_end(VkSemaphore wait = VK_NULL_HANDLE, VkSemaphore signal = VK_NULL_HANDLE);
void vkr_wait_idle();

// Frames. The current one can be drawn any number of times.
void vkr_set_frame(std::unique_ptr<gx::GpuFrame> f);  // takes over the frame (uploads; between begin and end)
bool vkr_next_frame();           // the same with the next frame the game recorded; false: none queued
int vkr_frames_queued();
bool vkr_wait_frame(int timeout_ms);
bool vkr_has_frame();
const VrFrameTag& vkr_frame_tag();
void vkr_draw_flat();            // the frame as the game meant it -> vkr_flat_output
struct VkrOutput { VkImageView view; int w, h; uint64_t seq; float wide; VkImageView fill; };  // shader-read layout
VkrOutput vkr_flat_output();
bool vkr_read_flat(std::vector<uint32_t>& rgba, int& w, int& h);                 // outside begin / end
VkSampler vkr_linear_sampler();
VkrOutput vkr_eyes_output();     // the left eye as last drawn (for the window; `view` has a layer per eye)
VkImageView vkr_hud_icons();     // the game's HUD icon texture (512 x 512), if the current frame uses it

// ---- VR views
struct VkrQuad {                 // drawn over the scene (weapon wheel), world as in `VkrEyes::world_from`
    float center[3], right[3], up[3];  // tracking space; right / up: half extents
    VkImageView tex = VK_NULL_HANDLE;  // none: plain color
    float uv[4] = {0, 0, 1, 1};
    float color[4] = {1, 1, 1, 1};
    float round = 0;             // 1: cut to a disc; > 1: a ring whose inner radius is round - 1
    float arc = 1;               // drawn part of the ring, clockwise from the top
    bool premultiplied = false;  // tex has premultiplied alpha
};
// Models of our own (cabins of vehicles, hands), lit and depth tested. Vertices: 16 bytes, see port/models.
struct VkrMesh {
    uint32_t first = 0, count = 0;  // indices
    float place[12] = {};        // model (positions / 4) -> tracking
    float light[3] = {1, 1, 1};
};
void vkr_set_meshes(const void* vertices, size_t bytes, const uint32_t* indices, size_t count);  // the one buffer of them
// All 3x4 matrices are row-major. "Tracking" units are the game's units.
struct VkrEyes {
    int w = 0, h = 0;            // per eye
    float tan[2][4] = {};        // edges of each view: left (< 0), right, up, down (< 0)
    float eye[2][12] = {};       // tracking -> eye
    float scene[12] = {};        // game view -> tracking
    float cockpit[12] = {};      // the same for what belongs to the vehicle the player drives
    bool kept = false;           // draws the frame of vkr_keep_frame instead of the current one
    bool weapon = false;
    float gun[2][12] = {};       // game view -> tracking, for the gun in the left / right hand
    int main_hand = 1;
    // Aim lasers (tracking space): a beam of `length`, and a dot at its end where it meets something (hit; see vkr_trace).
    struct Laser { bool on = false, hit = false; float pos[3] = {}, dir[3] = {}, length = 0; } laser[2];
    float laser_color[4] = {1, 0.1f, 0.1f, 0.9f};
    float laser_size = 0.006f;   // the dot: radius per distance
    float laser_width = 0.0018f; // the beam: radius (never thinner than a pixel)
    const VkrMesh* meshes = nullptr;  // drawn in front of the world, sharing the depth of the game's own cockpit
    int nmeshes = 0;
    float sun[3] = {0, 1, 0};    // tracking: where the light on them comes from
    // The glass of the sniper scope's eyepiece (tracking; right, up: to its edge). It shows the picture last drawn with
    // VkrPanel::scope the way a telescope does: along each eye's line of sight, `edge`: tangent off its axis where it ends.
    struct Lens { bool on = false, bold = false; float center[3] = {}, right[3] = {}, up[3] = {}, edge = 0.55f; } lens;
    const VkrQuad* quads = nullptr;
    int nquads = 0;
    int msaa = 1;
    // Foveation: shading gets coarser away from the gaze (tangents in each eye); inner / outer: radii in tangents.
    bool foveate = false;
    float gaze[2][2] = {};
    float inner = 0.35f, outer = 0.8f;
    VkImage dst = VK_NULL_HANDLE;  // array image with a layer per eye, left in the color attachment layout
    VkImageView dst_view = VK_NULL_HANDLE;  // 2D array view of both layers
    VkFormat dst_format = VK_FORMAT_R8G8B8A8_SRGB;
};
void vkr_draw_eyes(const VkrEyes& e);
// The last frame that could be shown in 3D stays available behind the pause menu. on: it is wanted (else let go).
void vkr_keep_frame(bool on);
bool vkr_has_kept_frame();
struct VkrPanel {                // the HUD into a layer of its own, or the sniper scope's picture (for VkrEyes::lens; dst: optional)
    bool scope = false;
    int w = 0, h = 0;
    float tan[4] = {};           // scope: its view
    float view[12] = {};         // scope: game view -> scope
    bool crosshair = false, visor = false;
    float skip[2][4] = {};       // HUD: parts left out of dst (left, top, right, bottom; 0..1), shown elsewhere (vkr_hud_view)
    VkImage dst = VK_NULL_HANDLE;
    VkImageView dst_view = VK_NULL_HANDLE;
    VkFormat dst_format = VK_FORMAT_R8G8B8A8_SRGB;
};
void vkr_draw_panel(const VkrPanel& p);
VkImageView vkr_hud_view();      // the HUD as last drawn, all of it, for a VkrQuad (premultiplied alpha)
// Distance along a ray (game view space, unit direction) to the first solid surface of the current frame's scene; max: none.
float vkr_trace(const float pos[3], const float dir[3], float max);
bool vkr_has_crosshair();        // the game draws one in this frame
// The flat output (or any view in the shader-read layout) scaled into an image: menus and films on a panel.
// Copies a picture (shader-read layout) into a rectangle of a w x h target (color attachment layout). `uv`: the part of
// the source (left, top, right, bottom). keep: the rest of the target stays, else it becomes `clear`.
struct VkrBlit { VkImageView src, dst; VkFormat format; int w, h; float x0, y0, x1, y1; float uv[4] = {0, 0, 1, 1}; bool opaque = true; };
void vkr_blit(const VkrBlit& b);

VkImageView vkr_texture(int w, int h, const void* rgba);  // RGBA8, row 0 = top; between begin and end
void vkr_free_texture(VkImageView v);  // one made by vkr_texture, when nothing submitted from now on uses it

// Images for tests and mirrors: created here, read back outside begin / end (RGBA8, row 0 = top).
struct VkrImage { VkImage image = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; int w = 0, h = 0, layers = 1; VkFormat format = VK_FORMAT_UNDEFINED; int slot = -1; };
VkrImage vkr_make_image(int w, int h, int layers, VkFormat format);
void vkr_free_image(VkrImage& i);
void vkr_clear_image(VkrImage& i, const float rgba[4]);  // leaves it ready to be drawn to
void vkr_use_image(VkrImage& i, bool sample);  // sample: to be read by shaders, else to be drawn to
bool vkr_read_image(const VkrImage& i, int layer, std::vector<uint32_t>& rgba);

bool vkr_read_eye(int eye, std::vector<uint32_t>& rgba, int& w, int& h);  // as last drawn; outside begin / end

GpuStats vkr_stats();
bool vkr_take_gpu_time(double& total_ms, int& frames);
std::string vkr_info();
bool vkr_progress(int& done, int& total);  // pipelines being compiled

} // namespace ssne
