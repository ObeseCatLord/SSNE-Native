// What the port draws with: the OpenGL or the Vulkan renderer behind one set of functions, the window (Vulkan: its
// swapchain) and Dear ImGui's drawing. Vulkan is tried first and is what VR runs on; OpenGL is the fallback.
#pragma once
#include <SDL.h>

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "ssne/gx_gpu.h"
#ifdef SSNE_VULKAN
#include "ssne/gx_vk.h"
#endif

struct ImDrawData;

namespace port::gfx {

bool vulkan();   // the Vulkan renderer is running
bool active();   // a GPU renderer is running (either)

// Renderer functions that work with both (see ssne/gx_gpu.h).
struct Output { bool valid = false; uint32_t gl_texture = 0, gl_fill = 0; int w = 0, h = 0; uint64_t seq = 0; float wide = 1; };
bool run(int max_frames = 2);
bool wait(int timeout_ms);
Output output();
void set_scale(int scale);
int scale();
void set_native(int display_h);
int native();
void set_antialiasing(int msaa, bool fxaa, bool smooth);
int msaa();
void set_anisotropy(int level);
int anisotropy();
void set_side_fill(bool on);
bool read_output(std::vector<uint32_t>& rgba, int& w, int& h);
std::string info();
std::string phase();
double take_max_frame_ms();
bool take_gpu_time(double& ms, int& frames);
ssne::GpuStats stats();
bool shader_progress(int& done, int& total);
void request_dump(const std::string& dir);

void drawable_size(SDL_Window* win, int* w, int* h);

// Dear ImGui.
void ui_init(SDL_Window* win, void* gl_context, const char* glsl);
void ui_new_frame();
void ui_rebuild_fonts();
void ui_shutdown();
// A picture for the menus (save state thumbnails): `id` is 0 for a new one, else replaced.
void ui_texture(uint64_t& id, int w, int h, const void* rgba);

#ifdef SSNE_VULKAN
uint32_t window_flags();
// Starts the Vulkan renderer on a window created with window_flags(). `init` carries what OpenXR needs.
bool start(SDL_Window* win, ssne::VkrInit init, std::string& err);
void stop();
bool lost();             // the graphics device is gone
void begin();            // opens the frame's command list if it isn't
void flush();            // submits what is recorded so far
void skip_flat(bool on); // run() only takes over new frames, without drawing the flat image (VR gameplay)
bool draw_flat();        // draws it now, if there is a frame it wasn't drawn for

// The menus (and the flat game image under them) are put together in a picture of its own, for the window and the
// headset. Transparent where nothing is drawn.
struct Canvas { VkImageView view = VK_NULL_HANDLE; int w = 0, h = 0; };
Canvas compose(int w, int h, ImDrawData* ui, bool game_image, bool black);
// Shows a picture in the window. sync: wait for the display; without it, a window that isn't ready is skipped.
// aspect: the picture keeps this shape, with black around it (0: fills the window).
void present(SDL_Window* win, VkImageView src, const float uv[4], float aspect, bool sync);
void save_eye(int eye, const char* bmp);
void save_window(const char* bmp);  // development: the canvas as an image file
#endif

} // namespace port::gfx
