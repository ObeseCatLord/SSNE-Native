// OpenXR on the Vulkan renderer: runtime, session, frame timing, tracked poses, controller input, eye gaze, haptics and
// layers. Knows nothing about the game (see vr.h for that). Everything runs on the main thread.
#pragma once
#ifdef SSNE_VULKAN
#include <cstdint>
#include <string>
#include <vector>

#include "ssne/gx_vk.h"

namespace port::xr {

struct Pose {
    bool valid = false;
    float q[4] = {0, 0, 0, 1};   // x, y, z, w
    float p[3] = {};             // metres
};
struct Hand {
    bool active = false;
    Pose aim, grip;
    float trigger = 0, stick[2] = {};
    bool squeeze = false, stick_click = false, wheel = false;
};
struct Input {
    bool focused = false;        // the player's input goes to the game (no system menu over it)
    Hand hand[2];                // 0 left, 1 right
    bool reload = false, use = false, jump = false, menu = false, netricsa = false;
    bool gaze_valid = false;
    float gaze[3] = {0, 0, -1};  // direction in the space of the poses
};
struct View { Pose pose; float tan[4] = {-1, 1, 1, -1}; };  // tan: left, right, up, down
struct Frame {
    bool render = false;         // the headset shows this frame
    double dt = 0;               // seconds since the last frame
    float fps = 90;              // the display's rate
    Pose head;
    View view[2];
    Input input;
    bool recentered = false;     // the system's recenter was used
};

// Finds the runtime and a headset; fills in what the Vulkan renderer must create its device with.
// waiting: the runtime is there but not ready yet (SteamVR starting, headset off): trying again later can work.
bool create(ssne::VkrInit& init, bool& waiting, std::string& err);
bool start(std::string& err);    // after vkr_init
void destroy();                  // before the Vulkan device goes
const std::string& controller();       // interaction profiles in use, "left ..., right ..."
bool created();
bool running();                  // frames are wanted (begin_frame can be called)
void poll();                     // events: session state; restarts a lost session
void request_exit();              // development: ends the session as the headset's menu would
bool quit_requested();           // the player closed the game from the headset's menu (cleared by this call)
std::string info();              // "SteamVR/OpenXR 2.7, Steam Frame, 2468 x 2584 per eye, 120 Hz, eye tracking"
bool has_gaze();
void request_rate(float hz);     // display refresh rate nearest to this (0: the runtime's choice)

struct Size { int w = 0, h = 0; };
Size recommended();              // per eye
bool begin_frame(Frame& f);      // waits for the headset; false: no frame now

// Swapchains: pictures for the headset's layers.
struct Target { VkImage image = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; VkFormat format = VK_FORMAT_UNDEFINED; int w = 0, h = 0; };
enum Chain { EYES, HUD, PANEL, CHAINS };
bool acquire(Chain c, int w, int h, Target& t);  // EYES: w x h per eye, two layers. Made again when the size changes
struct Quad { Chain chain; Pose pose; float w = 1, h = 1; };  // metres; premultiplied alpha
// Ends the frame: after the drawing was submitted. eyes: show EYES with the views given (as they were drawn).
void end_frame(bool eyes, const View view[2], const std::vector<Quad>& quads);
void haptic(int hand, float amplitude, float seconds);

} // namespace port::xr
#endif
