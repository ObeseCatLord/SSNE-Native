// Playing in a headset: where the player's head and hands are in the game's world, controller input, the weapon wheel,
// and which layers the headset shows. Uses xr.h (OpenXR) and the Vulkan renderer. Main thread only.
#pragma once
#include <string>

#include "settings.h"

#ifdef SSNE_VULKAN
#include "video.h"
#include "xr.h"

namespace port::vr {

// GameCube controls of player 1 as the VR controllers press them.
struct Pad {
    float lx = 0, ly = 0, cx = 0, cy = 0;
    bool a = false, b = false, x = false, y = false, l = false, r = false, start = false, z = false;
    bool up = false, down = false, left = false, right = false;  // D-pad
};
// What the player asked for with the wheel or a held menu button.
struct Requests { bool menu = false, save = false, load = false; };

void begin_session(const Settings& s);  // (again) in the headset: recenters
void update(const xr::Frame& f, const Settings& s, bool menu_open);  // once per headset frame, before the game's input
bool behind_menu();                     // the level is still shown around the pause menu
bool playing();                         // first-person gameplay in 3D: no flat image needed
bool weapon_left(const Settings& s);     // the left hand holds the weapon
const Pad& pad();
std::string pad_line();                 // what is pressed, as text (development)
Requests take_requests();
void recenter();

// The menus' picture in the headset: whether it is needed now, and where the pointing hand hits it (0..1, from the top left).
bool panel_wanted(bool menu_open, bool message);
bool pointer(float& u, float& v, bool& pressed);
float menu_scroll();                    // the F12 menu: sticks scroll,
bool menu_right_click();                // a grip is the right mouse button

// Draws and submits the headset's frame. canvas: the menus' picture (may be empty while playing).
void draw(const xr::Frame& f, const Settings& s, const gfx::Canvas& canvas);
bool low_spec(const Settings& s);
std::string debug_line();

} // namespace port::vr
#endif
