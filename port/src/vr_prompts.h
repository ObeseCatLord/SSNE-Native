// The VR controllers' buttons in the game's menus, and which icons stand for them on screen (runtime.h: PromptGlyph).
// Both are here so that a prompt always shows a button that does what it says (tests/vr_prompts_test.cpp).
#pragma once
#include <cstdint>
#include <string>

#include "ssne/runtime.h"

namespace port::vr {

enum class ControllerKind {
    Generic,   // unknown, or a simple one: trigger and (maybe) grip only
    Faces,     // A, B on the right hand, X, Y on the left one: Touch, Pico, Reverb, Cosmos, Focus 3
    Index,     // A, B and a trackpad on both hands
    Frame,     // Steam Frame: A, B, X, Y on the right hand, a D-pad on the left one
    Vive,      // wands: a trackpad and a menu button on both hands
    Wmr,       // Windows Mixed Reality: a stick, a trackpad and a menu button on both hands
    Simple,    // KHR simple controller: select and menu
};

inline ControllerKind controller_kind(const std::string& profile) {  // xr::controller()
    auto is = [&](const char* n) { return profile.find(n) != std::string::npos; };
    if (is("index_controller")) return ControllerKind::Index;
    if (is("frame_controller")) return ControllerKind::Frame;
    if (is("touch_controller") || is("bytedance/") || is("hp/mixed_reality") || is("vive_cosmos") || is("vive_focus3")) return ControllerKind::Faces;
    if (is("vive_controller")) return ControllerKind::Vive;
    if (is("motion_controller") || is("odyssey")) return ControllerKind::Wmr;
    if (is("simple_controller")) return ControllerKind::Simple;
    return ControllerKind::Generic;
}

// Zoom / reload has a button of its own (else only the free hand's trigger does it).
inline bool has_reload_button(ControllerKind c) { return c == ControllerKind::Faces || c == ControllerKind::Index || c == ControllerKind::Frame; }
inline bool grips_jump(ControllerKind c) { return c != ControllerKind::Index; }  // (held all the time there, and A jumps)

// The buttons as xr.h names them after what they do in a level.
struct Buttons {
    bool reload = false, use = false, jump = false, netricsa = false, menu = false;
    bool trigger[2] = {}, grip[2] = {}, wheel[2] = {}, stick[2] = {};  // 0 left, 1 right; stick: pressed straight down
};
// What they are in menus and films. Buttons with a letter do what the game's prompts say for that letter; triggers
// select and grips go back on every controller.
struct MenuKeys { bool a = false, b = false, x = false, y = false; };
inline MenuKeys menu_keys(ControllerKind c, const Buttons& in) {
    MenuKeys k;
    k.a = in.trigger[0] || in.trigger[1];
    k.b = in.grip[0] || in.grip[1];
    k.x = in.stick[0];
    k.y = in.stick[1];
    switch (c) {
    case ControllerKind::Faces:  // right A, B; left X, Y
        k.a |= in.use; k.b |= in.wheel[1]; k.x |= in.reload; k.y |= in.wheel[0];
        break;
    case ControllerKind::Frame:
        k.a |= in.use; k.b |= in.wheel[1]; k.x |= in.reload; k.y |= in.netricsa;
        break;
    case ControllerKind::Index:  // right A, B; left A, trackpads (left B is the menu button)
        k.a |= in.jump; k.b |= in.use; k.x |= in.reload || in.wheel[0]; k.y |= in.wheel[1];
        break;
    default:
        k.a |= in.use || in.jump; k.b |= in.reload; k.x |= in.wheel[0]; k.y |= in.wheel[1];
        if (c == ControllerKind::Simple) k.b |= in.menu;  // (it has nothing else to go back with)
    }
    return k;
}

// Icons for the game's A, B, X, Y, Z, L, R and Start: in menus and films, and while playing. flat: playing on the panel (split
// screen), where the turn stick looks around and the wheel buttons change weapons.
inline void controller_prompts(ControllerKind c, bool left_handed, bool swap_sticks, bool flat, uint8_t menu[8], uint8_t play[8]) {
    using namespace ssne;
    struct Row { uint8_t a, b, x, y, use, jump, netricsa, reload, wheel_l, wheel_r, start; };
    static constexpr Row kRows[] = {
        /* Generic */ {VR_TRIGGER, VR_GRIP, VR_STICK_L, VR_STICK_R, XB_A, VR_GRIP, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC},
        /* Faces   */ {XB_A, XB_B, XB_X, XB_Y, XB_A, VR_GRIP, XB_B, XB_X, XB_Y, XB_B, VR_MENU_L},
        /* Index   */ {VR_A_R, VR_B_R, VR_A_L, VR_PAD_R, VR_B_R, VR_A_R, VR_PAD_R, VR_A_L, VR_PAD_L, VR_PAD_R, VR_B_L},
        /* Frame   */ {XB_A, XB_B, XB_X, XB_Y, XB_A, VR_GRIP, XB_Y, XB_X, GLYPH_DPAD_LEFT, XB_B, XB_MENU},
        /* Vive    */ {VR_TRIGGER, VR_GRIP, VR_PAD_L, VR_PAD_R, VR_MENU_R, VR_GRIP, VR_PAD_R, GLYPH_GC, VR_PAD_L, VR_PAD_R, VR_MENU_L},
        /* Wmr     */ {VR_TRIGGER, VR_GRIP, VR_PAD_L, VR_PAD_R, VR_MENU_L, VR_GRIP, VR_PAD_R, GLYPH_GC, VR_PAD_L, VR_PAD_R, VR_MENU_R},
        /* Simple  */ {VR_TRIGGER, XB_MENU, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC, GLYPH_GC},
    };
    const Row& r = kRows[int(c)];
    const uint8_t fire = left_handed ? VR_TRIGGER_L : VR_TRIGGER_R, other = left_handed ? VR_TRIGGER_R : VR_TRIGGER_L;
    const bool stick = c != ControllerKind::Simple;  // the turn stick: down, up = previous, next weapon
    const uint8_t down = !stick ? GLYPH_GC : swap_sticks ? VR_DOWN_L : VR_DOWN_R, up = !stick ? GLYPH_GC : swap_sticks ? VR_UP_L : VR_UP_R;
    const uint8_t m[8] = {r.a, r.b, r.x, r.y, r.b, r.b, r.a, r.start};  // (Z closes NETRICSA: so does going back)
    const uint8_t p[8] = {r.use, r.reload ? r.reload : other, flat ? r.wheel_l : down, flat ? r.wheel_r : up, r.netricsa, r.jump, fire, r.start};
    for (int i = 0; i < 8; i++) { menu[i] = m[i]; play[i] = p[i]; }
}

} // namespace port::vr
