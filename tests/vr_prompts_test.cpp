// The icon shown for A, B, X and Y in the menus must be a button of that controller which presses A, B, X or Y there.
#include <cstdio>
#include <cstring>

#include "../port/src/vr_prompts.h"

using namespace port::vr;
using namespace ssne;

static int fails = 0;
static void check(bool ok, const char* what, const char* profile) {
    if (!ok) { fails++; printf("FAILED: %s (%s)\n", what, profile); }
}

// Presses the button an icon stands for.
static bool press(ControllerKind c, uint8_t icon, Buttons& b) {
    const bool index = c == ControllerKind::Index, frame = c == ControllerKind::Frame;
    switch (icon) {
    case VR_TRIGGER: b.trigger[1] = true; return true;
    case VR_GRIP: b.grip[1] = true; return true;
    case VR_PAD_L: case VR_PAD_R: b.wheel[icon == VR_PAD_R] = true; return true;
    case VR_STICK_L: case VR_STICK_R: b.stick[icon == VR_STICK_R] = true; return true;
    case XB_A: b.use = true; return !index;
    case XB_B: b.wheel[1] = true; return !index;
    case XB_X: b.reload = true; return !index;
    case XB_Y: (frame ? b.netricsa : b.wheel[0]) = true; return !index;
    case VR_A_R: b.jump = true; return index;
    case VR_B_R: b.use = true; return index;
    case VR_A_L: b.reload = true; return index;
    case VR_B_L: b.menu = true; return index;
    case VR_MENU_L: b.menu = true; return c == ControllerKind::Faces || c == ControllerKind::Vive;
    case VR_MENU_R: b.menu = true; return c == ControllerKind::Wmr;
    case XB_MENU: b.menu = true; return c == ControllerKind::Simple || frame;
    }
    return false;
}

int main() {
    struct { const char* profile; ControllerKind kind; } const all[] = {
        {"left none, right none", ControllerKind::Generic},
        {"left /interaction_profiles/oculus/touch_controller, right /interaction_profiles/oculus/touch_controller", ControllerKind::Faces},
        {"/interaction_profiles/meta/touch_controller_plus", ControllerKind::Faces},
        {"/interaction_profiles/bytedance/pico4_controller", ControllerKind::Faces},
        {"/interaction_profiles/hp/mixed_reality_controller", ControllerKind::Faces},
        {"/interaction_profiles/htc/vive_cosmos_controller", ControllerKind::Faces},
        {"/interaction_profiles/htc/vive_focus3_controller", ControllerKind::Faces},
        {"/interaction_profiles/valve/index_controller", ControllerKind::Index},
        {"/interaction_profiles/valve/frame_controller_valve", ControllerKind::Frame},
        {"/interaction_profiles/htc/vive_controller", ControllerKind::Vive},
        {"/interaction_profiles/microsoft/motion_controller", ControllerKind::Wmr},
        {"/interaction_profiles/samsung/odyssey_controller", ControllerKind::Wmr},
        {"/interaction_profiles/khr/simple_controller", ControllerKind::Simple},
    };
    for (const auto& p : all) {
        const ControllerKind c = controller_kind(p.profile);
        check(c == p.kind, "controller recognized", p.profile);
        for (int left = 0; left < 2; left++) {
            uint8_t menu[8], play[8];
            controller_prompts(c, left, false, false, menu, play);
            for (int i = 0; i < 4; i++) {
                if (!menu[i]) { check(c == ControllerKind::Simple && i >= 2, "has an icon", p.profile); continue; }
                Buttons b;
                check(press(c, menu[i], b), "icon is a button of this controller", p.profile);
                const MenuKeys k = menu_keys(c, b);
                check(k.a == (i == 0) && k.b == (i == 1) && k.x == (i == 2) && k.y == (i == 3), "button does what its prompt says, and only that", p.profile);
            }
            check(play[6] == (left ? VR_TRIGGER_L : VR_TRIGGER_R), "fire follows the weapon hand", p.profile);
            const uint8_t other = left ? VR_TRIGGER_R : VR_TRIGGER_L;
            check(has_reload_button(c) ? play[1] && play[1] != other : play[1] == other, "zoom / reload shows its own button where there is one", p.profile);
            if (menu[7]) { Buttons b; check(press(c, menu[7], b) && b.menu, "Start is the menu button", p.profile); }
            uint8_t menu2[8], flat[8];
            controller_prompts(c, left, false, true, menu2, flat);
            check(!memcmp(menu, menu2, 8), "menus are the same in split screen", p.profile);
            if (c != ControllerKind::Simple && c != ControllerKind::Generic) check(flat[2] && flat[3] && flat[2] != flat[3], "weapon buttons in split screen", p.profile);
        }
    }
    if (!fails) printf("vr prompts ok\n");
    return fails != 0;
}
