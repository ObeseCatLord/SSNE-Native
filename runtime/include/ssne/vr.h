// VR support shared by the game hooks (guest thread), the GX recorder and the host's VR session (render thread).
//
// Spaces. "World" is the game's space with z negated (the game's own is left-handed): right-handed, y up, in game units;
// yaw 0 looks along -z and grows to the right (+x). "View" is the game camera's space as
// its projection sees it: x right, y up, -z forward. Matrices are 3x4, row-major: m[row * 4 + column], the last column
// is the translation.
#pragma once
#include <cstdint>

namespace ssne {

// What one display frame was drawn with; travels through the command stream with the frame (see vr_take_frame_tag).
struct VrFrameTag {
    bool valid = false;     // first-person gameplay of a single-player game: the frame can be shown in 3D
    bool vehicle = false;   // driving: the camera belongs to the vehicle
    int vehicle_kind = 0;   // 1 jeep, 2 submarine, 0 another one
    float body[12] = {};    // the vehicle (right, up, back) -> world
    bool zoomed = false;    // sniper rifle zoom (the frame itself isn't zoomed: the scope's picture is drawn separately)
    int weapon = -1;        // weapon in hand (0-11)
    bool dual = false;      // two guns out (Desert Hawks, Uzis)
    float cam[12] = {};     // view -> world
    float bob = 0;          // vertical view bob included in cam (units)
    float walked_x = 0, walked_z = 0, turned = 0;  // VrGameState's, as of this frame
    uint32_t seq = 0;
    double time = 0;         // when the game drew it, seconds
};

// The host's side of the game hooks, sent before every game frame.
struct VrGameInput {
    bool active = false;        // VR gameplay wanted
    float yaw = 0, pitch = 0;   // the head's direction in the game's own angles (yaw + = right, pitch + = down)
    float tan_h = 1, tan_v = 1; // half extents of the view the game has to draw (its culling follows)
    // Aim of each hand, 0 left, 1 right: view -> world rotation (columns right, up, back) and the muzzle position
    // relative to the game camera's position (world axes, units).
    struct Hand { bool valid = false; float rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; float pos[3] = {}; } hand[2];
    int main_hand = 1;
    bool hide_bob = true;
    float turned = 0;            // VrGameState::turned as far as `yaw` takes it into account
    float body_dx = 0, body_dz = 0;  // physical walking since the last call (world units); moves the player
};
void vr_set_input(const VrGameInput& in);
// Paces the game with the headset: called once per headset frame; the game starts its next frame then. Without calls
// for a while (or fps = 0) the frame limit applies again.
void vr_frame_tick(int fps);
bool vr_hooks_ok();  // the game's aim and camera functions were found

// What the game reports back, updated every game frame.
struct VrGameState {
    bool playing = false, vehicle = false, zoomed = false;
    int weapon = -1;
    bool dual = false;
    uint16_t owned = 0;      // weapons in the inventory (bit = id)
    int ammo[12] = {}, max_ammo[12] = {};  // -1: needs none
    uint32_t shots[2] = {};  // counts the player's shots by hand, 0 left, 1 right (fire haptics)
    bool in_level = false;   // there is a player (also in the pause menu and films)
    float health = 0;
    float walked_x = 0, walked_z = 0;  // sum of the body_dx / body_dz the player was given
    float turned = 0;        // sum of the turns the game made itself (spawn points, teleporters), radians, + = right
};
VrGameState vr_game_state();
void vr_select_weapon(int id);  // switches to an owned weapon the game's own way

// Guest thread: stores the frame's tag and returns the value for the marker register; GX thread: takes it back.
uint32_t vr_store_frame_tag(const VrFrameTag& tag);
VrFrameTag vr_take_frame_tag(uint32_t marker);

} // namespace ssne
