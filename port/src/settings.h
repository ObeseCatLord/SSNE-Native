// Port settings: graphics, audio and controls. Stored in settings.ini next to the game exe; edited in the F12
// settings menu (settings_menu.cpp). Command-line options override the file for that run.
#pragma once
#include <SDL.h>

#include <cstdint>
#include <string>

namespace port {

// A physical input bound to a GameCube control.
struct Bind {
    enum Type : uint8_t { NONE, KEY, MOUSE, PAD_BUTTON, PAD_AXIS, WHEEL };
    Type type = NONE;
    // SDL_Scancode / mouse button (SDL_BUTTON_*) / SDL_GameControllerButton / SDL_GameControllerAxis / wheel (+1 up, -1 down)
    int16_t code = 0;
    bool operator==(const Bind& o) const { return type == o.type && code == o.code; }
    static Bind key(SDL_Scancode s) { return {KEY, int16_t(s)}; }
    static Bind mouse(int b) { return {MOUSE, int16_t(b)}; }
    static Bind button(SDL_GameControllerButton b) { return {PAD_BUTTON, int16_t(b)}; }
    static Bind axis(SDL_GameControllerAxis a) { return {PAD_AXIS, int16_t(a)}; }
    static Bind wheel(int dir) { return {WHEEL, int16_t(dir > 0 ? 1 : -1)}; }
};

// GameCube controls. Stick/C-stick directions are digital on the keyboard (full tilt).
enum Action : int {
    ACT_MOVE_UP, ACT_MOVE_DOWN, ACT_MOVE_LEFT, ACT_MOVE_RIGHT,
    ACT_LOOK_UP, ACT_LOOK_DOWN, ACT_LOOK_LEFT, ACT_LOOK_RIGHT,
    ACT_A, ACT_B, ACT_X, ACT_Y, ACT_Z, ACT_START, ACT_L, ACT_R,
    ACT_DPAD_UP, ACT_DPAD_DOWN, ACT_DPAD_LEFT, ACT_DPAD_RIGHT,
    // Weapon groups 1-9 (not GameCube controls: the runtime picks the weapon, ssne::weapon_select_group)
    ACT_WEAPON1, ACT_WEAPON2, ACT_WEAPON3, ACT_WEAPON4, ACT_WEAPON5, ACT_WEAPON6, ACT_WEAPON7, ACT_WEAPON8, ACT_WEAPON9,
    ACT_COUNT
};
constexpr int kFirstButtonAction = ACT_A;  // gamepad bindings exist for ACT_A..ACT_DPAD_RIGHT

const char* action_name(int a);   // "Move forward", "A (jump / select)", ...
const char* action_id(int a);     // ini key suffix: "move_up", "a", ...

// Lowest frame rate limit: below 40 fps the game's ground checks can report a hurting surface under the player,
// who then takes extra damage (the original game's collision at that frame time).
constexpr int kMinFpsLimit = 40;

struct Settings {
    // Graphics
    std::string renderer = "gpu";  // "gpu" (Vulkan, else OpenGL), "vulkan", "opengl" or "software" (applies on restart)
    int scale = 0;                 // GPU internal resolution 1..8, 0 = automatic (fits the window, lowered if the GPU is too
                                   // slow), -1 = native (exactly the size the image is shown at)
    int aspect = 1;                // 0 4:3, 1 16:9, 2 21:9, 3 automatic (the window's)
    int anisotropy = 1;            // anisotropic filtering 1 (off), 2, 4, 8, 16
    std::string antialiasing = "off";  // off, fxaa, msaa2, msaa4, msaa8, ssaa (2x automatic resolution, filtered down)
    int fps_limit = 60;            // 60 original, 120, 144, 0 unlimited (lowest kMinFpsLimit)
    int fov = 63;                  // gameplay vertical field of view in degrees (63 = original)
    bool vsync = true;
    bool sync_display = true;      // 60 Hz display + vsync + 60 fps: tick the game with the display (no repeated frames)
    bool gx_thread = true;         // graphics commands processed on their own thread (read at start)
    bool gpu_vertex = true;        // GPU renderer: texture coordinates and lighting computed on the GPU (read at start)
    bool hud_edges = true;         // widescreen: HUD pieces left / right of the middle at the screen's edges
    bool side_fill = true;         // 4:3 frames on a wider window: blurred image at the sides instead of black bars
    bool fullscreen = false;
    int top_bar = 2;               // info bar at the top: 0 hidden, 1 frame rate only, 2 full (Shift+F1 cycles)
    bool shader_notice = true;     // "Preparing shaders" with progress while the first start compiles them
    int display = -1;              // monitor for fullscreen / the window (-1 = wherever the window is)
    int win_x = -1, win_y = -1, win_w = 1280, win_h = 720;  // window position and size (remembered)
    bool win_max = false;          // window maximized
    // Audio
    int volume = 100;              // 0..200 %
    int music_volume = 100;        // music and video sound, 0..100 % of the volume
    int sfx_volume = 100;          // sound effects, 0..100 % of the volume
    bool muted = false;
    bool audio_hq = true;          // band-limited resampling (off: the DSP's original linear interpolation)
    // Keyboard / mouse
    static constexpr int kKbSlots = 3;  // bindings per control
    Bind kb[ACT_COUNT][kKbSlots];
    bool mouse_look = true;        // captured mouse turns the view
    bool mouse_aim = true;         // direct 1:1 aim in gameplay (off: the mouse emulates the C-stick)
    float mouse_sens = 1.0f;
    bool mouse_invert_y = false;
    // Gamepad
    Bind pad[ACT_COUNT];           // digital/trigger controls (sticks are fixed: left = move, right = look)
    float pad_deadzone = 0.15f;
    float trigger_threshold = 0.8f;  // analog trigger travel that also clicks L/R
    float look_sens = 1.0f;
    bool pad_invert_y = false;
    bool swap_sticks = false;
    bool rumble = true;              // pass the game's controller rumble to the gamepad
    float rumble_strength = 1.0f;    // 0.1 .. 1
    std::string prompts = "auto";    // on-screen buttons: auto (keyboard & mouse, or the gamepad in use), keyboard, gamecube, xbox, playstation
    // Players (multiplayer: split screen for 2-4 players, one controller port each)
    static constexpr int kPadSlots = 4;  // controllers in use at once, numbered in the order they were connected
    int kbm_player = 1;              // the player the keyboard and mouse play (1-4)
    int pad_player[kPadSlots] = {1, 2, 3, 4};  // the player each controller plays (1-4, 0 = not used)
    int split_two = 0;               // 2-player split screen: 0 automatic (side by side in widescreen), 1 top / bottom, 2 side by side
    // Cheats (single player only)
    bool cheat_invulnerable = false; // no damage: health and armor stay
    bool cheat_infinite_ammo = false;
    bool cheat_all_weapons = false;  // every weapon, with full ammo
    bool cheat_unlock_all = false;   // the lost levels, the gallery and the treasure cheats, without collecting treasure
    int cheat_speed = 100;           // movement speed in percent (100 = normal, up to 300)
    bool cheat_fly = false;          // the game's debug flight: no gravity, through walls
    int cheat_jump = 100;            // jump height in percent (100 = normal, up to 500)
    int cheat_damage = 100;          // weapon damage in percent (100 = normal, up to 1000)
    // VR (OpenXR, Vulkan renderer)
    bool vr = false;                 // look for a headset at start
    int vr_resolution = 100;         // per eye, percent of what the headset asks for
    int vr_msaa = 4;                 // 1, 2, 4, 8
    int vr_foveation_size = 100;     // percent: how large the sharp area is
    int vr_foveation = 1;            // coarser shading away from the gaze: 0 off, 1 with eye tracking, 2 always
    int vr_low_spec = -1;            // cheaper picture, for running on the headset itself: 0 off, 1 on, -1 automatic (ARM)
    int vr_rate = 0;                 // display refresh rate, 0 = the headset's choice (72 with vr_low_spec)
    bool vr_left_handed = false;
    bool vr_swap_sticks = false;     // turn left, move right
    int vr_move_dir = 0;             // walk where 0 the head, 1 the left hand, 2 the right hand points
    bool vr_snap_turn = false;
    int vr_snap_angle = 30;          // degrees
    int vr_turn_speed = 150;         // degrees per second (smooth turning)
    float vr_world_scale = 1.0f;     // above 1: the world looks larger
    int vr_gun_pitch = 0;            // degrees the weapons tilt up in the hand
    bool vr_laser = true;            // a laser from each weapon shows where it points
    int vr_laser_length = 100;       // metres
    bool vr_ammo_screens = true;     // a readout on each gun
    bool vr_cockpit = true;          // vehicles: in the driver's seat, with controls to grab
    bool vr_scope_live = true;       // the sniper scope's picture is always on, not only at the eye
    float vr_gun_offset[12][7] = {}; // per weapon (0-11): cm right, up, back; degrees up, right, roll; percent larger
    bool vr_two_hands = true;        // the free hand can hold the weapon too: it points where both hands do
    bool vr_weapon_hand = true;      // the weapon goes to the hand whose wheel it was picked with
    bool vr_level_horizon = false;   // vehicles: the seat turns with the vehicle but doesn't lean
    bool vr_smooth_vehicle = true;   // vehicles move in between the game's 60 frames a second
    float vr_haptics_engine = 1.0f;  // 0..1, vehicles
    float vr_scope_zoom = 5.0f;      // sniper rifle
    bool vr_hud = true;
    bool vr_hud_wrist = true;        // health and ammunition on the wrists, the rest in front of the head
    int vr_wrist_size = 31;          // cm the whole HUD would span there
    float vr_hud_distance = 1.5f;    // metres
    float vr_menu_distance = 2.2f;   // metres
    float vr_menu_size = 2.2f;       // metres wide
    float vr_haptics = 1.0f;         // 0..1, shots
    float vr_haptics_hit = 1.0f;     // when hurt
    bool vr_mirror = true;           // show the left eye in the window
    // General
    bool pause_in_menu = true;
    bool pause_unfocused = true;     // pause (and silence) the game while the window is in the background
    bool skip_intros = true;         // boot straight to the main menu (logos, videos and title screen skipped)
    int state_slot = 1;              // save state slot used by F5 / F9 (1..5)

    Settings();
    void reset_graphics();
    // Graphics presets: 0 low, 1 medium, 2 high, 3 ultra (resolution, anti-aliasing, texture filtering)
    void graphics_preset(int level);
    void reset_audio();
    void reset_keyboard();
    void reset_gamepad();                // Xbox layout + default stick/trigger/rumble settings
    void pad_preset_xbox();              // A jump (L), X use (A), B back, Y Z, LB/RB weapons (Y/X), RT fire (R)
    void pad_preset_gamecube();          // same buttons as the GameCube controller: A = A, LT jump (L), RT fire (R)
    void reset_players();                // keyboard / mouse and the first controller play player 1, the next ones 2-4
    void reset_cheats();                 // all off
    void reset_vr();                     // (the on / off switch stays)
};

// Load/save settings.ini (missing file or keys keep defaults). Return false on I/O error.
bool load_settings(Settings& s, const std::string& path);
bool save_settings(const Settings& s, const std::string& path);

std::string bind_name(const Bind& b);   // "Space", "Mouse Left", "Pad A", "Pad Right Trigger", "-" for none
std::string bind_to_string(const Bind& b);  // ini form: "key:Space", "mouse:1", "button:a", "axis:righttrigger"
Bind bind_from_string(const std::string& s);

} // namespace port
