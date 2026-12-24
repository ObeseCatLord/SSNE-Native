#include "vr.h"
#include "vr_prompts.h"

#ifdef SSNE_VULKAN
#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#include "cabin.h"
#include "ssne/input.h"
#include "ssne/runtime.h"

// Spaces: "tracking" is OpenXR's LOCAL space scaled to game units; "world" the game's (see ssne/vr.h). They differ by a
// turn about the vertical axis and a shift: world = turn(yaw) * (tracking - anchor) + eye, where eye is the game's
// camera and anchor the point of the room that camera stands for.
namespace port::vr {
namespace {

constexpr float kPi = 3.14159265f, kTau = 2 * kPi;
constexpr float kUnitsPerMetre = 1.2f;  // Sam's eyes are 2.09 units above the floor

struct V3 { float x = 0, y = 0, z = 0; };
V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
V3 operator*(V3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
float len(V3 a) { return std::sqrt(dot(a, a)); }
V3 norm(V3 a) { const float l = len(a); return l > 1e-6f ? a * (1 / l) : V3{0, 0, -1}; }

struct M3 { V3 x{1, 0, 0}, y{0, 1, 0}, z{0, 0, 1}; };  // columns
V3 operator*(const M3& m, V3 v) { return m.x * v.x + m.y * v.y + m.z * v.z; }
M3 operator*(const M3& a, const M3& b) { return {a * b.x, a * b.y, a * b.z}; }
M3 transpose(const M3& m) { return {{m.x.x, m.y.x, m.z.x}, {m.x.y, m.y.y, m.z.y}, {m.x.z, m.y.z, m.z.z}}; }
M3 turn_y(float a) { const float c = std::cos(a), s = std::sin(a); return {{c, 0, s}, {0, 1, 0}, {-s, 0, c}}; }  // to the right
M3 tilt_x(float a) { const float c = std::cos(a), s = std::sin(a); return {{1, 0, 0}, {0, c, s}, {0, -s, c}}; }  // upwards
M3 from_quat(const float q[4]) {
    const float x = q[0], y = q[1], z = q[2], w = q[3];
    return {{1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)},
            {2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)},
            {2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)}};
}
void to_quat(const M3& m, float q[4]) {
    const float t = m.x.x + m.y.y + m.z.z;
    if (t > 0) {
        const float s = std::sqrt(t + 1) * 2;
        q[3] = s / 4; q[0] = (m.y.z - m.z.y) / s; q[1] = (m.z.x - m.x.z) / s; q[2] = (m.x.y - m.y.x) / s;
    } else if (m.x.x > m.y.y && m.x.x > m.z.z) {
        const float s = std::sqrt(1 + m.x.x - m.y.y - m.z.z) * 2;
        q[3] = (m.y.z - m.z.y) / s; q[0] = s / 4; q[1] = (m.y.x + m.x.y) / s; q[2] = (m.z.x + m.x.z) / s;
    } else if (m.y.y > m.z.z) {
        const float s = std::sqrt(1 + m.y.y - m.x.x - m.z.z) * 2;
        q[3] = (m.z.x - m.x.z) / s; q[0] = (m.y.x + m.x.y) / s; q[1] = s / 4; q[2] = (m.z.y + m.y.z) / s;
    } else {
        const float s = std::sqrt(1 + m.z.z - m.x.x - m.y.y) * 2;
        q[3] = (m.x.y - m.y.x) / s; q[0] = (m.z.x + m.x.z) / s; q[1] = (m.z.y + m.y.z) / s; q[2] = s / 4;
    }
}

struct Rigid { M3 r; V3 t; V3 operator*(V3 v) const { return r * v + t; } };
Rigid operator*(const Rigid& a, const Rigid& b) { return {a.r * b.r, a * b.t}; }
Rigid inverse(const Rigid& a) { const M3 r = transpose(a.r); return {r, r * a.t * -1.f}; }
void put(const Rigid& a, float m[12]) {
    const V3 c[4] = {a.r.x, a.r.y, a.r.z, a.t};
    for (int i = 0; i < 4; i++) { m[i] = c[i].x; m[4 + i] = c[i].y; m[8 + i] = c[i].z; }
}
Rigid get(const float m[12]) { return {{{m[0], m[4], m[8]}, {m[1], m[5], m[9]}, {m[2], m[6], m[10]}}, {m[3], m[7], m[11]}}; }

float yaw_of(const M3& m) { return std::atan2(m.x.z, m.x.x); }  // + = right; from the right vector: good at any pitch
float pitch_of(const M3& m) { return std::asin(std::clamp(m.z.y, -1.f, 1.f)); }  // + = down
float wrap(float a) { return std::remainder(a, kTau); }

// Where each weapon is held and where its barrel ends, in the view space it is drawn in (game units), and how far its
// barrel points away from straight ahead there (degrees, right / up).
struct Gun { V3 grip, muzzle; float yaw, pitch; };
const Gun kGuns[12] = {
    {{.24f, -.09f, -.36f}, {.67f, .67f, -1.5f}, 19, 30},       // chainsaw
    {{.20f, -.23f, -.46f}, {.18f, -.12f, -.75f}, -2, 0},     // Desert Hawk
    {{.27f, -.31f, -.53f}, {.27f, -.15f, -.75f}, 0, 0},      // Uzis
    {{.12f, -.22f, -.15f}, {.13f, -.12f, -.88f}, 0, 0},      // double shotgun
    {{.35f, -.14f, -.51f}, {.22f, -.40f, -2.65f}, 0, 0},     // minigun
    {{.32f, -.60f, -.15f}, {.18f, -.22f, -1.04f}, -9, 0},     // grenade launcher
    {{.12f, -.33f, -.03f}, {.12f, -.28f, -.8f}, 0, 0},       // rocket launcher
    {{.19f, -.46f, -.80f}, {.21f, -.19f, -1.45f}, -4.5f, 0}, // flamethrower
    {{.16f, -.28f, -.10f}, {.054f, -.092f, -1.03f}, -6, 5}, // sniper rifle
    {{.22f, -.35f, -.08f}, {.20f, -.17f, -.8f}, 0, 0},       // Sirian power gun
    {{.23f, -.45f, -.30f}, {.22f, -.25f, -.9f}, 0, 0},       // cannon
    {{.20f, -.23f, -.46f}, {.18f, -.12f, -.75f}, 0, 0},      // Serious Bomb
};
// The glass of the sniper scope's eyepiece, from the grip along the barrel's axes, and its radius (units).
const V3 kScopeLens{-.0163f, .2001f, -.1442f};
constexpr float kScopeRadius = .0287f, kScopeEdge = .55f;  // edge: how far off its axis (tangent) the scope still shows something
// Where each gun's ammunition readout stands: on its rear top, from the grip along the barrel's axes (units).
const V3 kReadout[12] = {{}, {-.01f, .125f, -.08f}, {0, .19f, -.05f}, {-.005f, .108f, -.02f}, {-.10f, -.09f, -.25f}, {0, .405f, -.24f}, {0, .18f, -.12f},
                         {.10f, .31f, -.10f}, {-.01f, .144f, .02f}, {0, .27f, -.18f}, {0, .338f, .02f}, {0, .125f, -.08f}};
const char* const kNames[12] = {"Chainsaw", "Desert Hawk", "Uzis", "Double Shotgun", "Minigun", "Grenade Launcher", "Rocket Launcher",
                                "Flamethrower", "Sniper Rifle", "Sirian Power Gun", "Cannon", "Serious Bomb"};
// Weapon icons in the game's HUD texture (512 x 512; left, top, right, bottom).
const short kIcons[12][4] = {{276, 388, 334, 407}, {471, 240, 503, 258}, {2, 389, 62, 410}, {2, 369, 79, 387}, {293, 367, 372, 386}, {273, 410, 314, 432},
                             {317, 407, 372, 428}, {81, 384, 149, 404}, {91, 360, 167, 382}, {212, 385, 273, 409}, {212, 411, 262, 428}, {225, 317, 256, 340}};
enum { ACT_NETRICSA, ACT_MENU, ACT_SAVE, ACT_LOAD, ACT_OPTIONS, ACTIONS };
const char* const kActionNames[ACTIONS] = {"NETRICSA", "Game Menu", "Quick Save", "Quick Load", "VR Options"};
const char* const kActionShort[ACTIONS] = {"NET", "MENU", "SAVE", "LOAD", "VR"};

struct Controller { bool ok = false; M3 aim, hold; V3 grip, pos; float trigger = 0; };  // tracking space, units; hold: the grip's axes; pos: the aim pose's

// ---- state
float g_units = kUnitsPerMetre;      // game units per metre
float g_yaw = 0;                     // turn from tracking to world
V3 g_anchor, g_seat_anchor;           // (seat: where the head was when the player sat down)
bool g_need_anchor = true, g_need_height = true;
bool g_playing = false, g_vehicle = false;
float g_vehicle_head = 0;            // the head's direction when the vehicle was entered: its front
M3 g_head_r; V3 g_head;              // tracking, units
Controller g_hand[2];
Pad g_pad;
Requests g_req;
ssne::VrFrameTag g_tag;              // the newest frame drawn
float g_turned = 0, g_walk_x = 0, g_walk_z = 0;  // tag values taken into account
float g_sent_x = 0, g_sent_z = 0;    // walking sent and not reported back yet (world)
float g_sent_age = 0;
bool g_snapped = false;
constexpr int kSniper = 8;
bool g_scope = false;                // the rifle's scope is at the eye
int g_scope_step = 1; bool g_scope_btn = false;
constexpr float kScopeSteps[3] = {.5f, 1, 2};  // times the zoom set in the menu
int g_stick_wait = -1;                // the hand whose stick picked in the wheel: until it is let go
uint32_t g_frames = 0; float g_fps = 0;
float g_menu_t = -1;                 // how long the menu button is held
float g_start_pulse = 0, g_z_pulse = 0;
bool g_menu_long = false;
float g_chord_t = 0;
uint32_t g_shots[2] = {}; float g_health = 0; bool g_stats_known = false;
bool g_hold_fire = false, g_hold_all = false;   // held from before (a menu, the wheel): counts once released
bool g_menu_open = false;
bool g_click = false;                // the settings: the button that selects is held
float g_scroll = 0; bool g_right_click = false;
bool g_flicked = false; float g_x_pulse = 0, g_y_pulse = 0;  // right stick up / down: previous / next weapon
float g_gaze_age = 10; V3 g_gaze{0, 0, -1}; bool g_gaze_seen = false;
int g_weapon_hand = -1;              // the hand whose wheel the weapon was picked with, -1: the usual one
bool g_was_left_handed = false;
int g_two = -1;                      // the free hand, while it holds the weapon too
bool g_two_grip[2] = {};             // that grip took the weapon: it doesn't jump until it is let go
bool g_two_was[2] = {};
M3 g_two_rel, g_two_aim;             // the barrel from the line between the hands, when taken; the result
bool g_behind = false, g_behind_vehicle = false;  // the pause menu is open: the level stays around it (in a vehicle)
double g_paused_at = -10;            // the pause or NETRICSA button was pressed
bool g_level_seen = false;           // since the session began
struct { V3 at, dir, settle; double since = 0, settled = 0; bool lay = false; } g_worn;  // see watch_headset
struct { float amp = 0; double until = 0; } g_buzz[2];

struct Follow { bool set = false, moving = false; float yaw = 0, pitch = 0; V3 at; };
Follow g_panel, g_hud;
xr::Pose g_panel_pose;

struct Wheel {
    bool open = false;
    int hand = 1;
    V3 center; M3 r;                 // z: towards the player
    float radius = 0, unit = 1;
    std::vector<int> items;
    int hover = -1;                  // item index; items.size() + k: action k
    bool by_stick = false;           // picked with the stick: stays when it springs back, until the hand moves
    V3 stick_pos, stick_dir;
} g_wheel;

VkImageView g_label[12 + ACTIONS] = {}, g_short[ACTIONS] = {}, g_digit[10] = {};
float g_label_aspect[12 + ACTIONS] = {}, g_short_aspect[ACTIONS] = {}, g_digit_aspect[10] = {};

// The driver's place (units, right / up / back in the vehicle) and what the hands do there.
enum Hold { NOTHING, WHEEL, STICK, THROTTLE };
struct Driving {
    int held[2] = {};                // Hold
    bool squeezed[2] = {};
    float at[2] = {}, rel[2] = {};   // wheel: the hand's angle, and where on the rim it holds; stick: the hand's twist
    V3 off[2];                       // stick, throttle: the hand's distance from the grip's middle
    float angle = 0;                 // wheel: + = to the left
    float side = 0, back = 0, twist = 0;  // stick: radians, to the right / towards the driver / turned to the right
    float throttle = 0;              // radians, + = ahead; stays where it is left
    float speed = 0; V3 last; double last_t = -1;  // units per second
    float gas = 0;                   // for the pedals: 1 ahead ... -1 back
} g_drive;
constexpr V3 kSeat[3] = {{0, 0, 0}, {-.62f, 1.98f, .15f}, {0, 0, 0}};
constexpr float kRim = .205f, kStickLength = .42f, kStickMax = .38f, kLeverLength = .25f, kLeverMax = .72f;
bool g_cockpit = true;
Rigid g_glove[2];                    // where the gloves are drawn (tracking; both with the right hand's axes)
double g_time = 0;

// Vibration: the strongest wins while several want it.
void buzz(int hand, float amplitude, float seconds) {
    auto& b = g_buzz[hand & 1];
    if (amplitude <= 0 || (g_time < b.until && amplitude < b.amp)) return;
    b.amp = amplitude; b.until = g_time + seconds;
    xr::haptic(hand, amplitude, seconds);
}

// The vehicle between the game's frames (60 a second): where it is when the headset shows the picture.
struct Motion {
    Rigid last, now;
    float period = 1 / 60.f, span = 1 / 60.f;  // of the game's frames; from last to now
    double time = 0, due = 0;                  // when the newest one was to be shown
    float speed = 0;                 // units per second
    int known = 0, slow = 0;
    uint32_t seq = 0;
} g_motion;
bool g_level_horizon = false, g_smooth_vehicle = true;
Rigid vehicle_now() {
    Rigid b = get(g_tag.body);
    const Motion& m = g_motion;
    if (g_smooth_vehicle && m.known >= 2 && g_playing) {
        const float f = float(std::clamp((g_time - m.due) / m.span, 0., 1.5));
        b.t = m.now.t + (m.now.t - m.last.t) * f;
        const V3 z = norm(m.now.r.z + (m.now.r.z - m.last.r.z) * f), x = norm(cross(m.now.r.y + (m.now.r.y - m.last.r.y) * f, z));
        b.r = {x, cross(z, x), z};
    }
    if (g_level_horizon && std::hypot(b.r.z.x, b.r.z.z) > .1f) {
        const V3 z = norm({b.r.z.x, 0, b.r.z.z});
        b.r = {cross({0, 1, 0}, z), {0, 1, 0}, z};
    }
    return b;
}
void follow_vehicle(bool fresh, const Settings& s) {
    Motion& m = g_motion;
    if (fresh || !g_vehicle) { m = Motion{}; if (!g_vehicle) return; }
    if (m.known && g_tag.seq == m.seq) return;
    m.seq = g_tag.seq;
    m.last = m.now; m.now = get(g_tag.body);
    const V3 step = m.now.t - m.last.t;
    const double took = g_tag.time - m.time;
    m.time = g_tag.time;
    if (m.known && (took > .2 || took <= 0 || len(step) > 100 * g_units * float(took))) m.known = 0;  // paused, or moved there at once
    if (!m.known) { m.known = 1; m.due = g_time; m.speed = 0; return; }
    // The game's pace: usually 60 a second, its frames counted (some are never seen) as their times are uneven.
    const double n = std::max(1., std::round(took / m.period));
    m.period += float((took / n - m.period) * .05);
    const float period = std::fabs(m.period * 60 - 1) < .1f ? 1 / 60.f : m.period;
    m.span = float(n) * period;
    m.due += m.span;
    const double late = g_time - m.due;
    if (std::fabs(late) > std::max(.05f, 1.5f * period)) m.due = g_time; else m.due += late * .1;
    const float v = len(step) / m.span;
    // It hit something: at once much slower, and still so in the next frame (one alone may just have come late).
    if (m.known >= 2 && m.speed > 7 * g_units && v < m.speed * .4f) {
        if (++m.slow == 2) { for (int h = 0; h < 2; h++) buzz(h, .7f * s.vr_haptics_engine, .14f); m.speed = v; }
    } else { m.slow = 0; m.speed += (v - m.speed) * .3f; }
    m.known = 2;
}

bool seated() { return g_cockpit && (g_playing ? g_vehicle : g_behind && g_behind_vehicle) && (g_tag.vehicle_kind == 1 || g_tag.vehicle_kind == 2); }
Rigid seat_from_tracking() {  // tracking -> vehicle
    const M3 r = turn_y(-g_vehicle_head);
    return {r, kSeat[g_tag.vehicle_kind] - r * g_seat_anchor};
}
Rigid world_from_tracking() {
    if (seated()) return vehicle_now() * seat_from_tracking();
    const M3 r = turn_y(g_yaw);
    V3 eye{g_tag.cam[3], g_tag.cam[7] - g_tag.bob, g_tag.cam[11]};
    return {r, eye - r * g_anchor};
}
V3 metres(V3 v) { return v * (1 / g_units); }
xr::Pose pose_of(const M3& r, V3 t) {  // tracking (units) -> OpenXR
    xr::Pose p;
    p.valid = true;
    to_quat(r, p.q);
    const V3 m = metres(t);
    p.p[0] = m.x; p.p[1] = m.y; p.p[2] = m.z;
    return p;
}

int main_hand(const Settings& s) { return s.vr_weapon_hand && g_weapon_hand >= 0 ? g_weapon_hand : s.vr_left_handed ? 0 : 1; }

// Turns the world about the player's head by `a` (to the right).
void turn(float a) {
    if (a == 0) return;
    const V3 rel = turn_y(g_yaw) * (g_head - g_anchor);
    g_yaw = wrap(g_yaw + a);
    const V3 n = g_head - transpose(turn_y(g_yaw)) * rel;
    g_anchor.x = n.x; g_anchor.z = n.z;
}

// The direction the gun in a hand points: right, up, back (tracking).
M3 gun_aim(int hand, int weapon, bool off, const Settings& s) {
    const float k = kPi / 180, *o = s.vr_gun_offset[std::clamp(weapon, 0, 11)];
    const float roll = (off ? -o[5] : o[5]) * k, c = std::cos(roll), sn = std::sin(roll);
    return (g_two >= 0 && hand != g_two && !off ? g_two_aim : g_hand[hand].aim) * turn_y((off ? -o[4] : o[4]) * k) * tilt_x((float(s.vr_gun_pitch) + o[3]) * k) *
           M3{{c, -sn, 0}, {sn, c, 0}, {0, 0, 1}};
}
float gun_size(int weapon, const Settings& s) { return 1 + s.vr_gun_offset[std::clamp(weapon, 0, 11)][6] / 100; }

// The free hand's grip in front of the weapon takes hold of it: the barrel then follows the line between the hands
// (keeping the angle it had to it), its roll the hand at the trigger.
void hold_with_both(const xr::Input& in, const Settings& s, const ssne::VrGameState& st, bool allowed) {
    const int mh = main_hand(s), oh = 1 - mh;
    for (int h = 0; h < 2; h++) if (!in.hand[h].squeeze) g_two_grip[h] = false;
    const bool pressed = in.hand[oh].squeeze && !g_two_was[oh];
    for (int h = 0; h < 2; h++) g_two_was[h] = in.hand[h].squeeze;
    const int id = st.weapon;
    allowed &= s.vr_two_hands && g_hand[0].ok && g_hand[1].ok && !st.dual && id >= 0 && id != 1 && id != 11;  // (not the pistol, the bomb)
    if (!allowed || (g_two >= 0 && (g_two != oh || !in.hand[oh].squeeze))) g_two = -1;
    if (!allowed) return;
    const V3 to = metres(g_hand[oh].grip - g_hand[mh].grip);
    const V3 z = len(to) > .01f ? norm(to) * -1.f : g_hand[mh].aim.z, side = cross(g_hand[mh].aim.y, z);
    if (len(side) < .2f) return;     // (straight up or down from the hand: no roll to take from it)
    const V3 x = norm(side);
    const M3 line{x, cross(z, x), z};
    if (pressed && g_two < 0) {
        const V3 at = transpose(gun_aim(mh, id, false, s)) * to;
        if (-at.z > .05f && -at.z < 2.5f && std::fabs(at.x) < .18f && at.y > -.35f && at.y < .15f) {
            g_two = oh; g_two_grip[oh] = true;
            g_two_rel = transpose(line) * g_hand[mh].aim;
            buzz(oh, .25f, .025f);
        }
    }
    if (g_two >= 0) g_two_aim = line * g_two_rel;
}
// Game view -> tracking for the gun in a hand. off: the second of two guns (mirrored).
Rigid gun_matrix(int hand, int weapon, bool off, const Settings& s) {
    const Gun& g = kGuns[std::clamp(weapon, 0, 11)];
    V3 grip = g.grip;
    float yaw = g.yaw;
    if (off) { grip.x = -grip.x; yaw = -yaw; }
    const float k = kPi / 180;
    const M3 straight = transpose(turn_y(yaw * k) * tilt_x(g.pitch * k));  // barrel -> straight ahead
    const M3 aim = gun_aim(hand, weapon, off, s), r = aim * straight;
    const float* o = s.vr_gun_offset[std::clamp(weapon, 0, 11)];
    const float n = gun_size(weapon, s);
    const M3 big{r.x * n, r.y * n, r.z * n};
    return {big, g_hand[hand].grip + aim * V3{off ? -o[0] : o[0], o[1], o[2]} * (g_units / 100) - big * grip};
}
V3 muzzle_of(int hand, int weapon, bool off, const Settings& s) {
    V3 m = kGuns[std::clamp(weapon, 0, 11)].muzzle;
    if (off) m.x = -m.x;
    return gun_matrix(hand, weapon, off, s) * m;
}

// ---------------------------------------------------------------- following panels
// A picture in front of the player that stays put until the head has turned away from it, then swings around.
void follow(Follow& f, float dt, float start, float stop, float speed) {
    const float yaw = yaw_of(g_head_r);
    if (!f.set) { f = {true, false, yaw, 0, g_head}; return; }
    const float d = wrap(yaw - f.yaw);
    if (std::fabs(d) > start) f.moving = true;
    if (f.moving) {
        const float step = speed * dt;
        f.yaw = wrap(f.yaw + std::clamp(d, -step, step));
        if (std::fabs(wrap(yaw - f.yaw)) < stop) f.moving = false;
    }
    const V3 off = g_head - f.at;
    if (len(off) > 0.5f * g_units) f.at = f.at + off * std::min(1.f, dt * 4);
}

float g_menu_size = 2.2f;
void place_panel(const Settings& s, float dt) {
    g_menu_size = s.vr_menu_size;
    follow(g_panel, dt, 35 * kPi / 180, 8 * kPi / 180, 90 * kPi / 180);
    const M3 r = turn_y(g_panel.yaw);
    g_panel_pose = pose_of(r, g_panel.at + r * V3{0, 0, -s.vr_menu_distance * g_units});
}

// ---------------------------------------------------------------- weapon wheel
constexpr float kRing = .075f, kReach = .055f, kDepth = .16f, kOuterGap = .11f, kActionStep = .06f, kActionSize = .048f;

V3 wheel_item(int i, float* size = nullptr) {  // in the ring's plane, metres
    const int n = int(g_wheel.items.size());
    if (i < n) {
        const float a = kTau * float(i) / float(std::max(1, n));
        if (size) *size = std::min(.065f, .82f * 2 * g_wheel.radius * std::sin(kPi / float(std::max(3, n))));
        return {std::sin(a) * g_wheel.radius, std::cos(a) * g_wheel.radius, 0};
    }
    const float r = g_wheel.radius + kOuterGap, step = kActionStep / r;
    const float a = kPi + (float(i - n) - (ACTIONS - 1) * .5f) * -step;  // an arc below the ring, left to right
    if (size) *size = kActionSize;
    return {std::sin(a) * r, std::cos(a) * r, 0};
}

void open_wheel(int hand, uint16_t owned, int weapon) {
    Wheel& w = g_wheel;
    w = Wheel{};
    w.open = true;
    w.hand = hand;
    for (int i = 0; i < 12; i++) if (owned & (1 << i)) w.items.push_back(i);
    const float n = float(std::max<size_t>(3, w.items.size()));
    w.radius = std::clamp(kRing / (2 * std::sin(kPi / n)), .12f, .2f);
    const Controller& c = g_hand[hand];
    w.center = c.pos + (c.aim.z * -.32f + V3{0, .04f, 0}) * g_units;
    V3 z = g_head - w.center;
    z.y = 0;
    z = len(z) > 1e-3f ? norm(z) : V3{g_head_r.z.x, 0, g_head_r.z.z};
    w.r = {norm(cross({0, 1, 0}, z)), {0, 1, 0}, z};
    for (size_t i = 0; i < w.items.size(); i++) if (w.items[i] == weapon) w.hover = int(i);
}

void aim_wheel(const xr::Hand& in) {
    Wheel& w = g_wheel;
    const Controller& c = g_hand[w.hand];
    const int n = int(w.items.size());
    const V3 rel = transpose(w.r) * metres(c.pos - w.center), dir = transpose(w.r) * (c.aim.z * -1.f);
    float px = 0, py = 0;
    bool hit = false;
    if (std::hypot(in.stick[0], in.stick[1]) > .3f) {  // the stick picks a weapon too
        const float l = std::hypot(in.stick[0], in.stick[1]);
        px = in.stick[0] / l * w.radius; py = in.stick[1] / l * w.radius; hit = true;
        w.by_stick = true; w.stick_pos = c.pos; w.stick_dir = c.aim.z;
    } else if (w.by_stick && len(metres(c.pos - w.stick_pos)) < .04f && dot(c.aim.z, w.stick_dir) > .97f) {
        return;
    } else if (std::fabs(rel.z) < kDepth && std::hypot(rel.x, rel.y) < w.radius + kOuterGap + kReach) {
        px = rel.x; py = rel.y; hit = true;       // reaching for it
    } else if (dir.z < -.05f && rel.z > 0) {      // pointing at it
        const float t = -rel.z / dir.z;
        if (t > .04f && t < 1.5f) { px = rel.x + dir.x * t; py = rel.y + dir.y * t; hit = true; }
    }
    if (std::hypot(in.stick[0], in.stick[1]) <= .3f) w.by_stick = false;
    if (!hit) return;
    const float r = std::hypot(px, py);
    int best = -1;
    if (r > w.radius + kReach) {                  // beyond the weapons: the action bubbles
        float d = kActionStep * .75f;
        for (int k = 0; k < ACTIONS; k++) {
            const V3 p = wheel_item(n + k);
            const float e = std::hypot(px - p.x, py - p.y);
            if (e < d) { d = e; best = n + k; }
        }
    } else if (r > w.radius * .4f && n > 0) {
        const float step = kTau / float(n), a = std::atan2(px, py);
        best = ((int(std::lround(a / step)) % n) + n) % n;
        // Stays on the current one until clearly past the middle to the next.
        if (w.hover >= 0 && w.hover < n && best != w.hover && std::fabs(wrap(a - step * float(w.hover))) < step * .6f) best = w.hover;
    } else if (r <= w.radius * .4f) best = -1;    // the middle: nothing, letting go changes nothing
    if (best != w.hover && best >= 0) xr::haptic(w.hand, .15f, .015f);
    w.hover = best;
}

void close_wheel(bool take) {
    Wheel& w = g_wheel;
    const int n = int(w.items.size());
    if (take && w.hover >= 0) {
        if (w.hover < n) { ssne::vr_select_weapon(w.items[size_t(w.hover)]); g_weapon_hand = w.hand; }
        else switch (w.hover - n) {
            case ACT_NETRICSA: g_z_pulse = .12f; break;
            case ACT_MENU: g_start_pulse = .12f; break;
            case ACT_SAVE: g_req.save = true; break;
            case ACT_LOAD: g_req.load = true; break;
            case ACT_OPTIONS: g_req.menu = true; break;
        }
    }
    w.open = false;
    g_stick_wait = w.hand;
    g_hold_all = true;
}

// Text as a picture, from the menus' font.
VkImageView make_label(const char* text, float& aspect) {
    ImFontAtlas* a = ImGui::GetIO().Fonts;
    unsigned char* px = nullptr;
    int aw = 0, ah = 0;
    a->GetTexDataAsAlpha8(&px, &aw, &ah);
    ImFont* font = a->Fonts.empty() ? nullptr : a->Fonts[0];
    if (!px || !font) return VK_NULL_HANDLE;
    float width = 0;
    for (const char* c = text; *c; c++) width += font->FindGlyph(ImWchar(*c))->AdvanceX;
    constexpr int kUp = 4;  // (enlarged with hard pixels: the font is small)
    const int w = int(width) + 2, h = int(font->FontSize) + 2;
    std::vector<uint32_t> out(size_t(w * kUp) * size_t(h * kUp), 0x00FFFFFFu);
    float x = 1;
    for (const char* c = text; *c; c++) {
        const ImFontGlyph* g = font->FindGlyph(ImWchar(*c));
        const int sx = int(std::lround(g->U0 * float(aw))), sy = int(std::lround(g->V0 * float(ah)));
        const int gw = int(std::lround((g->U1 - g->U0) * float(aw))), gh = int(std::lround((g->V1 - g->V0) * float(ah)));
        const int dx = int(x + g->X0), dy = 1 + int(g->Y0);
        for (int j = 0; j < gh; j++)
            for (int i = 0; i < gw; i++) {
                const int ox = dx + i, oy = dy + j;
                if (ox < 0 || oy < 0 || ox >= w || oy >= h) continue;
                const uint32_t v = 0x00FFFFFFu | (uint32_t(px[size_t(sy + j) * size_t(aw) + size_t(sx + i)]) << 24);
                for (int q = 0; q < kUp * kUp; q++) out[size_t(oy * kUp + q / kUp) * size_t(w * kUp) + size_t(ox * kUp + q % kUp)] = v;
            }
        x += g->AdvanceX;
    }
    aspect = float(w) / float(h);
    return ssne::vkr_texture(w * kUp, h * kUp, out.data());
}

// A seven-segment digit for the readouts on the guns.
VkImageView make_digit(int n, float& aspect) {
    static const uint8_t kLit[10] = {0x3F, 0x06, 0x5B, 0x4F, 0x66, 0x6D, 0x7D, 0x07, 0x7F, 0x6F};  // top, right x2, bottom, left x2, middle
    static const float kSeg[7][4] = {{0, 1, 1, 1}, {1, 1, 1, .5f}, {1, .5f, 1, 0}, {0, 0, 1, 0}, {0, .5f, 0, 0}, {0, 1, 0, .5f}, {0, .5f, 1, .5f}};
    constexpr int w = 40, h = 64;
    constexpr float kEdge = 7, kThick = 4.2f, kGap = 2.5f;
    std::vector<uint32_t> out(size_t(w) * h);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            float a = 0;
            for (int s = 0; s < 7; s++) {
                if (!((kLit[n] >> s) & 1)) continue;
                const float* k = kSeg[s];
                float x0 = kEdge + k[0] * (w - 2 * kEdge), y0 = kEdge + (1 - k[1]) * (h - 2 * kEdge), x1 = kEdge + k[2] * (w - 2 * kEdge), y1 = kEdge + (1 - k[3]) * (h - 2 * kEdge);
                if (y0 == y1) { x0 += kGap; x1 -= kGap; } else { y0 += kGap; y1 -= kGap; }
                const float px = float(x) + .5f, py = float(y) + .5f;
                const float d = std::hypot(px - std::clamp(px, x0, x1), py - std::clamp(py, y0, y1));
                a = std::max(a, std::clamp(kThick + .5f - d, 0.f, 1.f));
            }
            out[size_t(y) * w + x] = 0x00FFFFFFu | (uint32_t(a * 255 + .5f) << 24);
        }
    aspect = float(w) / h;
    return ssne::vkr_texture(w, h, out.data());
}

void add_quad(std::vector<ssne::VkrQuad>& out, V3 c, V3 r, V3 u, VkImageView tex, const float* uv, uint32_t rgb, float alpha, float round = 0, float arc = 1) {
    ssne::VkrQuad q;
    q.center[0] = c.x; q.center[1] = c.y; q.center[2] = c.z;
    q.right[0] = r.x; q.right[1] = r.y; q.right[2] = r.z;
    q.up[0] = u.x; q.up[1] = u.y; q.up[2] = u.z;
    q.tex = tex;
    if (uv) memcpy(q.uv, uv, 16);
    for (int i = 0; i < 3; i++) q.color[i] = float((rgb >> (16 - 8 * i)) & 255) / 255.f;
    q.color[3] = alpha;
    q.round = round; q.arc = arc;
    out.push_back(q);
}
float fade(float v, float from, float to) { const float t = std::clamp((v - from) / (to - from), 0.f, 1.f); return t * t * (3 - 2 * t); }

// ---------------------------------------------------------------- readouts on the guns
void readout_quads(std::vector<ssne::VkrQuad>& out, int hand, bool off, const ssne::VrGameState& st, const Settings& s) {
    const int id = g_tag.weapon;
    if (id <= 0 || id > 11 || st.weapon != id || st.max_ammo[id] <= 0) return;
    if (!g_digit[0]) for (int i = 0; i < 10; i++) g_digit[i] = make_digit(i, g_digit_aspect[i]);
    const M3 aim = gun_aim(hand, id, off, s), r = aim * tilt_x(-30 * kPi / 180);  // faces the shooter, leaning back
    V3 at = kReadout[id];
    if (off) at.x = -at.x;
    const float hh = .0125f * g_units, dw = .0085f * g_units;
    const float* o = s.vr_gun_offset[id];
    const V3 c = g_hand[hand].grip + aim * (at * gun_size(id, s) + V3{off ? -o[0] : o[0], o[1], o[2]} * (g_units / 100)) + r.y * hh;
    if (dot(norm(g_head - c), r.z) < .15f) return;  // seen from behind
    const int have = std::clamp(st.ammo[id], 0, 999), places = std::max(2, have > 99 ? 3 : have > 9 ? 2 : 1);
    const bool low = have * 10 <= st.max_ammo[id];
    const uint32_t col = !low ? 0x7CE8FF : std::fmod(g_time, .6) < .4 ? 0xFF4030 : 0x702018;
    add_quad(out, c, r.x * (dw * (float(places) + .5f)), r.y * hh, VK_NULL_HANDLE, nullptr, 0x05080C, .85f);
    for (int i = 0, v = have; i < places; i++, v /= 10) {
        if (i > 0 && v == 0) break;
        const float x = dw * float(places - 1 - 2 * i), h = hh * .92f, w = h * g_digit_aspect[v % 10];
        if (g_digit[v % 10]) add_quad(out, c + r.x * x + r.z * (.001f * g_units), r.x * w, r.y * h, g_digit[v % 10], nullptr, col, 1);
    }
}

// ---------------------------------------------------------------- the sniper scope
// Draws what the scope sees and says where its glass is. The picture is taken at the muzzle, so the cross is where the
// shot goes; the glass shows it magnified along each eye's line of sight.
ssne::VkrEyes::Lens draw_scope(const Rigid& scene, const Settings& s) {
    ssne::VkrEyes::Lens l;
    const int mh = main_hand(s);
    const bool was = g_scope;
    g_scope = false;
    if (g_tag.weapon != kSniper || !g_hand[mh].ok || g_vehicle || g_wheel.open || g_menu_open) return l;
    const M3 aim = gun_aim(mh, kSniper, false, s);
    const float* o = s.vr_gun_offset[kSniper];
    const V3 at = g_hand[mh].grip + aim * (kScopeLens * gun_size(kSniper, s) + V3{o[0], o[1], o[2]} * (g_units / 100) + V3{0, 0, .002f});
    const V3 to = metres(at - g_head);
    const float d = len(to), in_line = d > .01f ? dot(norm(to), aim.z * -1.f) : 1.f;
    g_scope = d < (was ? .4f : .32f) && in_line > (was ? .75f : .85f);  // an eye is behind it
    if (!g_scope && (!s.vr_scope_live || low_spec(s) || d > 1.2f || in_line < .5f)) return l;
    ssne::VkrPanel p;
    p.scope = true;
    p.w = p.h = low_spec(s) ? 768 : 1280;
    const float half = kScopeEdge / std::clamp(s.vr_scope_zoom * kScopeSteps[g_scope_step], 1.5f, 24.f);
    p.tan[0] = p.tan[3] = -half; p.tan[1] = p.tan[2] = half;
    put(inverse(Rigid{aim, muzzle_of(mh, kSniper, false, s)}) * scene, p.view);
    ssne::vkr_draw_panel(p);
    const V3 r = aim.x * (kScopeRadius * gun_size(kSniper, s)), u = aim.y * (kScopeRadius * gun_size(kSniper, s));
    l.on = true; l.bold = g_scope; l.edge = kScopeEdge;
    l.center[0] = at.x; l.center[1] = at.y; l.center[2] = at.z;
    l.right[0] = r.x; l.right[1] = r.y; l.right[2] = r.z;
    l.up[0] = u.x; l.up[1] = u.y; l.up[2] = u.z;
    return l;
}

// ---------------------------------------------------------------- the HUD on the wrists
// Parts of the game's HUD picture: health and armor, ammunition (left, top, right, bottom).
constexpr float kHudParts[2][4] = {{.02f, .72f, .37f, .99f}, {.83f, .825f, .99f, .99f}};

// Watch faces on the back of the forearms, read with the arm across the chest; they fade when turned away from the eyes
// or while the hand aims ahead.
void wrist_quads(std::vector<ssne::VkrQuad>& out, const Settings& s) {
    const VkImageView hud = ssne::vkr_hud_view();
    if (!hud) return;
    for (int h = 0; h < 2; h++) {
        if (!g_hand[h].ok) continue;
        const float* part = kHudParts[h == main_hand(s) ? 1 : 0];
        const M3& a = g_hand[h].aim;
        M3 face = M3{a.z * (h ? 1.f : -1.f), a.x * (h ? 1.f : -1.f), a.y} * tilt_x(35 * kPi / 180);  // its top edge up, towards the eyes
        V3 c = g_hand[h].pos + (a.y * .035f + a.z * .11f) * g_units;
        float alpha = fade(dot(norm(g_head - c), face.z), .45f, .75f) * (1 - fade(dot(a.z * -1.f, norm(g_hand[h].pos - g_head)), .3f, .55f));
        if (seated()) {  // on the cuff of the glove that is drawn there, turned upright and somewhat towards the eyes
            const V3 back = norm(g_glove[h].r.x) * (h ? 1.f : -1.f);
            c = g_glove[h] * V3{h ? .085f : -.085f, .137f, 0} + back * (.012f * g_units);
            const V3 eye = norm(g_head - c);
            alpha = fade(dot(eye, back), -.1f, .2f);
            const V3 z = norm(back + eye * .8f), x = norm(cross(g_head_r.y, z));
            face = {x, cross(z, x), z};
        }
        if (alpha < .02f) continue;
        const float k = float(s.vr_wrist_size) / 100 * g_units * (h == main_hand(s) ? 1.4f : 1.f) * .5f;
        const V3 r = face.x * ((part[2] - part[0]) * k), u = face.y * ((part[3] - part[1]) * k * .75f);
        add_quad(out, c, r * 1.05f, u * 1.05f, VK_NULL_HANDLE, nullptr, 0x0A0E14, .55f * alpha);
        add_quad(out, c + face.z * (.001f * g_units), r, u, hud, part, 0xFFFFFF, alpha);
        out.back().premultiplied = true;
    }
}

// ---------------------------------------------------------------- driving
const cabin::Model& cabin_model() { return cabin::model(g_tag.vehicle_kind == 2 ? "submarine" : "jeep"); }
Rigid pivot_of(const char* name) {
    const cabin::Part* p = cabin::part(cabin_model(), name);
    return p ? get(p->pivot) : Rigid{};
}
M3 spin(float a) { const float c = std::cos(a), s = std::sin(a); return {{c, 0, -s}, {0, 1, 0}, {s, 0, c}}; }  // about y, to the left
V3 stick_axis() { return norm({std::sin(g_drive.side), std::cos(g_drive.side) * std::cos(g_drive.back), std::sin(g_drive.back)}); }
V3 lever_axis() { return {0, std::cos(g_drive.throttle), -std::sin(g_drive.throttle)}; }

void steer_by_hand(const xr::Input& in, float dt) {
    Driving& d = g_drive;
    if (!seated() || g_need_anchor) { d = Driving{}; return; }
    // How fast the vehicle moves, for its instrument.
    const V3 now{g_tag.body[3], g_tag.body[7], g_tag.body[11]};
    if (d.last_t < 0) { d.last = now; d.last_t = g_time; }
    if (g_time - d.last_t > .1) {
        const float v = len(now - d.last) / float(g_time - d.last_t);
        if (v < 200) d.speed += (v - d.speed) * .35f;
        d.last = now; d.last_t = g_time;
    }
    const Rigid seat = seat_from_tracking();
    const bool jeep = g_tag.vehicle_kind == 1;
    const Rigid wheel = inverse(pivot_of("wheel"));
    const V3 stick = pivot_of("stick").t, lever = pivot_of("throttle").t;
    float turned = 0;
    int hands = 0;
    bool stick_held = false;
    for (int h = 0; h < 2; h++) {
        const bool squeeze = in.hand[h].squeeze, pressed = squeeze && !d.squeezed[h];
        d.squeezed[h] = squeeze;
        if (!squeeze) {
            if (d.held[h] == THROTTLE && std::fabs(d.throttle) < .12f) d.throttle = 0;
            d.held[h] = NOTHING;
        }
        if (!squeeze || !g_hand[h].ok) { stick_held |= d.held[h] == STICK; continue; }
        const V3 p = seat * g_hand[h].grip;
        if (jeep) {
            const V3 q = wheel * p;
            const float r = std::hypot(q.x, q.z), a = std::atan2(-q.z, q.x);
            if (pressed && std::fabs(r - kRim) < .11f && std::fabs(q.y) < .14f) {
                d.held[h] = WHEEL; d.at[h] = a; d.rel[h] = a - d.angle;
                xr::haptic(h, .25f, .025f);
            } else if (d.held[h] == WHEEL) {
                if (r > .06f) { turned += wrap(a - d.at[h]); hands++; }  // (at the hub the direction means nothing)
                d.at[h] = a;
            }
            continue;
        }
        const float yaw = yaw_of(seat.r * g_hand[h].hold);
        if (pressed) {
            const V3 to_stick = p - (stick + stick_axis() * kStickLength), to_lever = p - (lever + lever_axis() * kLeverLength);
            const bool taken = d.held[1 - h] == STICK;
            if (len(to_lever) < .17f && len(to_lever) < len(to_stick) && d.held[1 - h] != THROTTLE) { d.held[h] = THROTTLE; d.off[h] = to_lever; }
            else if (len(to_stick) < .19f && !taken) { d.held[h] = STICK; d.off[h] = to_stick; d.at[h] = yaw; }
            if (d.held[h]) xr::haptic(h, .25f, .025f);
        }
        if (d.held[h] == STICK) {
            const V3 at = (p - d.off[h] - stick) * (1 / kStickLength);
            d.side = std::clamp(std::asin(std::clamp(at.x, -.9f, .9f)), -kStickMax, kStickMax);
            d.back = std::clamp(std::asin(std::clamp(at.z, -.9f, .9f)), -kStickMax, kStickMax);
            d.twist = std::clamp(wrap(yaw - d.at[h]), -.8f, .8f);
            stick_held = true;
        } else if (d.held[h] == THROTTLE) {
            const float before = d.throttle;
            d.throttle = std::clamp(std::asin(std::clamp(-(p.z - d.off[h].z - lever.z) / kLeverLength, -.9f, .9f)), -kLeverMax, kLeverMax);
            if ((before > .12f || before < -.12f) && std::fabs(d.throttle) <= .12f) xr::haptic(h, .3f, .02f);  // the notch in the middle
        }
    }
    const float back = std::exp(-dt * 7);  // let go, the wheel and the stick spring back
    if (hands) d.angle = std::clamp(d.angle + turned / float(hands), -.75f * kPi, .75f * kPi);
    else if (d.held[0] != WHEEL && d.held[1] != WHEEL) d.angle *= back;
    if (!stick_held) { d.side *= back; d.back *= back; d.twist *= back; }
}

// Everything of the cabin and the hands, where it is now (tracking).
void cabin_meshes(std::vector<ssne::VkrMesh>& out, const ssne::VrGameState& st) {
    const Rigid seat = seat_from_tracking(), to = inverse(seat);
    const cabin::Model& m = cabin_model();
    const Driving& d = g_drive;
    auto dial = [](float f) { return Rigid{spin((135 - 270 * std::clamp(f, 0.f, 1.f)) * kPi / 180), {}}; };
    const V3 up = stick_axis(), z = norm(cross({1, 0, 0}, up));
    for (int i = 0; i < m.count; i++) {
        const cabin::Part& p = m.parts[i];
        const std::string n = p.name;
        Rigid move;
        if (n == "wheel") move.r = spin(d.angle);
        else if (n == "speed") move = dial(d.speed / kUnitsPerMetre * 3.6f / 160);
        else if (n == "health") move = dial(st.health / 200);
        else if (n == "gas") move.r = tilt_x(-.35f * std::max(0.f, d.gas));
        else if (n == "brake") move.r = tilt_x(-.35f * std::max(0.f, -d.gas));
        else if (n == "stick") move.r = M3{cross(up, z), up, z} * spin(-d.twist);
        else if (n == "throttle") move.r = tilt_x(-d.throttle);
        ssne::VkrMesh k;
        k.first = p.first; k.count = p.count;
        put(to * get(p.pivot) * move, k.place);
        memcpy(k.light, m.light, sizeof(k.light));
        out.push_back(k);
    }
    const Rigid wheel = pivot_of("wheel");
    for (int h = 0; h < 2; h++) {
        if (!g_hand[h].ok) continue;
        M3 r = g_hand[h].hold;
        V3 at = g_hand[h].grip, along;   // along: what the fist holds
        if (d.held[h] == WHEEL) {
            const float a = d.rel[h] + d.angle, c = std::cos(a), sn = std::sin(a);
            at = to * (wheel * V3{kRim * c, 0, -kRim * sn}); along = to.r * (wheel.r * V3{-sn, 0, -c});
        } else if (d.held[h] == STICK) {
            at = to * (pivot_of("stick").t + up * (kStickLength - .01f)); along = to.r * up;
        } else if (d.held[h] == THROTTLE) {
            at = to * (pivot_of("throttle").t + lever_axis() * kLeverLength); along = to.r * V3{1, 0, 0};
        }
        if (d.held[h]) {  // the hand turns as little as it must to fit
            if (dot(along, r.z) < 0) along = along * -1.f;
            const V3 x = norm(r.x - along * dot(r.x, along));
            r = {x, cross(along, x), along};
        }
        const cabin::Part* p = cabin::part(cabin::model(d.held[h] || d.squeezed[h] ? "hand_grip" : "hand_open"), "body");
        if (!p) continue;
        const float k = g_units / kUnitsPerMetre;
        g_glove[h] = {{r.x * k, r.y * k, r.z * k}, at};
        ssne::VkrMesh v;
        v.first = p->first; v.count = p->count;
        put({{r.x * (h ? k : -k), r.y * k, r.z * k}, at}, v.place);  // (the left one is the mirrored right one)
        for (int i = 0; i < 3; i++) v.light[i] = .25f + .75f * m.light[i];
        out.push_back(v);
    }
}

void wheel_quads(std::vector<ssne::VkrQuad>& out, const ssne::VrGameState& st) {
    const Wheel& w = g_wheel;
    const int n = int(w.items.size());
    if (!g_label[0]) {
        for (int i = 0; i < 12 + ACTIONS; i++) g_label[i] = make_label(i < 12 ? kNames[i] : kActionNames[i - 12], g_label_aspect[i]);
        for (int i = 0; i < ACTIONS; i++) g_short[i] = make_label(kActionShort[i], g_short_aspect[i]);
    }
    const VkImageView icons = ssne::vkr_hud_icons();
    auto add = [&](V3 p, float hw, float hh, float layer, VkImageView tex, const float* uv, uint32_t rgb, float alpha, float round, float arc) {
        add_quad(out, w.center + w.r * V3{p.x, p.y, layer * .0015f} * g_units, w.r.x * (hw * g_units), w.r.y * (hh * g_units), tex, uv, rgb, alpha, round, arc);
    };
    for (int i = 0; i < n + ACTIONS; i++) {
        float size = 0;
        const V3 p = wheel_item(i, &size);
        const bool hot = i == w.hover;
        const float k = size * .5f * (hot ? 1.3f : 1.f), z = hot ? 4.f : 0.f;
        add(p, k, k, z, VK_NULL_HANDLE, nullptr, hot ? 0x3A4A66 : 0x10141C, hot ? .9f : .72f, 1, 1);
        if (i >= n) {
            const int a = i - n;
            const float tw = k * .72f;
            if (g_short[a]) add(p, tw, tw / std::max(.1f, g_short_aspect[a]), z + 1, g_short[a], nullptr, 0xFFFFFF, 1, 0, 1);
            continue;
        }
        const int id = w.items[size_t(i)];
        const int have = st.ammo[id], max = st.max_ammo[id];
        const float f = max > 0 ? std::clamp(float(have) / float(max), 0.f, 1.f) : 1.f;
        const uint32_t col = max <= 0 ? 0x5AA0FF : f < 1 / 3.f ? 0xE8443C : f < 2 / 3.f ? 0xF2C230 : 0x4CC45A;
        add(p, k, k, z + 1, VK_NULL_HANDLE, nullptr, 0x000000, .5f, 1.86f, 1);
        if (f > 0) add(p, k, k, z + 2, VK_NULL_HANDLE, nullptr, col, max <= 0 ? .4f : .95f, 1.86f, f);
        const short* r = kIcons[id];
        const float iw = float(r[2] - r[0]), ih = float(r[3] - r[1]), uv[4] = {r[0] / 512.f, r[1] / 512.f, r[2] / 512.f, r[3] / 512.f};
        const float hw = k * std::min(.72f, .6f * iw / ih);
        if (icons) add(p, hw, hw * ih / iw, z + 3, icons, uv, 0xFFFFFF, max > 0 && have <= 0 ? .35f : 1.f, 0, 1);
        else if (g_label[id]) add(p, hw, hw / g_label_aspect[id], z + 3, g_label[id], nullptr, 0xFFFFFF, 1, 0, 1);
    }
    if (w.hover >= 0) {  // its name in the middle
        const int l = w.hover < n ? w.items[size_t(w.hover)] : 12 + w.hover - n;
        const float hw = std::min(w.radius * .62f, .011f * g_label_aspect[l]);
        if (g_label[l]) add({0, 0, 0}, hw, hw / g_label_aspect[l], 6, g_label[l], nullptr, 0xFFFFFF, 1, 0, 1);
        const int max = l < 12 ? st.max_ammo[l] : 0;
        if (max > 0) {  // and its ammunition
            static VkImageView none = VK_NULL_HANDLE;
            static float none_aspect = 1;
            if (!none) none = make_label("Out of ammo", none_aspect);
            const int have = std::clamp(st.ammo[l], 0, 999), places = have > 99 ? 3 : have > 9 ? 2 : 1;
            const float y = -.028f, hh = .0085f;
            if (have == 0 && none) add({0, y, 0}, hh * none_aspect, hh, 6, none, nullptr, 0xFF5040, 1, 0, 1);
            if (!g_digit[0]) for (int i = 0; i < 10; i++) g_digit[i] = make_digit(i, g_digit_aspect[i]);
            for (int i = 0, v = have; have > 0 && i < places; i++, v /= 10)
                if (g_digit[v % 10]) add({.006f * float(places - 1 - 2 * i), y, 0}, hh * g_digit_aspect[v % 10], hh, 6, g_digit[v % 10], nullptr, have * 10 <= max ? 0xFF5040 : 0x7CE8FF, 1, 0, 1);
        }
    }
}

// ---------------------------------------------------------------- input
void deadzone(float& x, float& y, float dz) {
    const float m = std::hypot(x, y);
    if (m <= dz) { x = y = 0; return; }
    const float k = std::min(1.f, (m - dz) / (1 - dz)) / m;
    x *= k; y *= k;
}

Buttons buttons(const xr::Input& in) {
    Buttons b;
    b.reload = in.reload; b.use = in.use; b.jump = in.jump; b.netricsa = in.netricsa; b.menu = in.menu;
    for (int h = 0; h < 2; h++) {
        const xr::Hand& o = in.hand[h];
        b.trigger[h] = o.trigger > .5f; b.grip[h] = o.squeeze; b.wheel[h] = o.wheel;
        b.stick[h] = o.stick_click && !in.hand[1 - h].stick_click && std::hypot(o.stick[0], o.stick[1]) < .4f;
    }
    return b;
}

void game_input(const xr::Frame& f, const Settings& s, const ssne::VrGameState& st, bool menu_open) {
    const xr::Input& in = f.input;
    const float dt = float(f.dt);
    const int mh = main_hand(s), oh = 1 - mh;
    g_pad = Pad{};
    g_start_pulse = std::max(0.f, g_start_pulse - dt);
    g_z_pulse = std::max(0.f, g_z_pulse - dt);
    g_x_pulse = std::max(0.f, g_x_pulse - dt);
    g_y_pulse = std::max(0.f, g_y_pulse - dt);

    // Both sticks pressed for a moment: recenter.
    const ControllerKind kind = controller_kind(xr::controller());
    const bool vive_chord = kind == ControllerKind::Vive && in.hand[0].squeeze && in.hand[1].squeeze && in.hand[0].wheel;  // (no sticks to press)
    if ((in.hand[0].stick_click && in.hand[1].stick_click) || vive_chord) {
        if (g_chord_t >= 0 && (g_chord_t += dt) > .35f) { recenter(); g_chord_t = -1; }
    } else g_chord_t = 0;

    // Menu button: a tap pauses the game, held it opens the VR options.
    if (in.menu) {
        g_menu_t = std::max(0.f, g_menu_t) + dt;
        if (g_menu_t > .6f && !g_menu_long) { g_menu_long = true; g_req.menu = true; }
    } else {
        if (g_menu_t >= 0 && !g_menu_long) { if (menu_open) g_req.menu = true; else g_start_pulse = .12f; }
        g_menu_t = -1;
        g_menu_long = false;
    }

    const bool any_trigger = in.hand[0].trigger > .5f || in.hand[1].trigger > .5f;
    if (g_hold_all && !any_trigger && !in.reload && !in.use && !in.jump && !in.netricsa && !in.hand[0].squeeze && !in.hand[1].squeeze &&
        !in.hand[0].wheel && !in.hand[1].wheel) g_hold_all = false;

    // The wheel: open while its button is held.
    if (g_wheel.open) {
        if (menu_open || !g_playing || !g_hand[g_wheel.hand].ok || !in.focused) close_wheel(false);
        else if (!in.hand[g_wheel.hand].wheel) close_wheel(true);  // (what was lit: the stick may spring back in the same moment)
        else aim_wheel(in.hand[g_wheel.hand]);
    } else if (g_playing && !menu_open) {  // (driving: without the weapons, for NETRICSA and the other actions)
        static bool was[2];
        for (int h = 0; h < 2; h++) {
            if (in.hand[h].wheel && !was[h] && g_hand[h].ok && !g_wheel.open && !vive_chord) { open_wheel(h, g_vehicle ? uint16_t(0) : st.owned, st.weapon); xr::haptic(h, .2f, .02f); }
            was[h] = in.hand[h].wheel;
        }
    }
    {   // The settings: the buttons that select and go back in the game's menus click and close here (a grip is the right button).
        Buttons b = buttons(in);
        b.grip[0] = b.grip[1] = b.trigger[0] = b.trigger[1] = b.menu = false;
        const MenuKeys k = menu_keys(kind, b);
        static bool was_back = false;
        g_click = menu_open && k.a;
        if (menu_open && k.b && !was_back) g_req.menu = true;
        was_back = k.b;
    }
    hold_with_both(in, s, st, g_playing && !g_vehicle && !menu_open && !g_wheel.open);
    if (menu_open) { g_hold_all = true; return; }
    const bool flat = !g_playing && ssne::player_control_active();  // split screen: played on the panel
    static bool was_flat = false;
    if (flat != was_flat) { was_flat = flat; g_hold_all = true; }

    float lx = in.hand[0].stick[0], ly = in.hand[0].stick[1], rx = in.hand[1].stick[0], ry = in.hand[1].stick[1];
    if (s.vr_swap_sticks) { std::swap(lx, rx); std::swap(ly, ry); }
    deadzone(lx, ly, .15f);
    bool move_click = in.hand[s.vr_swap_sticks ? 1 : 0].stick_click, turn_click = in.hand[s.vr_swap_sticks ? 0 : 1].stick_click;
    if (move_click && turn_click) move_click = turn_click = false;  // (recentering)
    if (g_stick_wait >= 0 && std::hypot(in.hand[g_stick_wait].stick[0], in.hand[g_stick_wait].stick[1]) < .3f) g_stick_wait = -1;
    const int stick_hand = g_wheel.open ? g_wheel.hand : g_stick_wait;  // that one picks in the wheel
    if (stick_hand == (s.vr_swap_sticks ? 1 : 0)) lx = ly = 0;
    if (stick_hand == (s.vr_swap_sticks ? 0 : 1)) rx = ry = 0;
    // Whatever the game may want beyond the usual: a pressed stick makes the move stick the D-pad, the turn stick the
    // C-stick.
    if (move_click) {
        g_pad.up = ly > .5f; g_pad.down = ly < -.5f; g_pad.left = lx < -.5f; g_pad.right = lx > .5f;
        lx = ly = 0;
    }
    if (turn_click) { g_pad.cx = rx; g_pad.cy = ry; rx = ry = 0; }
    if (g_playing && !(g_vehicle && g_tag.vehicle_kind == 2)) {
        if (std::fabs(ry) < .4f) g_flicked = false;
        else if (std::fabs(ry) > .75f && std::fabs(rx) < .5f && !g_flicked) { g_flicked = true; (ry > 0 ? g_y_pulse : g_x_pulse) = .1f; }
    }
    g_pad.x = g_x_pulse > 0; g_pad.y = g_y_pulse > 0;
    g_pad.start = g_start_pulse > 0;
    g_pad.z = g_z_pulse > 0 || in.netricsa;
    if (g_pad.start || g_pad.z) g_paused_at = g_time;

    if (g_playing && !g_vehicle) {
        if (s.vr_move_dir > 0 && g_hand[s.vr_move_dir - 1].ok) {  // walk where that hand points
            const float d = wrap(yaw_of(g_hand[s.vr_move_dir - 1].aim) - yaw_of(g_head_r)), c = std::cos(d), sn = std::sin(d);
            const float x = lx * c + ly * sn, y = ly * c - lx * sn;
            lx = x; ly = y;
        }
        g_pad.lx = lx; g_pad.ly = ly;
        if (s.vr_snap_turn) {
            if (std::fabs(rx) < .4f) g_snapped = false;
            else if (std::fabs(rx) > .7f && !g_snapped) { g_snapped = true; turn((rx > 0 ? 1.f : -1.f) * s.vr_snap_angle * kPi / 180); }
        } else if (std::fabs(rx) > .15f) {
            const float v = (std::fabs(rx) - .15f) / .85f;
            turn((rx > 0 ? v : -v) * s.vr_turn_speed * kPi / 180 * dt);
        }
        if (g_hold_all) return;
        const bool both_fire = st.dual && has_reload_button(kind);  // a gun in each hand: each trigger fires
        g_pad.r = in.hand[mh].trigger > .5f || (both_fire && in.hand[oh].trigger > .5f);
        g_pad.b = (!both_fire && in.hand[oh].trigger > .5f) || in.reload;
        g_pad.a = in.use;
        g_pad.l = in.jump || (grips_jump(kind) && ((in.hand[0].squeeze && !g_two_grip[0]) || (in.hand[1].squeeze && !g_two_grip[1])));
        // The sniper rifle: its scope works whenever it is held to the eye, so the game's own zoom (which takes the
        // rifle away) isn't used; the button changes the magnification.
        if (st.weapon == kSniper && !st.zoomed) {
            if (g_pad.b && !g_scope_btn) { g_scope_step = (g_scope_step + 1) % 3; xr::haptic(mh, .15f, .02f); }
            g_scope_btn = g_pad.b;
            g_pad.b = false;
        } else g_scope_btn = g_pad.b;
    } else if (g_playing) {  // driving: steer with either stick
        const Driving& d = g_drive;
        auto held = [&](Hold what) { return d.held[0] == what || d.held[1] == what; };
        if (d.throttle != 0 && std::hypot(lx, ly) < .2f) ly = std::clamp(d.throttle / (kLeverMax * .9f), -1.f, 1.f);
        g_pad.lx = lx; g_pad.ly = ly;
        g_drive.gas += (ly - g_drive.gas) * std::min(1.f, dt * 12);
        if (!turn_click) {
            g_pad.cx = std::fabs(rx) > std::fabs(lx) ? rx : lx;
            if (g_tag.vehicle_kind == 2) g_pad.cy = ry;
        }
        if (held(WHEEL)) g_pad.cx = std::clamp(-d.angle / (.5f * kPi), -1.f, 1.f);
        if (held(STICK)) {
            float x = std::clamp(d.side / (kStickMax * .9f) + d.twist / .7f, -1.f, 1.f), y = std::clamp(d.back / (kStickMax * .9f), -1.f, 1.f);
            deadzone(x, y, .1f);
            g_pad.cx = x; g_pad.cy = -y;  // pulled: up (the game dives with its stick up)
        }
        if (g_hold_all) return;
        g_pad.r = in.hand[mh].trigger > .5f;
        g_pad.b = in.hand[oh].trigger > .5f || in.reload;
        g_pad.a = in.use;
        g_pad.l = in.jump || (grips_jump(kind) && ((in.hand[0].squeeze && !g_drive.held[0]) || (in.hand[1].squeeze && !g_drive.held[1])));
    } else if (flat) {
        g_pad.lx = lx; g_pad.ly = ly;
        if (!turn_click) { g_pad.cx = rx; g_pad.cy = ry; }
        if (g_hold_all) return;
        g_pad.r = in.hand[mh].trigger > .5f;
        g_pad.b = in.hand[oh].trigger > .5f || in.reload;
        g_pad.a = in.use;
        g_pad.l = in.jump || (grips_jump(kind) && (in.hand[0].squeeze || in.hand[1].squeeze));
        g_pad.x = in.hand[0].wheel; g_pad.y = in.hand[1].wheel;
    } else {                 // menus, films
        g_pad.lx = lx; g_pad.ly = ly;
        if (!turn_click) { g_pad.cx = rx; g_pad.cy = ry; }
        if (g_hold_all) return;
        const ControllerKind c = kind;
        Buttons b = buttons(in);
        b.menu = g_start_pulse > 0;  // (a tap; held it opens the VR options)
        if (c == ControllerKind::Simple) g_pad.start = false;
        const MenuKeys k = menu_keys(c, b);
        g_pad.a = k.a; g_pad.b = k.b;
        g_pad.x = k.x; g_pad.y = k.y;  // (Add / Delete Player, Default Settings)
    }
}

} // namespace

bool low_spec(const Settings& s) {
#if defined(__aarch64__) || defined(_M_ARM64)
    return s.vr_low_spec != 0;   // running on the headset itself
#else
    return s.vr_low_spec == 1;
#endif
}

void recenter() { g_need_anchor = g_need_height = true; g_panel.set = g_hud.set = false; }

void begin_session(const Settings&) {
    recenter();
    g_level_seen = false;
    g_worn = {};
    g_two = -1;
    g_behind = false;
    g_stats_known = false;
    g_hold_all = true;
    g_wheel.open = false;
}

// The headset was lying somewhere (nothing on a head keeps this still) and then put on: what counted as the eyes'
// height and the front was the table's.
static void watch_headset() {
    auto& w = g_worn;
    const V3 dir = g_head_r.z;
    if (len(metres(g_head - w.at)) > .004f || dot(dir, w.dir) < .99997f) {
        if (!w.lay || w.since == 0) { w.at = g_head; w.dir = dir; }
        w.since = g_time;
    } else if (g_time - w.since > 3) w.lay = true;
    if (!w.lay || len(metres(g_head - w.at)) < .25f) { w.settled = g_time; w.settle = g_head; return; }
    if (len(metres(g_head - w.settle)) > .05f) { w.settle = g_head; w.settled = g_time; }
    if (g_time - w.settled < 1) return;
    w = {};
    recenter();
}

bool weapon_left(const Settings& s) { return main_hand(s) == 0; }

std::string debug_line() {
    char b[400];
    const ssne::VrGameState st = ssne::vr_game_state();
    snprintf(b, sizeof(b), "yaw %.1f head %.1f anchor %.2f %.2f %.2f headpos %.2f %.2f %.2f cam %.2f %.2f %.2f walked %.2f %.2f weapon %d shots %u health %.0f vehicle %d zoomed %d wheel %d hover %d hands %d%d frames %u game %llu fps %.0f",
             g_yaw * 180 / kPi, yaw_of(g_head_r) * 180 / kPi, g_anchor.x, g_anchor.y, g_anchor.z, g_head.x, g_head.y, g_head.z,
             g_tag.cam[3], g_tag.cam[7], g_tag.cam[11], g_walk_x, g_walk_z, st.weapon, st.shots[0] + st.shots[1], st.health, int(g_vehicle), int(st.zoomed) + 10 * int(g_scope), int(g_wheel.open), g_wheel.hover, int(g_hand[0].ok), int(g_hand[1].ok), g_frames, (unsigned long long)ssne::vkr_stats().frames, g_fps);
    char c[160];
    snprintf(c, sizeof(c), " level %d behind %d kept %d two %d main %d speed %.1f", int(st.in_level), int(g_behind), int(ssne::vkr_has_kept_frame()), g_two, g_weapon_hand, g_motion.speed);
    return std::string(b) + c;
}
std::string pad_line() {
    const Pad& p = g_pad;
    std::string o;
    const std::pair<bool, const char*> all[] = {{p.a, "A "}, {p.b, "B "}, {p.x, "X "}, {p.y, "Y "}, {p.l, "L "}, {p.r, "R "}, {p.z, "Z "}, {p.start, "START "},
                                                {p.up, "UP "}, {p.down, "DOWN "}, {p.left, "LEFT "}, {p.right, "RIGHT "}, {p.lx < -.5f, "stick-left "}, {p.lx > .5f, "stick-right "},
                                                {p.ly > .5f, "stick-up "}, {p.ly < -.5f, "stick-down "}, {p.cx < -.5f, "C-left "}, {p.cx > .5f, "C-right "}, {p.cy > .5f, "C-up "}, {p.cy < -.5f, "C-down "},
                                                {g_wheel.open, "[wheel] "}, {g_menu_open, "[menu] "}, {g_playing, "[level] "}, {g_vehicle, "[vehicle] "}};
    for (const auto& [on, name] : all) if (on) o += name;
    return o + "yaw " + std::to_string(int(std::lround(g_yaw * 180 / kPi)));
}
bool playing() { return g_playing; }
bool behind_menu() { return g_behind; }
const Pad& pad() { return g_pad; }
Requests take_requests() { Requests r = g_req; g_req = {}; return r; }

void update(const xr::Frame& f, const Settings& s, bool menu_open) {
    const float dt = float(f.dt);
    const float units = kUnitsPerMetre / std::clamp(s.vr_world_scale, .5f, 2.f);
    if (units != g_units) {  // same place in the room
        const float k = units / g_units;
        g_anchor = g_anchor * k; g_seat_anchor = g_seat_anchor * k; g_panel.at = g_panel.at * k; g_hud.at = g_hud.at * k;
        g_units = units;
    }
    xr::request_rate(float(s.vr_rate ? s.vr_rate : low_spec(s) ? 72 : 0));
    if (f.recentered) recenter();
    if (f.head.valid) { g_head_r = from_quat(f.head.q); g_head = V3{f.head.p[0], f.head.p[1], f.head.p[2]} * g_units; }
    for (int h = 0; h < 2; h++) {
        const xr::Hand& i = f.input.hand[h];
        Controller& c = g_hand[h];
        c.ok = i.aim.valid && i.grip.valid;
        if (!c.ok) continue;
        c.aim = from_quat(i.aim.q);
        c.hold = from_quat(i.grip.q);
        c.pos = V3{i.aim.p[0], i.aim.p[1], i.aim.p[2]} * g_units;
        c.grip = V3{i.grip.p[0], i.grip.p[1], i.grip.p[2]} * g_units;
        c.trigger = i.trigger;
    }
    g_menu_open = menu_open;
    g_cockpit = s.vr_cockpit;
    g_level_horizon = s.vr_level_horizon; g_smooth_vehicle = s.vr_smooth_vehicle;
    if (s.vr_left_handed != g_was_left_handed) { g_was_left_handed = s.vr_left_handed; g_weapon_hand = -1; }
    g_time += dt;
    if (f.head.valid) watch_headset();
    g_frames++; g_fps = f.fps;

    const ssne::VrGameState st = ssne::vr_game_state();
    // The frame about to be shown says where the game's camera is; its own turns and the walking it took over move the
    // point of the room it stands for.
    if (ssne::vkr_has_frame()) {
        const ssne::VrFrameTag& t = ssne::vkr_frame_tag();
        const bool was_vehicle = g_vehicle, was_playing = g_playing;
        g_playing = t.valid;
        if (t.valid) {
            const bool fresh = (!was_playing && !(g_behind && g_behind_vehicle == t.vehicle)) || (was_playing && was_vehicle != t.vehicle);
            if (!g_level_seen) { g_level_seen = true; g_need_height = true; }
            const V3 before{g_tag.cam[3], g_tag.cam[7], g_tag.cam[11]}, now{t.cam[3], t.cam[7], t.cam[11]};
            const bool jumped = !fresh && len(now - before) > 4;  // teleporter, loaded state
            g_tag = t;
            g_vehicle = t.vehicle;
            const float turned = wrap(t.turned - g_turned);
            g_turned = t.turned;
            if (fresh || jumped) g_need_anchor = true;
            if (!t.vehicle) turn(turned);
            const V3 walked{t.walked_x - g_walk_x, 0, t.walked_z - g_walk_z};
            g_walk_x = t.walked_x; g_walk_z = t.walked_z;
            if (len(walked) < 2) {
                g_anchor = g_anchor + transpose(turn_y(g_yaw)) * walked;
                g_sent_x -= walked.x; g_sent_z -= walked.z;
                if (len(walked) > 0) g_sent_age = 0;
            }
            if (t.vehicle) {
                if (fresh) g_vehicle_head = yaw_of(g_head_r);
                g_yaw = wrap(yaw_of(get(t.cam).r) - g_vehicle_head);
            }
            follow_vehicle(fresh || jumped, s);
            g_behind = false;
        } else {
            if (was_playing) { g_behind = ssne::vkr_has_kept_frame() && g_time - g_paused_at < 1.5; g_behind_vehicle = was_vehicle; }
            g_vehicle = false;
        }
        if (g_playing != was_playing || g_vehicle != was_vehicle) { g_hold_all = true; if (!g_playing) g_panel.set = false; }
    } else g_playing = false;
    if (!st.in_level) g_behind = false;
    ssne::vkr_keep_frame(g_playing || g_behind);

    if (f.head.valid && g_need_height) { g_anchor.y = g_head.y; g_need_height = false; }
    if (f.head.valid && (g_need_anchor || (!g_playing && !g_behind))) {
        if (g_need_anchor && g_vehicle) { g_vehicle_head = yaw_of(g_head_r); g_seat_anchor = g_head; }
        g_anchor.x = g_head.x; g_anchor.z = g_head.z;
        g_need_anchor = false;
        g_sent_x = g_sent_z = 0;
    }
    if (g_vehicle && g_playing) g_yaw = wrap(yaw_of(get(g_tag.cam).r) - g_vehicle_head);

    steer_by_hand(f.input, menu_open ? 1.f : dt);
    game_input(f, s, st, menu_open);

    // Vibration: shots and hits.
    if (g_stats_known && g_playing && !menu_open) {
        for (int h = 0; h < 2; h++) {
            if (st.shots[h] != g_shots[h]) { buzz(h, .35f * s.vr_haptics, .05f); if (g_two >= 0) buzz(1 - h, .2f * s.vr_haptics, .05f); }
            if (st.health < g_health - .5f) buzz(h, .55f * s.vr_haptics_hit, .12f);
            if (seated()) buzz(h, (.04f + .26f * std::min(1.f, g_motion.speed / (25 * g_units))) * s.vr_haptics_engine, .05f);
        }
    }
    if (!menu_open && !ssne::paused() && ssne::pad_motor(0) == 1)  // the game's own rumble
        for (int h = 0; h < 2; h++) buzz(h, .45f * s.vr_haptics_hit, .06f);
    g_shots[0] = st.shots[0]; g_shots[1] = st.shots[1]; g_health = st.health; g_stats_known = true;

    // What the game's next frame is made with.
    ssne::VrGameInput in;
    in.active = true;
    in.yaw = wrap(g_yaw + yaw_of(g_head_r));
    in.pitch = pitch_of(g_head_r);
    in.turned = g_turned;
    in.main_hand = main_hand(s);
    float th = 0, tv = 0;
    for (const xr::View& v : f.view) {
        th = std::max({th, -v.tan[0], v.tan[1]});
        tv = std::max({tv, v.tan[2], -v.tan[3]});
    }
    if (th <= 0 || tv <= 0) th = tv = 1;
    const float roll = std::fabs(g_head_r.x.y);  // a tilted head sees more of the other direction
    in.tan_h = std::min(2.5f, (th + tv * roll) * 1.15f);  // the head turns on until the frame is shown
    in.tan_v = std::min(2.5f, (tv + th * roll) * 1.15f);
    if (g_vehicle) in.tan_h = in.tan_v = 2.5f;     // (the game looks ahead, the player anywhere)
    const Rigid w = world_from_tracking();
    const int mh = in.main_hand;
    for (int h = 0; h < 2; h++) {
        ssne::VrGameInput::Hand& o = in.hand[h];
        o.valid = g_playing && !g_vehicle && g_hand[h].ok;
        if (!o.valid) continue;
        const M3 r = w.r * gun_aim(h, st.weapon, h != mh, s);
        const V3 p = w.r * (muzzle_of(h, st.weapon, h != mh, s) - g_anchor) - V3{0, g_tag.bob, 0};
        const V3 c[3] = {r.x, r.y, r.z};
        for (int i = 0; i < 3; i++) { o.rot[i] = c[i].x; o.rot[3 + i] = c[i].y; o.rot[6 + i] = c[i].z; }
        o.pos[0] = p.x; o.pos[1] = p.y; o.pos[2] = p.z;
    }
    // Walking in the room: beyond a small lean, the player's body comes along (through the game's collision).
    if (g_playing && !g_vehicle && f.head.valid && !menu_open) {
        g_sent_age += dt;
        if (g_sent_age > .5f) g_sent_x = g_sent_z = 0;  // (never reported: a level change)
        V3 off = w.r * (g_head - g_anchor);
        off.y = 0; off.x -= g_sent_x; off.z -= g_sent_z;
        const float leash = .25f * g_units, l = len(off);
        if (l > leash) {
            const V3 go = off * ((l - leash) / l);
            if (g_sent_x == 0 && g_sent_z == 0) g_sent_age = 0;
            in.body_dx = go.x; in.body_dz = go.z;
            g_sent_x += go.x; g_sent_z += go.z;
        }
    }
    ssne::vr_set_input(in);
    ssne::vr_frame_tick(int(std::lround(f.fps)));

    if (g_playing) follow(g_hud, dt, 0, 0, 0);
    if (g_playing) {  // the HUD follows the head softly
        const float k = 1 - std::exp(-dt / .12f), p = -pitch_of(g_head_r);
        g_hud.yaw = wrap(g_hud.yaw + wrap(yaw_of(g_head_r) - g_hud.yaw) * k);
        g_hud.pitch += (p - g_hud.pitch) * k;
        g_hud.at = g_head;
    } else g_hud.set = false;
    place_panel(s, dt);

    g_gaze_age += dt;
    if (f.input.gaze_valid) { g_gaze_seen = true; g_gaze = {f.input.gaze[0], f.input.gaze[1], f.input.gaze[2]}; g_gaze_age = 0; }
    const float s0 = f.input.hand[0].stick[1], s1 = f.input.hand[1].stick[1], sy = std::fabs(s0) > std::fabs(s1) ? s0 : s1;
    g_scroll = std::fabs(sy) > .2f ? sy * dt * 14 : 0;
    g_right_click = f.input.hand[0].squeeze || f.input.hand[1].squeeze;
}

float menu_scroll() { return g_scroll; }
bool menu_right_click() { return g_right_click; }

bool panel_wanted(bool menu_open, bool message) { return !g_playing || menu_open || message; }

bool pointer(float& u, float& v, bool& pressed) {
    static int hand = 1;
    const M3 r = from_quat(g_panel_pose.q);
    const V3 at{g_panel_pose.p[0], g_panel_pose.p[1], g_panel_pose.p[2]};
    // The hand that pulled its trigger last points.
    for (int h = 0; h < 2; h++) if (g_hand[h].ok && (g_hand[h].trigger > .5f || !g_hand[hand].ok)) hand = h;
    if (!g_hand[hand].ok) return false;
    const V3 p = transpose(r) * (metres(g_hand[hand].pos) - at), d = transpose(r) * (g_hand[hand].aim.z * -1.f);
    pressed = g_hand[hand].trigger > .5f || g_click;
    if (d.z > -.05f || p.z <= 0) return false;
    const float t = -p.z / d.z, w = g_menu_size, h = w * 9 / 16;
    u = (p.x + d.x * t) / w + .5f;
    v = .5f - (p.y + d.y * t) / h;
    return u >= -.02f && u <= 1.02f && v >= -.02f && v <= 1.02f;
}

void draw(const xr::Frame& f, const Settings& s, const gfx::Canvas& canvas) {
    std::vector<xr::Quad> quads;
    bool eyes = false;
    if (f.render) {
        gfx::begin();
        const ssne::VrGameState st = ssne::vr_game_state();
        const Rigid w = world_from_tracking(), scene = inverse(w) * get(g_tag.cam);
        xr::Target t;
        bool hud_quad = false;
        if ((g_playing || g_behind) && ssne::vkr_has_frame()) {
            const bool kept = !g_playing;  // the level around the pause menu
            // (first: the wrists show parts of it)
            if (s.vr_hud && !kept && !g_wheel.open && xr::acquire(xr::HUD, 1280, 960, t)) {
                ssne::VkrPanel p;
                p.w = t.w; p.h = t.h;
                p.dst = t.image; p.dst_view = t.view; p.dst_format = t.format;
                p.visor = false;
                if (s.vr_hud_wrist) memcpy(p.skip, kHudParts, sizeof(p.skip));
                ssne::vkr_draw_panel(p);
                const M3 r = turn_y(g_hud.yaw) * tilt_x(g_hud.pitch);
                hud_quad = true; quads.push_back({xr::HUD, pose_of(r, g_hud.at + r * V3{0, 0, -s.vr_hud_distance * g_units}), s.vr_hud_distance * .7f, s.vr_hud_distance * .525f});
            }
            const xr::Size rec = xr::recommended();
            static const float dev = getenv("SSNE_VR_EYE_SCALE") ? float(atof(getenv("SSNE_VR_EYE_SCALE"))) : 1.f;  // development (simulated headsets)
            const float k = std::clamp(s.vr_resolution / 100.f, .3f, 2.f) * (low_spec(s) ? .75f : 1.f) * dev;
            const int ew = std::max(64, int(float(rec.w) * k) & ~7), eh = std::max(64, int(float(rec.h) * k) & ~7);
            const ssne::VkrEyes::Lens scope = kept ? ssne::VkrEyes::Lens{} : draw_scope(scene, s);
            if (xr::acquire(xr::EYES, ew, eh, t)) {
                ssne::VkrEyes e;
                e.w = ew; e.h = eh;
                for (int i = 0; i < 2; i++) {
                    const xr::View& v = f.view[i];
                    memcpy(e.tan[i], v.tan, 16);
                    const Rigid eye{from_quat(v.pose.q), V3{v.pose.p[0], v.pose.p[1], v.pose.p[2]} * g_units};
                    put(inverse(eye), e.eye[i]);
                    // Foveation follows the eyes (over a blink); without them it is centered.
                    V3 g = g_gaze_age < .5f ? transpose(eye.r) * g_gaze : V3{0, 0, -1};
                    if (g.z < -.1f) { e.gaze[i][0] = g.x / -g.z; e.gaze[i][1] = g.y / -g.z; }
                }
                e.kept = kept;
                put(scene, e.scene);
                put(seated() ? inverse(seat_from_tracking()) * inverse(get(g_tag.body)) * get(g_tag.cam) : scene, e.cockpit);
                e.inner *= float(s.vr_foveation_size) / 100; e.outer *= float(s.vr_foveation_size) / 100;
                std::vector<ssne::VkrQuad> wq;
                const Rigid view = inverse(scene);
                auto laser = [&](ssne::VkrEyes::Laser& l, V3 from, V3 dir) {
                    const V3 p = view * from, d = view.r * dir;
                    const float at[3] = {p.x, p.y, p.z}, to[3] = {d.x, d.y, d.z}, reach = float(s.vr_laser_length) * g_units;
                    l.on = true;
                    l.pos[0] = from.x; l.pos[1] = from.y; l.pos[2] = from.z;
                    l.dir[0] = dir.x; l.dir[1] = dir.y; l.dir[2] = dir.z;
                    l.length = ssne::vkr_trace(at, to, reach);
                    l.hit = l.length < reach;
                };
                const int mh = main_hand(s);
                e.main_hand = mh;
                e.weapon = !kept && !g_vehicle && g_tag.weapon >= 0 && g_hand[mh].ok;
                for (int h = 0; h < 2; h++) {
                    const int from = g_hand[h].ok ? h : mh;
                    put(gun_matrix(from, g_tag.weapon, h != mh, s), e.gun[h]);
                    const bool holds = h == mh || g_tag.dual;
                    if (s.vr_laser && e.weapon && holds && g_hand[h].ok && !(g_wheel.open && g_wheel.hand == h) && !g_menu_open && !g_scope && g_tag.weapon != 0)
                        laser(e.laser[h], muzzle_of(from, g_tag.weapon, h != mh, s), gun_aim(from, g_tag.weapon, h != mh, s).z * -1.f);
                    if (s.vr_ammo_screens && e.weapon && holds && g_hand[h].ok && !g_scope) readout_quads(wq, h, h != mh, st, s);
                }
                e.lens = scope;
                std::vector<ssne::VkrMesh> meshes;
                if (seated() && cabin::load()) {
                    const Rigid to = inverse(seat_from_tracking());
                    cabin_meshes(meshes, st);
                    const V3 sun = to.r * norm({.25f, .8f, -.55f});
                    e.sun[0] = sun.x; e.sun[1] = sun.y; e.sun[2] = sun.z;
                    // The jeep's guns fire straight ahead. (The submarine has its own sights.)
                    if (s.vr_laser && g_tag.vehicle_kind == 1 && !g_menu_open && !kept)
                        for (int h = 0; h < 2; h++) laser(e.laser[h], to * V3{h ? 1.6f : -1.6f, 1.5f, -1.25f}, to.r.z * -1.f);
                }
                e.meshes = meshes.data(); e.nmeshes = int(meshes.size());
                if (kept) add_quad(wq, g_head - g_head_r.z * (.6f * g_units), g_head_r.x * (6 * g_units), g_head_r.y * (6 * g_units), VK_NULL_HANDLE, nullptr, 0x000000, .55f);
                if (hud_quad && s.vr_hud_wrist && !g_menu_open) wrist_quads(wq, s);
                if (g_wheel.open) wheel_quads(wq, st);
                e.quads = wq.data(); e.nquads = int(wq.size());
                e.msaa = low_spec(s) ? std::min(2, s.vr_msaa) : s.vr_msaa;
                e.foveate = ssne::vkr_context().shading_rate && (s.vr_foveation == 2 || (s.vr_foveation == 1 && g_gaze_seen));
                e.dst = t.image; e.dst_view = t.view; e.dst_format = t.format;
                ssne::vkr_draw_eyes(e);
                eyes = true;
            }
        }
        if (canvas.view && xr::acquire(xr::PANEL, canvas.w, canvas.h, t)) {
            ssne::VkrBlit b{};
            b.src = canvas.view; b.dst = t.view; b.format = t.format; b.w = t.w; b.h = t.h;
            b.x1 = float(t.w); b.y1 = float(t.h);
            b.uv[2] = b.uv[3] = 1; b.opaque = false;
            ssne::vkr_blit(b);
            quads.push_back({xr::PANEL, g_panel_pose, s.vr_menu_size, s.vr_menu_size * 9 / 16});
        }
    }
    gfx::flush();
    xr::end_frame(eyes, f.view, quads);
}

} // namespace port::vr
#endif
