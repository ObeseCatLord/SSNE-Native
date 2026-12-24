#include "xr.h"

#ifdef SSNE_VULKAN
#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif
#define XR_USE_GRAPHICS_API_VULKAN
#define XR_NO_PROTOTYPES
#include <openxr/openxr.h>
#include <openxr/openxr_loader_negotiation.h>
#include <openxr/openxr_platform.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>

#include "ssne/runtime.h"

namespace port::xr {
namespace {

#define SSNE_XR_FUNCS(X) \
    X(xrDestroyInstance) X(xrGetInstanceProperties) X(xrPollEvent) X(xrResultToString) X(xrGetSystem) X(xrGetSystemProperties) \
    X(xrEnumerateViewConfigurationViews) X(xrEnumerateEnvironmentBlendModes) X(xrCreateSession) X(xrDestroySession) \
    X(xrBeginSession) X(xrEndSession) X(xrRequestExitSession) X(xrCreateReferenceSpace) X(xrDestroySpace) X(xrLocateSpace) \
    X(xrLocateViews) X(xrWaitFrame) X(xrBeginFrame) X(xrEndFrame) X(xrEnumerateSwapchainFormats) X(xrCreateSwapchain) \
    X(xrDestroySwapchain) X(xrEnumerateSwapchainImages) X(xrAcquireSwapchainImage) X(xrWaitSwapchainImage) \
    X(xrReleaseSwapchainImage) X(xrStringToPath) X(xrPathToString) X(xrCreateActionSet) X(xrDestroyActionSet) X(xrCreateAction) \
    X(xrSuggestInteractionProfileBindings) X(xrAttachSessionActionSets) X(xrGetCurrentInteractionProfile) X(xrSyncActions) \
    X(xrGetActionStateBoolean) X(xrGetActionStateFloat) X(xrGetActionStateVector2f) X(xrGetActionStatePose) X(xrCreateActionSpace) \
    X(xrApplyHapticFeedback)
#define SSNE_XR_EXT_FUNCS(X) \
    X(xrGetVulkanGraphicsRequirements2KHR) X(xrCreateVulkanInstanceKHR) X(xrGetVulkanGraphicsDevice2KHR) X(xrCreateVulkanDeviceKHR) \
    X(xrEnumerateDisplayRefreshRatesFB) X(xrGetDisplayRefreshRateFB) X(xrRequestDisplayRefreshRateFB)
#define X(f) PFN_##f f = nullptr;
SSNE_XR_FUNCS(X)
SSNE_XR_EXT_FUNCS(X)
#undef X
PFN_vkCreateImageView vkCreateImageView = nullptr;
PFN_vkDestroyImageView vkDestroyImageView = nullptr;

PFN_xrGetInstanceProcAddr g_gipa = nullptr;
XrInstance g_instance = XR_NULL_HANDLE;
XrSystemId g_system = XR_NULL_SYSTEM_ID;
XrSession g_session = XR_NULL_HANDLE;
XrSpace g_local = XR_NULL_HANDLE, g_view = XR_NULL_HANDLE;
XrSessionState g_state = XR_SESSION_STATE_UNKNOWN;
bool g_begun = false, g_quit = false, g_dead = false, g_frame_open = false, g_recentered = false;
XrTime g_time = 0, g_last_time = 0;
double g_period = 1 / 90.0;
std::set<std::string> g_ext;       // enabled
bool g_gaze_ok = false;
std::string g_runtime, g_headset, g_profile;
XrViewConfigurationView g_size[2];
float g_rate_wanted = 0;
std::chrono::steady_clock::time_point g_retry{};

XrActionSet g_set = XR_NULL_HANDLE;
struct Actions {
    XrAction aim, grip, haptic, trigger, stick, squeeze, squeeze_click, stick_click, wheel, wheel_force, reload, use, jump, menu, netricsa, gaze;
} g_a;
XrPath g_hand_path[2];
XrSpace g_aim_space[2], g_grip_space[2], g_gaze_space = XR_NULL_HANDLE;
bool g_was_squeezed[2], g_was_wheel[2];
bool g_light_squeeze = false;      // Index: the squeeze value is a force

struct SwapChain {
    XrSwapchain sc = XR_NULL_HANDLE;
    int w = 0, h = 0, layers = 1;
    std::vector<VkImage> images;
    std::vector<VkImageView> views;
    bool held = false, drawn = false;
} g_chain[CHAINS];
int64_t g_format = 0;

void log(const std::string& s) { ssne::log_message("[vr] " + s); }
std::string name_of(XrResult r) {
    char b[XR_MAX_RESULT_STRING_SIZE] = {};
    if (g_instance && xrResultToString && xrResultToString(g_instance, r, b) == XR_SUCCESS) return b;
    switch (r) {
    case XR_ERROR_RUNTIME_UNAVAILABLE: return "no OpenXR runtime is active";
    case XR_ERROR_RUNTIME_FAILURE: return "the OpenXR runtime failed to start";
    case XR_ERROR_FORM_FACTOR_UNAVAILABLE: return "no headset connected";
    default: return "OpenXR error " + std::to_string(int(r));
    }
}

// ---------------------------------------------------------------- finding the runtime
#ifdef _WIN32
void* open_library(const std::string& p) {  // UTF-8; a full path also finds the DLLs next to it (needs backslashes)
    const std::filesystem::path f = std::filesystem::u8path(p).make_preferred();
    return reinterpret_cast<void*>(LoadLibraryExW(f.c_str(), nullptr, f.is_absolute() ? LOAD_WITH_ALTERED_SEARCH_PATH : 0));
}
void* symbol(void* l, const char* n) { return reinterpret_cast<void*>(GetProcAddress(HMODULE(l), n)); }
const char* kLoaders[] = {"openxr_loader.dll"};
#else
void* open_library(const std::string& p) { return dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL); }
void* symbol(void* l, const char* n) { return dlsym(l, n); }
const char* kLoaders[] = {"libopenxr_loader.so.1", "libopenxr_loader.so"};
#endif

std::string runtime_manifest() {
    if (const char* e = getenv("XR_RUNTIME_JSON")) return e;
#ifdef _WIN32
    wchar_t path[1024] = {};
    DWORD n = sizeof(path);
    if (RegGetValueW(HKEY_LOCAL_MACHINE, L"SOFTWARE\\Khronos\\OpenXR\\1", L"ActiveRuntime", RRF_RT_REG_SZ, nullptr, path, &n) == ERROR_SUCCESS) {
        const auto u = std::filesystem::path(path).u8string();
        return std::string(u.begin(), u.end());
    }
#else
    std::vector<std::string> dirs;
    const char* home = getenv("HOME");
    const char* xdg = getenv("XDG_CONFIG_HOME");
    if (xdg && *xdg) dirs.push_back(xdg); else if (home) dirs.push_back(std::string(home) + "/.config");
    dirs.insert(dirs.end(), {"/etc/xdg", "/etc", "/usr/local/etc"});
    std::error_code ec;
#if defined(__aarch64__)
    const char* arch = ".aarch64";
#else
    const char* arch = ".x86_64";
#endif
    for (const std::string& d : dirs)
        for (const std::string& n : {std::string("/openxr/1/active_runtime") + arch + ".json", std::string("/openxr/1/active_runtime.json")})
            if (std::filesystem::exists(d + n, ec)) return d + n;
    // None chosen, but SteamVR is installed: use it, as its settings would after "Set as OpenXR runtime".
    if (home)
        for (const char* s : {"/.steam/steam", "/.local/share/Steam", "/.steam/root"}) {
#if defined(__aarch64__)
            const std::string p = std::string(home) + s + "/steamapps/common/SteamVR/steamxr_linuxarm64.json";
#else
            const std::string p = std::string(home) + s + "/steamapps/common/SteamVR/steamxr_linux64.json";
#endif
            if (std::filesystem::exists(p, ec)) return p;
        }
#endif
    return "";
}

// Without the OpenXR loader installed: talk to the active runtime directly, the way the loader does.
PFN_xrGetInstanceProcAddr negotiate(const std::string& manifest) {
    std::ifstream in(std::filesystem::u8path(manifest));
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string j = ss.str();
    size_t k = j.find("\"library_path\"");
    if (k == std::string::npos) return nullptr;
    size_t a = j.find('"', j.find(':', k)), b = a == std::string::npos ? a : j.find('"', a + 1);
    if (b == std::string::npos) return nullptr;
    std::string lib;
    for (size_t i = a + 1; i < b; i++) { if (j[i] == '\\' && i + 1 < b) i++; lib += j[i]; }
    std::error_code ec;
    if (lib.find('/') != std::string::npos || lib.find('\\') != std::string::npos) {  // relative to the manifest (which may be a link)
        std::filesystem::path p = std::filesystem::u8path(lib), m = std::filesystem::canonical(std::filesystem::u8path(manifest), ec);
        if (p.is_relative()) { const auto u = (m.parent_path() / p).u8string(); lib.assign(u.begin(), u.end()); }
    }
    void* l = open_library(lib);
    auto f = l ? reinterpret_cast<PFN_xrNegotiateLoaderRuntimeInterface>(symbol(l, "xrNegotiateLoaderRuntimeInterface")) : nullptr;
    if (!f) return nullptr;
    XrNegotiateLoaderInfo li{};
    li.structType = XR_LOADER_INTERFACE_STRUCT_LOADER_INFO; li.structVersion = XR_LOADER_INFO_STRUCT_VERSION; li.structSize = sizeof(li);
    li.minInterfaceVersion = 1; li.maxInterfaceVersion = XR_CURRENT_LOADER_RUNTIME_VERSION;
    li.minApiVersion = XR_MAKE_VERSION(1, 0, 0); li.maxApiVersion = XR_MAKE_VERSION(1, 0x3ff, 0xfff);
    XrNegotiateRuntimeRequest rr{};
    rr.structType = XR_LOADER_INTERFACE_STRUCT_RUNTIME_REQUEST; rr.structVersion = XR_RUNTIME_INFO_STRUCT_VERSION; rr.structSize = sizeof(rr);
    return f(&li, &rr) == XR_SUCCESS ? rr.getInstanceProcAddr : nullptr;
}

bool load_runtime(std::string& err) {
    if (g_gipa) return true;
    const std::string manifest = runtime_manifest();
    if (manifest.empty()) { err = "no OpenXR runtime found (start SteamVR and set it as the OpenXR runtime in its settings)"; return false; }
#ifndef _WIN32
    if (!getenv("XR_RUNTIME_JSON")) setenv("XR_RUNTIME_JSON", manifest.c_str(), 0);  // (the loader doesn't know SteamVR's folder)
#endif
    for (const char* n : kLoaders)
        if (void* l = open_library(n)) {
            g_gipa = reinterpret_cast<PFN_xrGetInstanceProcAddr>(symbol(l, "xrGetInstanceProcAddr"));
            if (g_gipa) break;
        }
    if (!g_gipa) {
        g_gipa = negotiate(manifest);
        if (g_gipa) log("no OpenXR loader installed, using the runtime directly: " + manifest);
    }
    if (!g_gipa) err = "the OpenXR runtime could not be loaded (" + manifest + ")";
    return g_gipa != nullptr;
}

// ---------------------------------------------------------------- input
XrPath path(const std::string& s) { XrPath p = XR_NULL_PATH; xrStringToPath(g_instance, s.c_str(), &p); return p; }

XrAction action(const char* id, const char* name, XrActionType type, bool hands) {
    XrActionCreateInfo ci{XR_TYPE_ACTION_CREATE_INFO};
    snprintf(ci.actionName, sizeof(ci.actionName), "%s", id);
    snprintf(ci.localizedActionName, sizeof(ci.localizedActionName), "%s", name);
    ci.actionType = type;
    if (hands) { ci.countSubactionPaths = 2; ci.subactionPaths = g_hand_path; }
    XrAction a = XR_NULL_HANDLE;
    xrCreateAction(g_set, &ci, &a);
    return a;
}

struct Bind { XrAction a; std::string path; };
void suggest(const char* profile, const std::vector<Bind>& binds) {
    std::vector<XrActionSuggestedBinding> b;
    for (const Bind& i : binds) if (i.a) b.push_back({i.a, path(i.path)});
    XrInteractionProfileSuggestedBinding s{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
    s.interactionProfile = path(std::string("/interaction_profiles/") + profile);
    auto send = [&](const std::vector<XrActionSuggestedBinding>& v) {
        s.countSuggestedBindings = uint32_t(v.size()); s.suggestedBindings = v.data();
        return xrSuggestInteractionProfileBindings(g_instance, &s);
    };
    XrResult r = send(b);
    if (r == XR_SUCCESS) return;
    // One path the runtime doesn't know rejects the whole list: keep those it takes.
    std::vector<XrActionSuggestedBinding> good;
    for (size_t i = 0; i < b.size(); i++)
        if (send({b[i]}) == XR_SUCCESS) good.push_back(b[i]);
        else log(std::string(profile) + ": " + binds[i].path + " not available");
    if (good.empty() || send(good) != XR_SUCCESS) log(std::string(profile) + ": controller not supported by the runtime (" + name_of(r) + ")");
}

bool create_actions() {
    g_hand_path[0] = path("/user/hand/left");
    g_hand_path[1] = path("/user/hand/right");
    XrActionSetCreateInfo si{XR_TYPE_ACTION_SET_CREATE_INFO};
    snprintf(si.actionSetName, sizeof(si.actionSetName), "game");
    snprintf(si.localizedActionSetName, sizeof(si.localizedActionSetName), "Game");
    if (xrCreateActionSet(g_instance, &si, &g_set) != XR_SUCCESS) return false;
    Actions& a = g_a;
    a.aim = action("aim", "Aim", XR_ACTION_TYPE_POSE_INPUT, true);
    a.grip = action("hand", "Hand", XR_ACTION_TYPE_POSE_INPUT, true);
    a.haptic = action("haptic", "Vibration", XR_ACTION_TYPE_VIBRATION_OUTPUT, true);
    a.trigger = action("fire", "Fire / select", XR_ACTION_TYPE_FLOAT_INPUT, true);
    a.stick = action("stick", "Move / turn", XR_ACTION_TYPE_VECTOR2F_INPUT, true);
    a.squeeze = action("squeeze", "Jump (grip)", XR_ACTION_TYPE_FLOAT_INPUT, true);
    a.squeeze_click = action("squeeze_click", "Jump (grip button)", XR_ACTION_TYPE_BOOLEAN_INPUT, true);
    a.stick_click = action("stick_click", "Recenter (both sticks)", XR_ACTION_TYPE_BOOLEAN_INPUT, true);
    a.wheel = action("wheel", "Weapon wheel", XR_ACTION_TYPE_BOOLEAN_INPUT, true);
    a.wheel_force = action("wheel_force", "Weapon wheel (trackpad)", XR_ACTION_TYPE_FLOAT_INPUT, true);
    a.reload = action("reload", "Zoom / back", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    a.use = action("use", "Use", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    a.jump = action("jump", "Jump", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    a.menu = action("menu", "Menu (hold: VR options)", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    a.netricsa = action("netricsa", "NETRICSA", XR_ACTION_TYPE_BOOLEAN_INPUT, false);
    a.gaze = g_gaze_ok ? action("gaze", "Eye gaze", XR_ACTION_TYPE_POSE_INPUT, false) : XR_NULL_HANDLE;

    const std::string L = "/user/hand/left/input/", R = "/user/hand/right/input/";
    auto common = [&](const char* stick, const char* squeeze, bool squeeze_click, bool click) {
        std::vector<Bind> b;
        for (const std::string& h : {L, R}) {
            b.push_back({a.aim, h + "aim/pose"});
            b.push_back({a.grip, h + "grip/pose"});
            b.push_back({a.trigger, h + "trigger/value"});
            b.push_back({a.stick, h + stick});
            if (squeeze) b.push_back({squeeze_click ? a.squeeze_click : a.squeeze, h + squeeze});
            if (click) b.push_back({a.stick_click, h + stick + "/click"});
        }
        b.push_back({a.haptic, "/user/hand/left/output/haptic"});
        b.push_back({a.haptic, "/user/hand/right/output/haptic"});
        return b;
    };
    auto with = [](std::vector<Bind> b, std::initializer_list<Bind> more) { b.insert(b.end(), more); return b; };
    auto have = [](const char* e) { return g_ext.count(e) != 0; };

    suggest("khr/simple_controller", {{a.aim, L + "aim/pose"}, {a.aim, R + "aim/pose"}, {a.grip, L + "grip/pose"}, {a.grip, R + "grip/pose"},
        {a.trigger, L + "select/click"}, {a.trigger, R + "select/click"}, {a.menu, L + "menu/click"}, {a.menu, R + "menu/click"},
        {a.haptic, "/user/hand/left/output/haptic"}, {a.haptic, "/user/hand/right/output/haptic"}});
    // Two face buttons per hand: X zoom / back, A use, Y and B weapon wheels.
    const auto touch = with(common("thumbstick", "squeeze/value", false, true),
        {{a.reload, L + "x/click"}, {a.use, R + "a/click"}, {a.wheel, L + "y/click"}, {a.wheel, R + "b/click"}, {a.menu, L + "menu/click"}});
    suggest("oculus/touch_controller", touch);
    if (have("XR_FB_touch_controller_pro")) suggest("facebook/touch_controller_pro", touch);
    if (have("XR_META_touch_controller_plus")) suggest("meta/touch_controller_plus", touch);
    if (have("XR_EXT_hp_mixed_reality_controller")) suggest("hp/mixed_reality_controller", touch);
    if (have("XR_BD_controller_interaction")) { suggest("bytedance/pico4_controller", touch); suggest("bytedance/pico_neo3_controller", touch); }
    const auto htc = with(common("thumbstick", "squeeze/click", true, true),
        {{a.reload, L + "x/click"}, {a.use, R + "a/click"}, {a.wheel, L + "y/click"}, {a.wheel, R + "b/click"}, {a.menu, L + "menu/click"}});
    if (have("XR_HTC_vive_cosmos_controller_interaction")) suggest("htc/vive_cosmos_controller", htc);
    if (have("XR_HTC_vive_focus3_controller_interaction")) suggest("htc/vive_focus3_controller", htc);
    suggest("valve/index_controller", with(common("thumbstick", "squeeze/force", false, true),
        {{a.reload, L + "a/click"}, {a.menu, L + "b/click"}, {a.jump, R + "a/click"}, {a.use, R + "b/click"},
         {a.wheel_force, L + "trackpad/force"}, {a.wheel_force, R + "trackpad/force"}}));
    // One trackpad per hand: it moves / turns, pressing it opens the weapon wheel.
    suggest("htc/vive_controller", with(common("trackpad", "squeeze/click", true, false),
        {{a.menu, L + "menu/click"}, {a.use, R + "menu/click"}, {a.wheel, L + "trackpad/click"}, {a.wheel, R + "trackpad/click"}}));
    const auto wmr = with(common("thumbstick", "squeeze/click", true, true),
        {{a.use, L + "menu/click"}, {a.menu, R + "menu/click"}, {a.wheel, L + "trackpad/click"}, {a.wheel, R + "trackpad/click"}});
    suggest("microsoft/motion_controller", wmr);
    if (have("XR_EXT_samsung_odyssey_controller")) suggest("samsung/odyssey_controller", wmr);
    // Steam Frame: a D-pad on the left controller, A / B / X / Y on the right one.
    if (have("XR_VALVE_frame_controller_interaction"))
        suggest("valve/frame_controller_valve", with(common("thumbstick", "squeeze/value", false, true),
            {{a.reload, L + "dpad_down/click"}, {a.reload, R + "x/click"}, {a.netricsa, R + "y/click"}, {a.use, R + "a/click"},
             {a.wheel, L + "dpad_left/click"}, {a.wheel, R + "b/click"}, {a.menu, L + "view/click"}, {a.menu, R + "menu/click"}}));
    if (a.gaze) suggest("ext/eye_gaze_interaction", {{a.gaze, "/user/eyes_ext/input/gaze_ext/pose"}});
    return true;
}

Pose to_pose(const XrPosef& p, bool valid) {
    return {valid, {p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w}, {p.position.x, p.position.y, p.position.z}};
}
Pose locate(XrSpace s, bool orientation_only = false, bool tracked = false) {
    XrSpaceLocation l{XR_TYPE_SPACE_LOCATION};
    if (!s || xrLocateSpace(s, g_local, g_time, &l) != XR_SUCCESS) return {};
    XrSpaceLocationFlags want = XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
    if (!orientation_only) want |= XR_SPACE_LOCATION_POSITION_VALID_BIT;
    if (tracked) want |= XR_SPACE_LOCATION_ORIENTATION_TRACKED_BIT;
    return to_pose(l.pose, (l.locationFlags & want) == want);
}
bool get_bool(XrAction a, int hand = -1) {
    XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO, nullptr, a, hand < 0 ? XR_NULL_PATH : g_hand_path[hand]};
    XrActionStateBoolean s{XR_TYPE_ACTION_STATE_BOOLEAN};
    return a && xrGetActionStateBoolean(g_session, &gi, &s) == XR_SUCCESS && s.isActive && s.currentState;
}
float get_float(XrAction a, int hand) {
    XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO, nullptr, a, g_hand_path[hand]};
    XrActionStateFloat s{XR_TYPE_ACTION_STATE_FLOAT};
    return a && xrGetActionStateFloat(g_session, &gi, &s) == XR_SUCCESS && s.isActive ? s.currentState : 0.f;
}

void read_input(Input& in) {
    XrActiveActionSet as{g_set, XR_NULL_PATH};
    XrActionsSyncInfo si{XR_TYPE_ACTIONS_SYNC_INFO};
    si.countActiveActionSets = 1; si.activeActionSets = &as;
    const XrResult r = xrSyncActions(g_session, &si);
    in.focused = r == XR_SUCCESS && g_state == XR_SESSION_STATE_FOCUSED;
    for (int h = 0; h < 2; h++) {
        Hand& o = in.hand[h];
        XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO, nullptr, g_a.aim, g_hand_path[h]};
        XrActionStatePose ps{XR_TYPE_ACTION_STATE_POSE};
        o.active = xrGetActionStatePose(g_session, &gi, &ps) == XR_SUCCESS && ps.isActive;
        o.aim = locate(g_aim_space[h]);
        o.grip = locate(g_grip_space[h]);
        if (!o.grip.valid) o.grip = o.aim;
        if (!in.focused) { g_was_squeezed[h] = g_was_wheel[h] = false; continue; }
        o.trigger = get_float(g_a.trigger, h);
        gi.action = g_a.stick;
        XrActionStateVector2f v{XR_TYPE_ACTION_STATE_VECTOR2F};
        if (xrGetActionStateVector2f(g_session, &gi, &v) == XR_SUCCESS && v.isActive) { o.stick[0] = v.currentState.x; o.stick[1] = v.currentState.y; }
        const float press = g_light_squeeze ? 0.4f : 0.65f, sq = get_float(g_a.squeeze, h), wf = get_float(g_a.wheel_force, h);
        o.squeeze = g_was_squeezed[h] = get_bool(g_a.squeeze_click, h) || sq > (g_was_squeezed[h] ? press * 0.6f : press);
        o.stick_click = get_bool(g_a.stick_click, h);
        o.wheel = g_was_wheel[h] = get_bool(g_a.wheel, h) || wf > (g_was_wheel[h] ? 0.12f : 0.25f);
    }
    if (in.focused) {
        in.reload = get_bool(g_a.reload); in.use = get_bool(g_a.use); in.jump = get_bool(g_a.jump);
        in.menu = get_bool(g_a.menu); in.netricsa = get_bool(g_a.netricsa);
    }
    if (g_gaze_space) {
        const Pose g = locate(g_gaze_space, true, true);
        in.gaze_valid = g.valid;
        const float x = g.q[0], y = g.q[1], z = g.q[2], w = g.q[3];
        in.gaze[0] = -2 * (x * z + w * y); in.gaze[1] = -2 * (y * z - w * x); in.gaze[2] = -(1 - 2 * (x * x + y * y));
    }
}

// ---------------------------------------------------------------- session
void free_chain(SwapChain& c) {
    if (c.sc) ssne::vkr_wait_idle();
    for (VkImageView v : c.views) if (v) vkDestroyImageView(ssne::vkr_context().device, v, nullptr);
    if (c.sc) xrDestroySwapchain(c.sc);
    c = SwapChain{};
}

void end_session() {
    if (!g_session) return;
    if (ssne::vkr_ready()) ssne::vkr_wait_idle();
    for (SwapChain& c : g_chain) free_chain(c);
    for (XrSpace* s : {&g_local, &g_view, &g_gaze_space, &g_aim_space[0], &g_aim_space[1], &g_grip_space[0], &g_grip_space[1]}) {
        if (*s) xrDestroySpace(*s);
        *s = XR_NULL_HANDLE;
    }
    xrDestroySession(g_session);
    g_session = XR_NULL_HANDLE;
    g_begun = g_frame_open = false;
    g_state = XR_SESSION_STATE_UNKNOWN;
}

void apply_rate() {
    if (!g_session || !xrEnumerateDisplayRefreshRatesFB || !xrRequestDisplayRefreshRateFB || g_rate_wanted <= 0) return;
    uint32_t n = 0;
    xrEnumerateDisplayRefreshRatesFB(g_session, 0, &n, nullptr);
    std::vector<float> r(n);
    xrEnumerateDisplayRefreshRatesFB(g_session, n, &n, r.data());
    if (r.empty()) return;
    const float best = *std::min_element(r.begin(), r.end(), [](float a, float b) { return std::fabs(a - g_rate_wanted) < std::fabs(b - g_rate_wanted); });
    xrRequestDisplayRefreshRateFB(g_session, best);
    log("display refresh rate " + std::to_string(int(std::lround(best))) + " Hz");
}

bool begin_session(std::string& err) {
    const ssne::VkrContext& c = ssne::vkr_context();
    XrGraphicsBindingVulkan2KHR gb{XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR};
    gb.instance = c.instance; gb.physicalDevice = c.physical; gb.device = c.device;
    gb.queueFamilyIndex = c.queue_family; gb.queueIndex = 0;
    XrSessionCreateInfo si{XR_TYPE_SESSION_CREATE_INFO, &gb};
    si.systemId = g_system;
    XrResult r = xrCreateSession(g_instance, &si, &g_session);
    if (r != XR_SUCCESS) { g_session = XR_NULL_HANDLE; err = "xrCreateSession: " + name_of(r); return false; }
    XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.poseInReferenceSpace.orientation.w = 1;
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    r = xrCreateReferenceSpace(g_session, &rs, &g_local);
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_VIEW;
    if (r == XR_SUCCESS) r = xrCreateReferenceSpace(g_session, &rs, &g_view);
    uint32_t n = 0;
    xrEnumerateSwapchainFormats(g_session, 0, &n, nullptr);
    std::vector<int64_t> formats(n);
    xrEnumerateSwapchainFormats(g_session, n, &n, formats.data());
    g_format = 0;
    for (int64_t f : {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM})
        if (!g_format && std::find(formats.begin(), formats.end(), f) != formats.end()) g_format = f;
    if (r != XR_SUCCESS || !g_format) { err = r != XR_SUCCESS ? "reference space: " + name_of(r) : "no usable image format"; end_session(); return false; }
    XrActionSpaceCreateInfo as{XR_TYPE_ACTION_SPACE_CREATE_INFO};
    as.poseInActionSpace.orientation.w = 1;
    for (int h = 0; h < 2; h++) {
        as.subactionPath = g_hand_path[h];
        as.action = g_a.aim; xrCreateActionSpace(g_session, &as, &g_aim_space[h]);
        as.action = g_a.grip; xrCreateActionSpace(g_session, &as, &g_grip_space[h]);
    }
    if (g_a.gaze) { as.subactionPath = XR_NULL_PATH; as.action = g_a.gaze; xrCreateActionSpace(g_session, &as, &g_gaze_space); }
    XrSessionActionSetsAttachInfo at{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
    at.countActionSets = 1; at.actionSets = &g_set;
    r = xrAttachSessionActionSets(g_session, &at);
    if (r != XR_SUCCESS) log("controllers: " + name_of(r));
    apply_rate();
    return true;
}

void lose(XrResult r) {  // a call failed because the session or the runtime went away
    if (r == XR_ERROR_INSTANCE_LOST || r == XR_ERROR_RUNTIME_UNAVAILABLE) {
        log("the OpenXR runtime is gone (" + name_of(r) + "): playing in the window");
        g_dead = true;
    } else log("session lost (" + name_of(r) + ")");
    end_session();
    g_retry = std::chrono::steady_clock::now() + std::chrono::seconds(3);
}
bool check(XrResult r) {
    if (XR_SUCCEEDED(r)) return true;
    lose(r);
    return false;
}

} // namespace

bool create(ssne::VkrInit& init, bool& waiting, std::string& err) {
    waiting = false;
    if (!load_runtime(err)) return false;
    destroy();
    PFN_xrEnumerateInstanceExtensionProperties enumerate = nullptr;
    PFN_xrCreateInstance create_instance = nullptr;
    g_gipa(XR_NULL_HANDLE, "xrEnumerateInstanceExtensionProperties", reinterpret_cast<PFN_xrVoidFunction*>(&enumerate));
    g_gipa(XR_NULL_HANDLE, "xrCreateInstance", reinterpret_cast<PFN_xrVoidFunction*>(&create_instance));
    if (!enumerate || !create_instance) { err = "the OpenXR runtime is incomplete"; return false; }
    uint32_t n = 0;
    XrResult r = enumerate(nullptr, 0, &n, nullptr);
    if (r != XR_SUCCESS) { waiting = true; err = name_of(r); return false; }
    std::vector<XrExtensionProperties> props(n, {XR_TYPE_EXTENSION_PROPERTIES});
    enumerate(nullptr, n, &n, props.data());
    std::string offered;
    std::set<std::string> have;
    for (const auto& p : props) { have.insert(p.extensionName); offered += std::string(offered.empty() ? "" : " ") + p.extensionName; }
    static bool said = false;
    if (!said) log("runtime extensions: " + offered);
    said = true;
    if (!have.count(XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME)) { err = "the OpenXR runtime has no Vulkan support"; return false; }
    g_ext.clear();
    std::vector<const char*> on;
    for (const char* e : {XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME, "XR_EXT_eye_gaze_interaction", "XR_FB_display_refresh_rate",
                          "XR_VALVE_frame_controller_interaction", "XR_FB_touch_controller_pro", "XR_META_touch_controller_plus",
                          "XR_EXT_hp_mixed_reality_controller", "XR_BD_controller_interaction", "XR_HTC_vive_cosmos_controller_interaction",
                          "XR_HTC_vive_focus3_controller_interaction", "XR_EXT_samsung_odyssey_controller"})
        if (have.count(e)) { on.push_back(e); g_ext.insert(e); }
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    snprintf(ci.applicationInfo.applicationName, sizeof(ci.applicationInfo.applicationName), "Serious Sam Next Encounter");
    snprintf(ci.applicationInfo.engineName, sizeof(ci.applicationInfo.engineName), "SSNE-Native");
    ci.applicationInfo.applicationVersion = 1;
    ci.applicationInfo.apiVersion = XR_MAKE_VERSION(1, 0, 0);
    ci.enabledExtensionCount = uint32_t(on.size()); ci.enabledExtensionNames = on.data();
    r = create_instance(&ci, &g_instance);
    if (r != XR_SUCCESS) {
        g_instance = XR_NULL_HANDLE;
        waiting = r == XR_ERROR_RUNTIME_FAILURE || r == XR_ERROR_RUNTIME_UNAVAILABLE;
        err = name_of(r);
        return false;
    }
    bool ok = true;
#define X(f) g_gipa(g_instance, #f, reinterpret_cast<PFN_xrVoidFunction*>(&f)); ok &= f != nullptr;
    SSNE_XR_FUNCS(X)
#undef X
#define X(f) f = nullptr; g_gipa(g_instance, #f, reinterpret_cast<PFN_xrVoidFunction*>(&f));
    SSNE_XR_EXT_FUNCS(X)
#undef X
    if (!ok || !xrCreateVulkanInstanceKHR || !xrCreateVulkanDeviceKHR || !xrGetVulkanGraphicsDevice2KHR || !xrGetVulkanGraphicsRequirements2KHR) {
        err = "the OpenXR runtime is incomplete"; destroy(); return false;
    }
    XrSystemGetInfo gi{XR_TYPE_SYSTEM_GET_INFO};
    gi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    r = xrGetSystem(g_instance, &gi, &g_system);
    if (r != XR_SUCCESS) {
        waiting = r == XR_ERROR_FORM_FACTOR_UNAVAILABLE || r == XR_ERROR_RUNTIME_FAILURE;
        err = name_of(r);
        if (r == XR_ERROR_FORM_FACTOR_UNAVAILABLE) err = "no headset connected";
        destroy();
        return false;
    }
    XrInstanceProperties ip{XR_TYPE_INSTANCE_PROPERTIES};
    xrGetInstanceProperties(g_instance, &ip);
    g_runtime = std::string(ip.runtimeName) + " " + std::to_string(XR_VERSION_MAJOR(ip.runtimeVersion)) + "." + std::to_string(XR_VERSION_MINOR(ip.runtimeVersion)) + "." + std::to_string(XR_VERSION_PATCH(ip.runtimeVersion));
    XrSystemEyeGazeInteractionPropertiesEXT eye{XR_TYPE_SYSTEM_EYE_GAZE_INTERACTION_PROPERTIES_EXT};
    XrSystemProperties sp{XR_TYPE_SYSTEM_PROPERTIES};
    if (g_ext.count("XR_EXT_eye_gaze_interaction")) sp.next = &eye;
    xrGetSystemProperties(g_instance, g_system, &sp);
    g_headset = sp.systemName;
    g_gaze_ok = eye.supportsEyeGazeInteraction == XR_TRUE;
    n = 2;
    for (auto& v : g_size) v = {XR_TYPE_VIEW_CONFIGURATION_VIEW};
    r = xrEnumerateViewConfigurationViews(g_instance, g_system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 2, &n, g_size);
    if (r != XR_SUCCESS || n != 2) { err = "no stereo view: " + name_of(r); destroy(); return false; }
    if (!create_actions()) { err = "controller actions could not be created"; destroy(); return false; }

    XrGraphicsRequirementsVulkan2KHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
    xrGetVulkanGraphicsRequirements2KHR(g_instance, g_system, &req);  // (has to be asked before the session; 1.3 is what we need anyway)
    init.create_instance = [](PFN_vkGetInstanceProcAddr gipa, const VkInstanceCreateInfo* vi, VkInstance* out) {
        XrVulkanInstanceCreateInfoKHR x{XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR};
        x.systemId = g_system; x.pfnGetInstanceProcAddr = gipa; x.vulkanCreateInfo = vi;
        VkResult v = VK_ERROR_INITIALIZATION_FAILED;
        const XrResult xr = xrCreateVulkanInstanceKHR(g_instance, &x, out, &v);
        if (xr != XR_SUCCESS) { log("xrCreateVulkanInstanceKHR: " + name_of(xr)); return v == VK_SUCCESS ? VK_ERROR_INITIALIZATION_FAILED : v; }
        return v;
    };
    init.pick_device = [](VkInstance vi) {
        XrVulkanGraphicsDeviceGetInfoKHR x{XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR};
        x.systemId = g_system; x.vulkanInstance = vi;
        VkPhysicalDevice d = VK_NULL_HANDLE;
        const XrResult xr = xrGetVulkanGraphicsDevice2KHR(g_instance, &x, &d);
        if (xr != XR_SUCCESS) log("xrGetVulkanGraphicsDevice2KHR: " + name_of(xr));
        return d;
    };
    init.create_device = [](PFN_vkGetInstanceProcAddr gipa, VkPhysicalDevice pd, const VkDeviceCreateInfo* di, VkDevice* out) {
        XrVulkanDeviceCreateInfoKHR x{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
        x.systemId = g_system; x.pfnGetInstanceProcAddr = gipa; x.vulkanPhysicalDevice = pd; x.vulkanCreateInfo = di;
        VkResult v = VK_ERROR_INITIALIZATION_FAILED;
        const XrResult xr = xrCreateVulkanDeviceKHR(g_instance, &x, out, &v);
        if (xr != XR_SUCCESS) { log("xrCreateVulkanDeviceKHR: " + name_of(xr)); return v == VK_SUCCESS ? VK_ERROR_INITIALIZATION_FAILED : v; }
        return v;
    };
    g_dead = false;
    return true;
}

bool start(std::string& err) {
    if (!g_instance) { err = "no OpenXR instance"; return false; }
    const ssne::VkrContext& c = ssne::vkr_context();
    vkCreateImageView = reinterpret_cast<PFN_vkCreateImageView>(c.get_proc(c.instance, "vkCreateImageView"));
    vkDestroyImageView = reinterpret_cast<PFN_vkDestroyImageView>(c.get_proc(c.instance, "vkDestroyImageView"));
    if (!begin_session(err)) return false;
    log(info());
    return true;
}

void destroy() {
    end_session();
    if (g_instance && xrDestroyInstance) xrDestroyInstance(g_instance);  // (actions and the action set go with it)
    g_instance = XR_NULL_HANDLE;
    g_system = XR_NULL_SYSTEM_ID;
    g_set = XR_NULL_HANDLE;
    g_a = {};
    g_gaze_ok = false;
}

const std::string& controller() {
    static const char* const test = getenv("SSNE_VR_CONTROLLER");  // development: the prompts of another controller
    static const std::string other = test ? test : "";
    return test ? other : g_profile;
}
bool created() { return g_instance != XR_NULL_HANDLE && !g_dead; }
bool running() { return g_session != XR_NULL_HANDLE && g_begun; }
void request_exit() { if (g_session && g_begun) xrRequestExitSession(g_session); }
bool quit_requested() { bool q = g_quit; g_quit = false; return q; }
bool has_gaze() { return g_gaze_ok; }

std::string info() {
    char b[512];
    snprintf(b, sizeof(b), "%s, %s, %u x %u per eye%s", g_runtime.c_str(), g_headset.c_str(), g_size[0].recommendedImageRectWidth,
             g_size[0].recommendedImageRectHeight, g_gaze_ok ? ", eye tracking" : "");
    return b;
}
Size recommended() { return {int(g_size[0].recommendedImageRectWidth), int(g_size[0].recommendedImageRectHeight)}; }

void request_rate(float hz) {
    if (hz == g_rate_wanted) return;
    g_rate_wanted = hz;
    apply_rate();
}

void poll() {
    if (!created()) return;
    if (!g_session) {  // lost: the headset may come back
        const auto now = std::chrono::steady_clock::now();
        if (now < g_retry) return;
        g_retry = now + std::chrono::seconds(3);
        XrSystemGetInfo gi{XR_TYPE_SYSTEM_GET_INFO};
        gi.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
        XrResult r = xrGetSystem(g_instance, &gi, &g_system);
        if (r == XR_ERROR_INSTANCE_LOST) { lose(r); return; }
        if (r != XR_SUCCESS) return;
        XrGraphicsRequirementsVulkan2KHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
        xrGetVulkanGraphicsRequirements2KHR(g_instance, g_system, &req);
        std::string err;
        if (begin_session(err)) log("session restarted");
        return;
    }
    for (;;) {
        XrEventDataBuffer e{XR_TYPE_EVENT_DATA_BUFFER};
        const XrResult r = xrPollEvent(g_instance, &e);
        if (r == XR_EVENT_UNAVAILABLE) break;
        if (!check(r)) return;
        if (e.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) { lose(XR_ERROR_INSTANCE_LOST); return; }
        if (e.type == XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING) g_recentered = true;
        if (e.type == XR_TYPE_EVENT_DATA_INTERACTION_PROFILE_CHANGED) {
            std::string all;
            g_light_squeeze = false;
            for (int h = 0; h < 2; h++) {
                XrInteractionProfileState ps{XR_TYPE_INTERACTION_PROFILE_STATE};
                char b[XR_MAX_PATH_LENGTH] = "none";
                uint32_t n = 0;
                if (xrGetCurrentInteractionProfile(g_session, g_hand_path[h], &ps) == XR_SUCCESS && ps.interactionProfile)
                    xrPathToString(g_instance, ps.interactionProfile, sizeof(b), &n, b);
                if (strstr(b, "index_controller")) g_light_squeeze = true;
                all += std::string(h ? ", right " : "left ") + b;
            }
            if (all != g_profile) log("controllers: " + all);
            g_profile = all;
        }
        if (e.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
            g_state = reinterpret_cast<XrEventDataSessionStateChanged*>(&e)->state;
            if (g_state == XR_SESSION_STATE_READY) {
                XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                const XrResult b = xrBeginSession(g_session, &bi);
                g_begun = b == XR_SUCCESS;
                if (!g_begun) log("xrBeginSession: " + name_of(b));
                g_last_time = 0;
            } else if (g_state == XR_SESSION_STATE_STOPPING) {
                g_begun = false;
                xrEndSession(g_session);
            } else if (g_state == XR_SESSION_STATE_EXITING) {
                log("closed from the headset");
                g_quit = true;
                end_session();
                g_dead = true;
                return;
            } else if (g_state == XR_SESSION_STATE_LOSS_PENDING) { lose(XR_ERROR_SESSION_LOST); return; }
        }
    }
}

bool begin_frame(Frame& f) {
    f = Frame{};
    if (!running()) return false;
    XrFrameState fs{XR_TYPE_FRAME_STATE};
    XrFrameWaitInfo wi{XR_TYPE_FRAME_WAIT_INFO};
    XrFrameBeginInfo bi{XR_TYPE_FRAME_BEGIN_INFO};
    if (!check(xrWaitFrame(g_session, &wi, &fs)) || !check(xrBeginFrame(g_session, &bi))) return false;
    g_frame_open = true;
    g_time = fs.predictedDisplayTime;
    if (fs.predictedDisplayPeriod > 1000000) g_period = double(fs.predictedDisplayPeriod) * 1e-9;
    f.dt = g_last_time && g_time > g_last_time ? std::min(0.1, double(g_time - g_last_time) * 1e-9) : g_period;
    g_last_time = g_time;
    f.fps = float(1.0 / g_period);
    f.render = fs.shouldRender == XR_TRUE;
    f.recentered = g_recentered;
    g_recentered = false;
    f.head = locate(g_view);
    XrViewLocateInfo li{XR_TYPE_VIEW_LOCATE_INFO};
    li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
    li.displayTime = g_time; li.space = g_local;
    XrViewState vs{XR_TYPE_VIEW_STATE};
    XrView v[2] = {{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    uint32_t n = 0;
    const XrResult r = xrLocateViews(g_session, &li, &vs, 2, &n, v);
    const bool ok = r == XR_SUCCESS && n == 2 && (vs.viewStateFlags & XR_VIEW_STATE_ORIENTATION_VALID_BIT);
    for (int k = 0; k < 2; k++) {
        f.view[k].pose = to_pose(v[k].pose, ok);
        if (!ok) continue;
        f.view[k].tan[0] = std::tan(v[k].fov.angleLeft); f.view[k].tan[1] = std::tan(v[k].fov.angleRight);
        f.view[k].tan[2] = std::tan(v[k].fov.angleUp); f.view[k].tan[3] = std::tan(v[k].fov.angleDown);
    }
    if (!f.head.valid && ok) {  // (position lost: the views still have the last one)
        f.head = f.view[0].pose;
        for (int i = 0; i < 3; i++) f.head.p[i] = (f.view[0].pose.p[i] + f.view[1].pose.p[i]) * 0.5f;
    }
    f.render = f.render && ok;
    read_input(f.input);
    return true;
}

bool acquire(Chain which, int w, int h, Target& t) {
    if (!g_session || w <= 0 || h <= 0) return false;
    SwapChain& c = g_chain[which];
    const int layers = which == EYES ? 2 : 1;
    if (c.w != w || c.h != h) {
        free_chain(c);
        XrSwapchainCreateInfo ci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        ci.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
        ci.format = g_format; ci.sampleCount = 1;
        ci.width = uint32_t(w); ci.height = uint32_t(h);
        ci.faceCount = 1; ci.arraySize = uint32_t(layers); ci.mipCount = 1;
        XrResult r = xrCreateSwapchain(g_session, &ci, &c.sc);
        if (r != XR_SUCCESS) { c.sc = XR_NULL_HANDLE; log("xrCreateSwapchain: " + name_of(r)); return false; }
        c.w = w; c.h = h; c.layers = layers;
        uint32_t n = 0;
        xrEnumerateSwapchainImages(c.sc, 0, &n, nullptr);
        std::vector<XrSwapchainImageVulkan2KHR> im(n, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR});
        xrEnumerateSwapchainImages(c.sc, n, &n, reinterpret_cast<XrSwapchainImageBaseHeader*>(im.data()));
        for (const auto& i : im) {
            VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
            vi.image = i.image;
            vi.viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
            vi.format = VkFormat(g_format);
            vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, uint32_t(layers)};
            VkImageView v = VK_NULL_HANDLE;
            vkCreateImageView(ssne::vkr_context().device, &vi, nullptr, &v);
            c.images.push_back(i.image);
            c.views.push_back(v);
        }
    }
    uint32_t idx = 0;
    XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
    XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
    wi.timeout = XR_INFINITE_DURATION;
    if (c.held || !check(xrAcquireSwapchainImage(c.sc, &ai, &idx)) || !check(xrWaitSwapchainImage(c.sc, &wi))) return false;
    c.held = c.drawn = true;
    t = {c.images[idx], c.views[idx], VkFormat(g_format), w, h};
    return true;
}

void end_frame(bool eyes, const View view[2], const std::vector<Quad>& quads) {
    if (!g_session || !g_frame_open) return;
    for (SwapChain& c : g_chain)
        if (c.held) {
            XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
            xrReleaseSwapchainImage(c.sc, &ri);
            c.held = false;
        }
    std::vector<const XrCompositionLayerBaseHeader*> layers;
    XrCompositionLayerProjectionView pv[2];
    XrCompositionLayerProjection pl{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
    const SwapChain& e = g_chain[EYES];
    auto posef = [](const Pose& p) { return XrPosef{{p.q[0], p.q[1], p.q[2], p.q[3]}, {p.p[0], p.p[1], p.p[2]}}; };
    if (eyes && e.sc && e.drawn) {
        for (int k = 0; k < 2; k++) {
            pv[k] = {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW};
            pv[k].pose = posef(view[k].pose);
            pv[k].fov = {std::atan(view[k].tan[0]), std::atan(view[k].tan[1]), std::atan(view[k].tan[2]), std::atan(view[k].tan[3])};
            pv[k].subImage = {e.sc, {{0, 0}, {e.w, e.h}}, uint32_t(k)};
        }
        pl.space = g_local; pl.viewCount = 2; pl.views = pv;
        layers.push_back(reinterpret_cast<const XrCompositionLayerBaseHeader*>(&pl));
    }
    std::vector<XrCompositionLayerQuad> ql(quads.size(), {XR_TYPE_COMPOSITION_LAYER_QUAD});
    for (size_t i = 0; i < quads.size(); i++) {
        const SwapChain& c = g_chain[quads[i].chain];
        if (!c.sc || !c.drawn) continue;
        ql[i].layerFlags = XR_COMPOSITION_LAYER_BLEND_TEXTURE_SOURCE_ALPHA_BIT;
        ql[i].space = g_local;
        ql[i].eyeVisibility = XR_EYE_VISIBILITY_BOTH;
        ql[i].subImage = {c.sc, {{0, 0}, {c.w, c.h}}, 0};
        ql[i].pose = posef(quads[i].pose);
        ql[i].size = {quads[i].w, quads[i].h};
        layers.push_back(reinterpret_cast<const XrCompositionLayerBaseHeader*>(&ql[i]));
    }
    XrFrameEndInfo fi{XR_TYPE_FRAME_END_INFO};
    fi.displayTime = g_time;
    fi.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
    fi.layerCount = uint32_t(layers.size()); fi.layers = layers.data();
    g_frame_open = false;
    const XrResult r = xrEndFrame(g_session, &fi);
    if (r == XR_ERROR_SESSION_LOST || r == XR_ERROR_INSTANCE_LOST) lose(r);
    else if (r != XR_SUCCESS) {
        static int times = 0;
        if (times++ < 5) log("xrEndFrame: " + name_of(r));
    }
}

void haptic(int hand, float amplitude, float seconds) {
    if (!running() || !g_a.haptic || amplitude <= 0) return;
    XrHapticActionInfo hi{XR_TYPE_HAPTIC_ACTION_INFO, nullptr, g_a.haptic, g_hand_path[hand & 1]};
    XrHapticVibration v{XR_TYPE_HAPTIC_VIBRATION};
    v.amplitude = std::min(amplitude, 1.f);
    v.duration = XrDuration(double(seconds) * 1e9);
    v.frequency = XR_FREQUENCY_UNSPECIFIED;
    xrApplyHapticFeedback(g_session, &hi, reinterpret_cast<const XrHapticBaseHeader*>(&v));
}

} // namespace port::xr
#endif
