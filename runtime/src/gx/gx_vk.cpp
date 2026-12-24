// Vulkan renderer for recorded GX frames (see ssne/gx_vk.h). Same drawing rules as gx_gpu.cpp, which documents them;
// here a frame is kept and can be drawn several times: as the game meant it, or for both eyes of a headset at once
// (multiview: every draw is issued once, the vertex shader places it per eye).
#include "ssne/gx_vk.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include "gx_gpu_frame.h"
#include "gx_shaders.h"
#include "gx_vk_core.h"
#include "gx_vk_shaders.h"
#include "ssne/runtime.h"

namespace ssne {

using namespace vk;
using gx::DrawCfg;
using gx::GpuCmd;
using gx::GpuFrame;
using gx::GpuState;
using gx::Texture;

namespace {

constexpr int EFB_W = gx::EFB_W, EFB_H = gx::EFB_H;
constexpr VkFormat kColor = VK_FORMAT_R8G8B8A8_UNORM, kDepth = VK_FORMAT_D32_SFLOAT;
constexpr VkImageUsageFlags kTargetUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

bool g_ready = false;
std::string g_info;
VkrSettings g_set;
GpuStats g_stats{};
int g_msaa_max = 1;
bool g_fsr_tiles = false;
int g_tile_w = 16, g_tile_h = 16;   // pixels per entry of the shading rate image
int g_rate_layers = 2;               // 1: the driver has one rate image for both eyes
bool g_failed = false;               // no memory for the render targets

// ---------------------------------------------------------------- the frame
// What a draw is, for the VR views.
enum class Kind : uint8_t {
    WORLD,       // the 3D scene
    SKY,         // the same, on the far plane: infinitely far away
    GUN_MAIN,    // the first-person weapon (nearest part of the depth range); GUN_OTHER: the second of two
    GUN_OTHER,
    COCKPIT,     // drawn like a weapon while driving: belongs to the vehicle
    PASS,        // works on the picture as a whole (or draws into a part of it to be copied): the same in every view
    HUD, CROSSHAIR,
    VISOR,       // frames around the screen: the helmet's edge, the sniper scope
};
struct Current {
    std::unique_ptr<GpuFrame> f;
    Buf vtx, idx;
    std::vector<Kind> kind;     // per command
    std::vector<float> flat;    // per command: depth all of it lies at, or -1 (flat_plane_depth)
    float cabin[4] = {};        // the same of a vehicle's cockpit (Kind::COCKPIT), if there is one
    float gun[4] = {};          // the same of the first-person weapon
    float depth[4] = {};        // the scene's p4, p5 and viewport z scale, offset: depth -> distance
} g_cur, g_kept;                // kept: the last one with a 3D scene (vkr_keep_frame)
bool g_keep = true;
VkImageView g_hud_view = VK_NULL_HANDLE;
uint64_t g_frames = 0;          // frames taken over so far: the clock for evicting textures

// ---------------------------------------------------------------- where frames are drawn
struct Copy { Img raw, conv; int conv_fmt = -1; uint64_t used = 0; };
struct Target {
    double sx = 1, sy = 1;      // pixels per EFB pixel
    float wide = 1;
    int layers = 1, msaa = 1, rows = EFB_H;
    Img color, depth, resolve;
    Img rate;                   // shading rates (foveation)
    bool use_rate = false;
    std::unordered_map<uint64_t, Copy> copies;  // EFB copies by id
    std::unordered_map<uint64_t, Copy> views;   // copies read in another format: id * 16 + format
    std::vector<Img> pool;      // recycled copy images
    int SX(int x) const { return int(std::lround(double(x) * sx * wide)); }
    int SY(int y) const { return int(std::lround(double(y) * sy)); }
} g_flat, g_eyes, g_hud, g_scope;

Img g_white, g_out, g_fill, g_fill_src;
bool g_fill_valid = false;
int g_out_w = 0, g_out_h = 0;
uint64_t g_out_seq = 0;
float g_out_wide = 1;
std::unordered_map<uint64_t, std::pair<Img, uint64_t>> g_textures;  // decoded textures by id, last use
std::unordered_map<uint32_t, VkSampler> g_samplers;
VkImageView g_eyes_view = VK_NULL_HANDLE;  // vkr_eyes_output
int g_eyes_w = 0, g_eyes_h = 0;
std::vector<Img> g_made;        // vkr_make_image, vkr_texture

VkSampler sampler_for(uint32_t minf, bool mag_linear, uint32_t ws, uint32_t wt, int aniso = 1) {
    const uint32_t key = minf | uint32_t(mag_linear) << 3 | ws << 4 | wt << 6 | uint32_t(aniso) << 8;
    auto it = g_samplers.find(key);
    if (it != g_samplers.end()) return it->second;
    static const VkSamplerAddressMode wraps[3] = {VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_REPEAT,
                                                  VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT};
    VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    ci.magFilter = mag_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    ci.minFilter = minf == 0 || minf == 1 || minf == 2 ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
    ci.mipmapMode = minf == 2 || minf == 6 ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    ci.maxLod = minf == 1 || minf == 2 || minf == 5 || minf == 6 ? VK_LOD_CLAMP_NONE : 0.25f;  // (0.25: no mipmaps)
    ci.addressModeU = wraps[ws]; ci.addressModeV = wraps[wt]; ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (aniso > 1) { ci.anisotropyEnable = VK_TRUE; ci.maxAnisotropy = std::min(float(aniso), g_limits.maxSamplerAnisotropy); }
    VkSampler s = VK_NULL_HANDLE;
    vkCreateSampler(g_ctx.device, &ci, nullptr, &s);
    return g_samplers[key] = s;
}

// ---------------------------------------------------------------- rendering state
Target* g_in = nullptr;         // the target whose EFB is being rendered to (inside vkCmdBeginRendering)
VkPipeline g_bound = VK_NULL_HANDLE;
VkDescriptorSet g_bound_tex = VK_NULL_HANDLE;
struct { VkDescriptorSet set; uint32_t off[3]; bool dirty; std::string last[3]; } g_uni;
struct { float vp[6]; VkRect2D sc; uint32_t cull, zt, zw, zf; } g_dyn;
bool g_dyn_valid = false;

void end_pass() {
    if (!g_in) return;
    vkCmdEndRendering(g_cmd);
    g_in = nullptr;
}

void forget_bindings() {
    g_bound = VK_NULL_HANDLE;
    g_bound_tex = VK_NULL_HANDLE;
    g_uni.set = VK_NULL_HANDLE;
    g_uni.dirty = true;
    for (auto& l : g_uni.last) l.clear();
    g_dyn_valid = false;
}

// Uniform block `i` for the next draw (blocks that didn't change are not written again).
void uniform(int i, const void* d, size_t n) {
    if (g_uni.set && g_uni.last[i].size() == n && !memcmp(g_uni.last[i].data(), d, n)) return;
    Up u = upload(n, std::max<VkDeviceSize>(16, g_limits.minUniformBufferOffsetAlignment));
    memcpy(u.ptr, d, n);
    if (u.uniforms != g_uni.set) {  // another buffer: what the other blocks hold moves along
        g_uni.set = u.uniforms;
        for (int k = 0; k < 3; k++) {
            g_uni.off[k] = 0;
            if (k == i || g_uni.last[k].empty()) continue;
            Up m = upload(g_uni.last[k].size(), std::max<VkDeviceSize>(16, g_limits.minUniformBufferOffsetAlignment));
            memcpy(m.ptr, g_uni.last[k].data(), g_uni.last[k].size());
            g_uni.off[k] = uint32_t(m.off);
        }
    }
    g_uni.off[i] = uint32_t(u.off);
    g_uni.last[i].assign(static_cast<const char*>(d), n);
    g_uni.dirty = true;
}
void bind_uniforms() {
    if (!g_uni.dirty) return;
    vkCmdBindDescriptorSets(g_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_layout, 0, 1, &g_uni.set, 3, g_uni.off);
    g_uni.dirty = false;
}
void bind_textures(const VkImageView v[8], const VkSampler s[8]) {
    VkDescriptorSet t = texture_set(v, s);
    if (t == g_bound_tex) return;
    vkCmdBindDescriptorSets(g_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_layout, 1, 1, &t, 0, nullptr);
    g_bound_tex = t;
}
void set_dynamic(const float vp[6], const VkRect2D& sc, uint32_t cull, bool ztest, bool zwrite, uint32_t zfunc) {
    auto& d = g_dyn;
    const bool all = !g_dyn_valid;
    if (all || memcmp(d.vp, vp, 24)) {
        VkViewport v{vp[0], vp[1], vp[2], vp[3], vp[4], vp[5]};
        vkCmdSetViewport(g_cmd, 0, 1, &v);
        memcpy(d.vp, vp, 24);
    }
    if (all || memcmp(&d.sc, &sc, sizeof(sc))) { vkCmdSetScissor(g_cmd, 0, 1, &sc); d.sc = sc; }
    if (all || d.cull != cull) { vkCmdSetCullMode(g_cmd, cull); d.cull = cull; }
    if (all || d.zt != ztest) { vkCmdSetDepthTestEnable(g_cmd, ztest); d.zt = ztest; }
    if (all || d.zw != zwrite) { vkCmdSetDepthWriteEnable(g_cmd, zwrite); d.zw = zwrite; }
    if (all || d.zf != zfunc) { vkCmdSetDepthCompareOp(g_cmd, VkCompareOp(zfunc)); d.zf = zfunc; }  // (same order as GX)
    g_dyn_valid = true;
}

// Rendering to a target's EFB; `clear`: starts from black at the far plane (else the contents stay).
void begin_pass(Target& t, bool clear = false, bool color_only = false) {
    if (g_in == &t && !clear && !color_only) return;
    end_pass();
    const bool rate = t.use_rate && !color_only;
    use_color(t.color, clear);
    if (!color_only) use_depth(t.depth, clear);
    VkRenderingAttachmentInfo c{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO}, d{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    c.imageView = t.color.target; c.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    d.imageView = t.depth.target; d.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
    c.loadOp = d.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
    c.storeOp = d.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    d.clearValue.depthStencil.depth = 1;
    VkRenderingFragmentShadingRateAttachmentInfoKHR r{VK_STRUCTURE_TYPE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR};
    VkRenderingInfo i{VK_STRUCTURE_TYPE_RENDERING_INFO};
    if (rate) {
        r.imageView = t.rate.view; r.imageLayout = VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR;
        r.shadingRateAttachmentTexelSize = {uint32_t(g_tile_w), uint32_t(g_tile_h)};
        i.pNext = &r;
    }
    i.renderArea = {{0, 0}, {uint32_t(t.color.w), uint32_t(t.color.h)}};
    i.layerCount = 1;
    i.viewMask = t.layers == 2 ? 3 : 0;
    i.colorAttachmentCount = 1; i.pColorAttachments = &c;
    i.pDepthAttachment = color_only ? nullptr : &d;
    vkCmdBeginRendering(g_cmd, &i);
    g_in = &t;
    forget_bindings();
}

// ---------------------------------------------------------------- fixed passes
const char* kFullVS =
    "void main() { vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }\n";
#define SSNE_VK_FS "layout(set=1, binding=0) uniform sampler2DArray u_tex[8];\nlayout(location=0) out vec4 o;\n"

const char* kCopyFS = SSNE_VK_FS
    "layout(set=0, binding=0, std430) uniform U { ivec4 u_rect; };  // source origin, half size\n"
    "void main() {\n"
    "  ivec2 d = ivec2(gl_FragCoord.xy);\n"
    "  if (u_rect.z != 0) {  // 2x2 box filter over EFB pixels (gx_gpu.cpp, kCopyFS)\n"
    "    vec2 c = vec2(u_rect.xy) + vec2(d) * 2.0 + 1.0;\n"
    "    o = texture(u_tex[0], vec3(c / vec2(textureSize(u_tex[0], 0).xy), float(gl_ViewIndex)));\n"
    "  } else o = texelFetch(u_tex[0], ivec3(u_rect.xy + d, gl_ViewIndex), 0);\n"
    "}\n";
const char* kReinterpretFS = SSNE_VK_FS
    "layout(set=0, binding=0, std430) uniform U { ivec4 u_m; };\n" SSNE_REINT_FUNC
    "void main() { o = reint(texelFetch(u_tex[0], ivec3(ivec2(gl_FragCoord.xy), gl_ViewIndex), 0), u_m); }\n";
const char* kCopyBothFS = SSNE_VK_FS
    "layout(location=1) out vec4 o2;\n"
    "layout(set=0, binding=0, std430) uniform U { ivec4 u_rect, u_m; };\n" SSNE_REINT_FUNC
    "void main() { o = texelFetch(u_tex[0], ivec3(u_rect.xy + ivec2(gl_FragCoord.xy), gl_ViewIndex), 0); o2 = reint(o, u_m); }\n";
const char* kColorFS =
    "layout(location=0) out vec4 o;\nlayout(set=0, binding=0, std430) uniform U { vec4 u_c; };\nvoid main() { o = u_c; }\n";
const char* kFillFS = SSNE_VK_FS
    "layout(set=0, binding=0, std430) uniform U { vec4 u_p; };  // 1 / size, level\n"
    "void main() {\n"
    "  vec2 uv = gl_FragCoord.xy * u_p.xy;\n  vec3 c = vec3(0.0);\n"
    "  for (int y = -1; y <= 1; y++)\n"
    "    for (int x = -1; x <= 1; x++) c += textureLod(u_tex[0], vec3(uv + vec2(x, y) * u_p.xy, 0.0), u_p.z).rgb;\n"
    "  o = vec4(c * (0.4 / 9.0), 1.0);\n"
    "}\n";
#define SSNE_VK_FXAA \
    "float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }\n" \
    "vec3 px(vec2 uv) { return textureLod(u_tex[0], vec3(uv, float(gl_ViewIndex)), 0.0).rgb; }\n" \
    "vec3 fxaa(vec2 uv, vec2 r) {  // see gx_gpu.cpp, kFxaaFS\n" \
    "  vec3 m = px(uv);\n" \
    "  float lnw = luma(px(uv - r)), lne = luma(px(uv + vec2(r.x, -r.y))), lsw = luma(px(uv + vec2(-r.x, r.y))), lse = luma(px(uv + r)), lm = luma(m);\n" \
    "  float lmin = min(lm, min(min(lnw, lne), min(lsw, lse))), lmax = max(lm, max(max(lnw, lne), max(lsw, lse)));\n" \
    "  if (lmax - lmin < max(0.0312, lmax * 0.125)) return m;\n" \
    "  vec2 dir = vec2(-((lnw + lne) - (lsw + lse)), (lnw + lsw) - (lne + lse));\n" \
    "  float reduce = max((lnw + lne + lsw + lse) * (0.25 / 8.0), 1.0 / 128.0);\n" \
    "  dir = clamp(dir / (min(abs(dir.x), abs(dir.y)) + reduce), vec2(-8.0), vec2(8.0)) * r;\n" \
    "  vec3 a = 0.5 * (px(uv + dir * (1.0 / 3.0 - 0.5)) + px(uv + dir * (2.0 / 3.0 - 0.5)));\n" \
    "  vec3 b = a * 0.5 + 0.25 * (px(uv - dir * 0.5) + px(uv + dir * 0.5));\n" \
    "  float lb = luma(b);\n" \
    "  return lb < lmin || lb > lmax ? a : b;\n" \
    "}\n"
const char* kFxaaFS = SSNE_VK_FS
    "layout(set=0, binding=0, std430) uniform U { vec4 u_p; };\n" SSNE_VK_FXAA
    "void main() { o = vec4(fxaa(gl_FragCoord.xy * u_p.xy, u_p.xy), 1.0); }\n";
// A finished picture to where it is shown. The game's colors are display values: an sRGB image gets them linearized.
const char* kShowFS = SSNE_VK_FS
    "layout(set=0, binding=0, std430) uniform U { vec4 u_size; vec4 u_rcp; ivec4 u_mode; vec4 u_uv; };  // mode: sRGB target, 0 opaque 1 premultiplied, FXAA\n"
    SSNE_VK_FXAA
    "vec3 lin(vec3 c) { return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThanEqual(c, vec3(0.04045))); }\n"
    "void main() {\n"
    "  vec2 f = gl_FragCoord.xy / u_size.xy, uv = mix(u_uv.xy, u_uv.zw, f);\n"
    "  vec4 c = u_mode.z != 0 ? vec4(fxaa(uv, u_rcp.xy), 1.0) : textureLod(u_tex[0], vec3(uv, float(gl_ViewIndex)), 0.0);\n"
    "  if (u_mode.y == 1) {\n"
    "    vec3 k = c.a > 0.004 ? min(c.rgb / c.a, vec3(1.0)) : vec3(0.0);\n"
    "    vec3 glow = max(c.rgb - vec3(c.a), vec3(0.0));  // additive parts: light without cover\n"
    "    o = u_mode.x != 0 ? vec4(lin(k) * c.a + lin(glow), c.a) : c;\n"
    "    return;\n"
    "  }\n"
    "  o = vec4(u_mode.x != 0 ? lin(c.rgb) : c.rgb, 1.0);\n"
    "}\n";
// Models of our own: light baked into the vertices, one sun on top, a little shine and grain.
#define SSNE_VK_MESH_U \
    "layout(set=0, binding=0, std430) uniform U { vec4 u_view[2], u_eye[6], u_m[3], u_z, u_sun, u_light; };\n"
const char* kMeshVS = SSNE_VK_MESH_U
    "layout(location=0) in vec4 a_pos;\nlayout(location=1) in vec4 a_nrm;\nlayout(location=2) in vec4 a_col;\n"
    "layout(location=0) out vec3 v_nrm;\nlayout(location=1) out vec3 v_to;\nlayout(location=2) out vec4 v_col;\nlayout(location=3) out vec4 v_at;\n"
    "void main() {\n"
    "  vec4 q = vec4(a_pos.xyz * 4.0, 1.0), w = vec4(dot(u_m[0], q), dot(u_m[1], q), dot(u_m[2], q), 1.0);\n"
    "  v_nrm = vec3(dot(u_m[0].xyz, a_nrm.xyz), dot(u_m[1].xyz, a_nrm.xyz), dot(u_m[2].xyz, a_nrm.xyz));\n"
    "  int e = gl_ViewIndex * 3; vec4 v = u_view[gl_ViewIndex];\n"
    "  vec3 p = vec3(dot(u_eye[e], w), dot(u_eye[e + 1], w), dot(u_eye[e + 2], w));\n"
    "  v_to = -(u_eye[e].xyz * p.x + u_eye[e + 1].xyz * p.y + u_eye[e + 2].xyz * p.z);  // to the eye, tracking\n"
    "  v_col = a_col; v_at = vec4(q.xyz, a_nrm.w);\n"
    "  gl_Position = vec4((2.0 * p.x + (v.y + v.x) * p.z) / (v.y - v.x), -(2.0 * p.y + (v.z + v.w) * p.z) / (v.z - v.w), u_z.x * p.z + u_z.y - p.z, -p.z);\n"
    "}\n";
const char* kMeshFS = SSNE_VK_MESH_U
    "layout(location=0) in vec3 v_nrm;\nlayout(location=1) in vec3 v_to;\nlayout(location=2) in vec4 v_col;\nlayout(location=3) in vec4 v_at;\n"
    "layout(location=0) out vec4 o;\n"
    "float h(vec3 p) { return fract(sin(dot(p, vec3(12.99, 78.23, 37.72))) * 43758.5); }\n"
    "float noise(vec3 p) {\n"
    "  vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);\n"
    "  return mix(mix(mix(h(i), h(i + vec3(1, 0, 0)), f.x), mix(h(i + vec3(0, 1, 0)), h(i + vec3(1, 1, 0)), f.x), f.y),\n"
    "             mix(mix(h(i + vec3(0, 0, 1)), h(i + vec3(1, 0, 1)), f.x), mix(h(i + vec3(0, 1, 1)), h(i + vec3(1, 1, 1)), f.x), f.y), f.z);\n"
    "}\n"
    "void main() {\n"
    "  vec3 c = pow(v_col.rgb, vec3(2.2)), v = normalize(v_to), n = normalize(v_nrm);\n"
    "  float lit = v_col.a * 1.5, gloss = v_at.w;\n"
    "  if (gloss < 0.0) c *= -1.4 * gloss;                    // lamps, dials\n"
    "  else {\n"
    "    if (dot(n, v) < 0.0) n = -n;\n"
    "    float s = dot(n, u_sun.xyz) * 0.5 + 0.5;\n"
    "    c *= 0.88 + 0.16 * noise(v_at.xyz * 9.0) + 0.08 * noise(v_at.xyz * 55.0);\n"
    "    c *= 0.5 + 0.18 * n.y + 0.55 * s * s;\n"
    "    float k = pow(max(dot(n, normalize(v + u_sun.xyz)), 0.0), mix(6.0, 80.0, gloss));\n"
    "    c += vec3(0.30 * k + 0.10 * pow(1.0 - max(dot(n, v), 0.0), 4.0)) * gloss * gloss;\n"
    "    c *= lit * u_light.rgb;\n"
    "  }\n"
    "  o = vec4(pow(min(c, vec3(1.0)), vec3(1.0 / 2.2)), 1.0);\n"
    "}\n";
// The scope's eyepiece: glass on the gun, showing the scope's picture along each eye's line of sight, black past its edge.
#define SSNE_VK_LENS_U \
    "layout(set=0, binding=0, std430) uniform U { vec4 u_view[2], u_eye[6], u_center, u_right, u_up, u_z; };  // u_z: p4, p5, edge, bold\n"
const char* kLensVS = SSNE_VK_LENS_U
    "layout(location=0) out vec2 v_q;\nlayout(location=1) out vec3 v_ray;\n"
    "void main() {\n"
    "  const vec2 k[6] = vec2[6](vec2(-1, -1), vec2(1, -1), vec2(-1, 1), vec2(-1, 1), vec2(1, -1), vec2(1, 1));\n"
    "  vec2 q = k[gl_VertexIndex];\n"
    "  vec4 w = vec4(u_center.xyz + u_right.xyz * q.x + u_up.xyz * q.y, 1.0);\n"
    "  int e = gl_ViewIndex * 3; vec4 v = u_view[gl_ViewIndex];\n"
    "  vec3 p = vec3(dot(u_eye[e], w), dot(u_eye[e + 1], w), dot(u_eye[e + 2], w));\n"
    "  vec3 ray = u_eye[e].xyz * p.x + u_eye[e + 1].xyz * p.y + u_eye[e + 2].xyz * p.z, r = normalize(u_right.xyz), u = normalize(u_up.xyz);\n"
    "  v_q = q; v_ray = vec3(dot(ray, r), dot(ray, u), dot(ray, cross(u, r)));  // to the right, up, ahead along the barrel\n"
    "  gl_Position = vec4((2.0 * p.x + (v.y + v.x) * p.z) / (v.y - v.x), -(2.0 * p.y + (v.z + v.w) * p.z) / (v.z - v.w), u_z.x * p.z + u_z.y - p.z, -p.z);\n"
    "}\n";
const char* kLensFS = SSNE_VK_FS SSNE_VK_LENS_U
    "layout(location=0) in vec2 v_q;\nlayout(location=1) in vec3 v_ray;\n"
    "void main() {\n"
    "  float rim = length(v_q);\n"
    "  if (rim > 1.0) discard;\n"
    "  vec2 t = v_ray.xy / max(v_ray.z, 1e-6), s = t / u_z.z, a = abs(t);\n"
    "  float px = max(fwidth(t.x), fwidth(t.y)), w = max(u_z.w != 0.0 ? 0.0022 : 0.0014, 0.7 * px), n = min(a.x, a.y), far = max(a.x, a.y);\n"
    "  vec3 c = textureLod(u_tex[0], vec3(s.x * 0.5 + 0.5, 0.5 - s.y * 0.5, 0.0), 0.0).rgb;\n"
    "  if (far > 0.1) w *= 3.0;                           // the cross: thick posts, thin lines, a red point in the middle\n"
    "  c *= 1.0 - 0.95 * (1.0 - smoothstep(w - 0.5 * px, w + 0.5 * px, n));\n"
    "  float dot_ = max(0.0035, 1.2 * px);\n"
    "  c = mix(vec3(1.0, 0.12, 0.08), c, smoothstep(dot_ - 0.5 * px, dot_ + 0.5 * px, length(t)));\n"
    "  c *= (1.0 - smoothstep(0.82, 1.0, length(s))) * (1.0 - smoothstep(0.86, 0.98, rim));\n"
    "  o = vec4(v_ray.z > 0.0 ? c : vec3(0.0), 1.0);\n"
    "}\n";
// Aim lasers: a thin beam from each gun, hidden behind whatever is nearer, and a spot on the surface at its end.
#define SSNE_VK_LASER(TEX, FETCH) \
    "layout(set=1, binding=0) uniform " TEX " u_tex[8];\nlayout(location=0) out vec4 o;\n" \
    "layout(set=0, binding=0, std430) uniform U { vec4 u_view[2], u_z, u_size, u_pos[4], u_dir[4], u_color; };\n" \
    "void main() {\n" \
    "  float d = texelFetch(u_tex[0], ivec3(ivec2(gl_FragCoord.xy), gl_ViewIndex), " FETCH ").r;\n" \
    "  float n = (d * 16777216.0 - u_z.w) / u_z.z;            // clip z / w\n" \
    "  if (n < -1.001) discard;                               // the gun's part of the depth range\n" \
    "  float z = n >= -1e-7 ? -4000.0 : max(-u_z.y / (u_z.x + n), -4000.0);  // n * -z = p4 * z + p5\n" \
    "  vec2 uv = gl_FragCoord.xy / u_size.xy; vec4 v = u_view[gl_ViewIndex];\n" \
    "  vec3 ray = vec3(mix(v.x, v.y, uv.x), mix(v.z, v.w, uv.y), -1.0), p = ray * -z;\n" \
    "  float far = length(p), pixel = (v.y - v.x) / u_size.x, a = 0.0;\n" \
    "  ray = normalize(ray);\n" \
    "  for (int i = 0; i < 2; i++) {\n" \
    "    vec4 s = u_pos[gl_ViewIndex * 2 + i], q = u_dir[gl_ViewIndex * 2 + i];\n" \
    "    if (s.w == 0.0) continue;\n" \
    "    // the closest points of the line of sight (ray * t) and the beam (s + q * b)\n" \
    "    float c = dot(ray, q.xyz), e = dot(ray, s.xyz), g = dot(q.xyz, s.xyz);\n" \
    "    float b = clamp((c * e - g) / max(1.0 - c * c, 1e-6), 0.0, q.w), t = max(e + c * b, 0.0);\n" \
    "    if (t < far + 0.02) {\n" \
    "      float r = max(u_size.w, pixel * t);\n" \
    "      a = max(a, 0.8 * (1.0 - smoothstep(0.4, 1.3, length(ray * t - s.xyz - q.xyz * b) / r)));\n" \
    "    }\n" \
    "    if (s.w > 1.5) {\n" \
    "      float r = length(p - s.xyz - q.xyz * q.w) / (u_size.z * max(far, 0.5));\n" \
    "      a = max(a, max(1.0 - smoothstep(0.55, 1.0, r), 0.3 * (1.0 - smoothstep(0.8, 2.2, r))));\n" \
    "    }\n" \
    "  }\n" \
    "  if (a <= 0.0) discard;\n" \
    "  o = vec4(u_color.rgb, u_color.a * a);\n" \
    "}\n"
const char* kLaserFS = SSNE_VK_LASER("sampler2DArray", "0");
const char* kLaserMsFS = SSNE_VK_LASER("sampler2DMSArray", "0");
const char* kQuadVS =
    "layout(set=0, binding=0, std430) uniform U { vec4 u_view[2], u_eye[6], u_center, u_right, u_up, u_uv, u_color, u_shape; };\n"
    "layout(location=0) out vec2 v_uv;\nlayout(location=1) out vec2 v_q;\n"
    "void main() {\n"
    "  const vec2 k[6] = vec2[6](vec2(-1, -1), vec2(1, -1), vec2(-1, 1), vec2(-1, 1), vec2(1, -1), vec2(1, 1));\n"
    "  vec2 q = k[gl_VertexIndex];\n"
    "  vec4 w = vec4(u_center.xyz + u_right.xyz * q.x + u_up.xyz * q.y, 1.0);\n"
    "  int e = gl_ViewIndex * 3; vec4 v = u_view[gl_ViewIndex];\n"
    "  vec3 p = vec3(dot(u_eye[e], w), dot(u_eye[e + 1], w), dot(u_eye[e + 2], w));\n"
    "  v_q = q; v_uv = mix(u_uv.xy, u_uv.zw, vec2(q.x, -q.y) * 0.5 + 0.5);\n"
    "  gl_Position = vec4((2.0 * p.x + (v.y + v.x) * p.z) / (v.y - v.x), -(2.0 * p.y + (v.z + v.w) * p.z) / (v.z - v.w), 0.0, -p.z);\n"
    "}\n";
const char* kQuadFS = SSNE_VK_FS
    "layout(set=0, binding=0, std430) uniform U { vec4 u_view[2], u_eye[6], u_center, u_right, u_up, u_uv, u_color, u_shape; };\n"
    "layout(location=0) in vec2 v_uv;\nlayout(location=1) in vec2 v_q;\n"
    "void main() {\n"
    "  vec4 c = u_color;\n"
    "  if (u_shape.z != 0.0) {\n"
    "    vec4 k = texture(u_tex[0], vec3(v_uv, 0.0));\n"
    "    if (u_shape.w != 0.0) k.rgb = k.a > 0.004 ? min(k.rgb / k.a, vec3(1.0)) : vec3(0.0);\n"
    "    c *= k;\n"
    "  }\n"
    "  if (u_shape.x > 0.0) {\n"
    "    float r = length(v_q), e = fwidth(r);\n"
    "    c.a *= 1.0 - smoothstep(1.0 - e, 1.0, r);\n"
    "    if (u_shape.x > 1.0) c.a *= smoothstep(u_shape.x - 1.0 - e, u_shape.x - 1.0, r);\n"
    "    if (u_shape.y < 1.0 && fract(atan(v_q.x, v_q.y) / 6.2831853 + 1.0) > u_shape.y) discard;\n"
    "  }\n"
    "  if (c.a <= 0.003) discard;\n"
    "  o = c;\n"
    "}\n";

// Draws `count` vertices with a fixed pipeline inside the current rendering.
void fixed_draw(VkPipeline p, const void* u, size_t un, VkImageView tex, VkSampler smp, VkRect2D area, int count = 3) {
    if (!p) return;
    vkCmdBindPipeline(g_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    g_bound = p;
    uniform(0, u, un);
    bind_uniforms();
    VkImageView v[8];
    VkSampler s[8];
    for (int i = 0; i < 8; i++) { v[i] = i || !tex ? (tex ? tex : g_white.view) : tex; s[i] = smp ? smp : sampler_for(0, false, 0, 0); }
    bind_textures(v, s);
    const float vp[6] = {float(area.offset.x), float(area.offset.y), float(area.extent.width), float(area.extent.height), 0, 1};
    set_dynamic(vp, area, 0, false, false, VK_COMPARE_OP_ALWAYS);
    vkCmdDraw(g_cmd, uint32_t(count), 1, 0, 0);
}

Buf g_mesh_vtx, g_mesh_idx;
void draw_meshes(Target& t, const VkrEyes& e) {
    if (!e.nmeshes || !g_mesh_vtx.buf || !g_mesh_idx.buf) return;
    begin_pass(t);
    FixedKey k;
    k.stereo = 1; k.samples = t.msaa; k.depth = 1; k.rate = t.use_rate; k.mesh = 1; k.mask = 7;
    VkPipeline p = fixed_pipeline(k, kMeshVS, kMeshFS);
    if (!p) return;
    vkCmdBindPipeline(g_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    VkDeviceSize zero = 0;
    vkCmdBindVertexBuffers(g_cmd, 0, 1, &g_mesh_vtx.buf, &zero);
    vkCmdBindIndexBuffer(g_cmd, g_mesh_idx.buf, 0, VK_INDEX_TYPE_UINT32);
    VkImageView view[8];
    VkSampler smp[8];
    for (int i = 0; i < 8; i++) { view[i] = g_white.view; smp[i] = sampler_for(0, false, 0, 0); }
    // The depth range of the game's own cockpit; without one, the very front of it (4 cm to 25 m).
    const bool own = g_cur.cabin[2] != 0;
    const float n = .05f, f = 30, z[2] = {own ? g_cur.cabin[0] : -n / (f - n), own ? g_cur.cabin[1] : -f * n / (f - n)};
    const float d0 = own ? std::clamp((g_cur.cabin[3] - g_cur.cabin[2]) / 16777216.f, 0.f, 1.f) : 0.f;
    const float d1 = own ? std::clamp(g_cur.cabin[3] / 16777216.f, 0.f, 1.f) : .02f;
    const float vp[6] = {0, 0, float(e.w), float(e.h), d0, d1};
    set_dynamic(vp, {{0, 0}, {uint32_t(e.w), uint32_t(e.h)}}, 0, true, true, VK_COMPARE_OP_LESS_OR_EQUAL);
    for (int i = 0; i < e.nmeshes; i++) {
        const VkrMesh& m = e.meshes[i];
        struct { float view[2][4], eye[6][4], m[3][4], z[4], sun[4], light[4]; } u{};
        memcpy(u.view, e.tan, sizeof(u.view)); memcpy(u.eye, e.eye, sizeof(u.eye)); memcpy(u.m, m.place, sizeof(u.m));
        u.z[0] = z[0]; u.z[1] = z[1];
        memcpy(u.sun, e.sun, 12); memcpy(u.light, m.light, 12);
        uniform(0, &u, sizeof(u));
        bind_uniforms();
        if (!i) bind_textures(view, smp);
        vkCmdDrawIndexed(g_cmd, m.count, 1, m.first, 0, 0);
    }
    g_bound = VK_NULL_HANDLE;
    end_pass();
}

VkImageView g_scope_view = VK_NULL_HANDLE;  // the scope's picture in this frame
void draw_lens(Target& t, const VkrEyes& e) {
    if (!e.lens.on || !g_scope_view || g_cur.gun[2] == 0) return;
    begin_pass(t);
    FixedKey k;
    k.stereo = 1; k.samples = t.msaa; k.depth = 1; k.rate = t.use_rate; k.mask = 7;
    VkPipeline p = fixed_pipeline(k, kLensVS, kLensFS);
    if (!p) return;
    vkCmdBindPipeline(g_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    VkImageView view[8];
    VkSampler smp[8];
    for (int i = 0; i < 8; i++) { view[i] = g_scope_view; smp[i] = sampler_for(4, true, 0, 0); }
    struct { float view[2][4], eye[6][4], center[4], right[4], up[4], z[4]; } u{};
    memcpy(u.view, e.tan, sizeof(u.view)); memcpy(u.eye, e.eye, sizeof(u.eye));
    memcpy(u.center, e.lens.center, 12); memcpy(u.right, e.lens.right, 12); memcpy(u.up, e.lens.up, 12);
    u.z[0] = g_cur.gun[0]; u.z[1] = g_cur.gun[1]; u.z[2] = e.lens.edge; u.z[3] = e.lens.bold;
    uniform(0, &u, sizeof(u));
    bind_uniforms();
    bind_textures(view, smp);
    const float d0 = std::clamp((g_cur.gun[3] - g_cur.gun[2]) / 16777216.f, 0.f, 1.f), d1 = std::clamp(g_cur.gun[3] / 16777216.f, 0.f, 1.f);
    const float vp[6] = {0, 0, float(e.w), float(e.h), d0, d1};
    set_dynamic(vp, {{0, 0}, {uint32_t(e.w), uint32_t(e.h)}}, 0, true, true, VK_COMPARE_OP_LESS_OR_EQUAL);
    vkCmdDraw(g_cmd, 6, 1, 0, 0);
    g_bound = VK_NULL_HANDLE;
    end_pass();
}

struct Dst { VkImageView view; VkFormat fmt; };
// A pass over one or two images. Sources must be in the sampled layout, destinations in the color layout.
void fixed_pass(const char* fs, std::initializer_list<Dst> dst, VkRect2D area, bool stereo, bool keep, const void* u, size_t un,
                VkImageView tex, VkSampler smp) {
    end_pass();
    VkRenderingAttachmentInfo c[2];
    FixedKey k;
    k.targets = 0;
    for (const Dst& d : dst) {
        auto& a = c[k.targets];
        a = {VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        a.imageView = d.view; a.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.loadOp = keep ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        if (!k.targets++) k.format = d.fmt;
    }
    k.stereo = stereo;
    VkRenderingInfo i{VK_STRUCTURE_TYPE_RENDERING_INFO};
    i.renderArea = area;
    i.layerCount = 1; i.viewMask = stereo ? 3 : 0;
    i.colorAttachmentCount = uint32_t(k.targets); i.pColorAttachments = c;
    VkPipeline p = fixed_pipeline(k, kFullVS, fs);
    vkCmdBeginRendering(g_cmd, &i);
    forget_bindings();
    fixed_draw(p, u, un, tex, smp, area);
    vkCmdEndRendering(g_cmd);
    forget_bindings();
}

VkRect2D rect(int x, int y, int w, int h) { return {{x, y}, {uint32_t(std::max(0, w)), uint32_t(std::max(0, h))}}; }

// ---------------------------------------------------------------- targets
void drop_copies(Target& t) {
    for (auto* m : {&t.copies, &t.views}) {
        for (auto& [k, c] : *m) { destroy(c.raw); destroy(c.conv); }
        m->clear();
    }
    for (auto& i : t.pool) destroy(i);
    t.pool.clear();
}
void drop_target(Target& t) {
    drop_copies(t);
    destroy(t.color); destroy(t.depth); destroy(t.resolve); destroy(t.rate);
}

// Sizes a target; true if its images are new (empty).
bool setup_target(Target& t, double sx, double sy, float wide, int rows, int layers, int msaa) {
    msaa = std::min(msaa, g_msaa_max);
    if (t.color && t.sx == sx && t.sy == sy && t.wide == wide && t.layers == layers && t.msaa == msaa && t.rows == rows) return false;
    end_pass();
    if (&t == &g_hud) g_hud_view = VK_NULL_HANDLE;
    drop_target(t);
    t.sx = sx; t.sy = sy; t.wide = wide; t.layers = layers; t.msaa = msaa; t.rows = rows;
    const int w = t.SX(EFB_W), h = t.SY(rows);
    for (;;) {
        bool ok = create_image(t.color, w, h, layers, 1, msaa, kColor, msaa > 1 ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT : kTargetUsage);
        ok = ok && create_image(t.depth, w, h, layers, 1, msaa, kDepth, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        ok = ok && (msaa <= 1 || create_image(t.resolve, w, h, layers, 1, 1, kColor, kTargetUsage));
        if (ok) break;
        destroy(t.color); destroy(t.depth); destroy(t.resolve);
        if (msaa <= 1) {
            log_message("[vulkan] no memory for a " + std::to_string(w) + " x " + std::to_string(h) + " picture");
            g_failed = true;
            return false;
        }
        log_message("[vulkan] not enough memory for " + std::to_string(msaa) + "x anti-aliasing at " + std::to_string(w) + " x " + std::to_string(h) + ": off");
        t.msaa = msaa = g_msaa_max = 1;
    }
    g_stats.render_targets++;
    return true;
}

Img acquire(Target& t, int w, int h) {
    for (size_t i = 0; i < t.pool.size(); i++)
        if (t.pool[i].w == w && t.pool[i].h == h) { Img r = t.pool[i]; t.pool.erase(t.pool.begin() + long(i)); return r; }
    Img r;
    create_image(r, w, h, t.layers, 1, 1, kColor, kTargetUsage);
    g_stats.render_targets++;
    return r;
}
void give_back(Target& t, Img& i) {
    if (!i) return;
    t.pool.push_back(i);
    i = Img{};
    if (t.pool.size() > 24) { destroy(t.pool.front()); t.pool.erase(t.pool.begin()); }
}
void give_back(Target& t, Copy& c) { give_back(t, c.raw); give_back(t, c.conv); }

// The EFB's color as an image to read from (with MSAA: resolved). Ends the rendering.
Img& readable_color(Target& t, VkRect2D r) {
    end_pass();
    if (t.msaa <= 1) { use_sampled(t.color); return t.color; }
    const int x1 = std::min(r.offset.x + int(r.extent.width), t.color.w), y1 = std::min(r.offset.y + int(r.extent.height), t.color.h);
    r.offset.x = std::clamp(r.offset.x, 0, t.color.w - 1); r.offset.y = std::clamp(r.offset.y, 0, t.color.h - 1);
    use(t.color, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    use(t.resolve, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageResolve v{};
    v.srcSubresource = v.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, uint32_t(t.layers)};
    v.srcOffset = v.dstOffset = {r.offset.x, r.offset.y, 0};
    v.extent = {uint32_t(std::max(1, x1 - r.offset.x)), uint32_t(std::max(1, y1 - r.offset.y)), 1};
    vkCmdResolveImage(g_cmd, t.color.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.resolve.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &v);
    use_sampled(t.resolve);
    return t.resolve;
}

// ---------------------------------------------------------------- textures
void upload_image(Img& im, const std::vector<const void*>& levels) {
    use(im, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
    for (size_t k = 0; k < levels.size(); k++) {
        const int w = std::max(1, im.w >> k), h = std::max(1, im.h >> k);
        Up u = upload(size_t(w) * size_t(h) * 4, 16);
        memcpy(u.ptr, levels[k], size_t(w) * size_t(h) * 4);
        VkBufferImageCopy c{};
        c.bufferOffset = u.off;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(k), 0, 1};
        c.imageExtent = {uint32_t(w), uint32_t(h), 1};
        vkCmdCopyBufferToImage(g_cmd, u.buf, im.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    }
    use_sampled(im);
}

void upload_texture(const Texture* t) {
    if (!t || t->w <= 0 || t->h <= 0 || t->efb_copy >= 0 || t->rgba.size() < size_t(t->w) * size_t(t->h)) return;
    auto it = g_textures.find(t->id);
    if (it != g_textures.end()) { it->second.second = g_frames; return; }
    std::vector<const void*> levels{t->rgba.data()};
    for (size_t k = 0; k < t->mips.size() && (std::max(t->w, t->h) >> (k + 1)) > 0; k++) {
        if (t->mips[k].size() < size_t(std::max(1, t->w >> (k + 1))) * size_t(std::max(1, t->h >> (k + 1)))) break;
        levels.push_back(t->mips[k].data());
    }
    Img im;
    if (!create_image(im, t->w, t->h, 1, int(levels.size()), 1, kColor, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return;
    upload_image(im, levels);
    g_textures[t->id] = {im, g_frames};
    g_stats.uploads++;
}

VkImageView texture_for(Target& tg, const Texture* t) {
    if (!t || t->w == 0) return g_white.view;
    if (t->efb_copy < 0) {
        auto it = g_textures.find(t->id);
        return it == g_textures.end() ? g_white.view : it->second.first.view;
    }
    const uint64_t key = uint64_t(t->efb_copy) * 16 + t->tex_fmt;
    auto v = tg.views.find(key);
    if (v != tg.views.end()) { v->second.used = g_frames; return v->second.raw.view; }
    auto c = tg.copies.find(uint64_t(t->efb_copy));
    if (c == tg.copies.end()) return g_white.view;
    c->second.used = g_frames;
    if (c->second.conv && c->second.conv_fmt == int(t->tex_fmt)) return c->second.conv.view;
    if (t->copy_fmt == 6 && t->tex_fmt == 6) return c->second.raw.view;
    // Read in another format: encoded as the copy's, decoded as the texture's.
    end_pass();
    Img out = acquire(tg, c->second.raw.w, c->second.raw.h);
    use_color(out, true);
    const int32_t mode[4] = {t->copy_fmt, t->tex_fmt, t->intensity ? 1 : 0, 0};
    fixed_pass(kReinterpretFS, {{out.target, kColor}}, rect(0, 0, out.w, out.h), tg.layers == 2, false, mode, sizeof(mode), c->second.raw.view, VK_NULL_HANDLE);
    use_sampled(out);
    Copy n;
    n.raw = out; n.used = g_frames;
    tg.views[key] = n;
    g_stats.reinterpretations++;
    return out.view;
}

void evict() {
    for (auto it = g_textures.begin(); it != g_textures.end();)
        if (g_frames - it->second.second > 600) { destroy(it->second.first); it = g_textures.erase(it); } else ++it;
    for (Target* t : {&g_flat, &g_eyes, &g_scope})
        for (auto [m, age] : {std::make_pair(&t->views, uint64_t(3)), std::make_pair(&t->copies, uint64_t(6))})
            for (auto it = m->begin(); it != m->end();)
                if (g_frames - it->second.used > age) { give_back(*t, it->second); it = m->erase(it); } else ++it;
}

// ---------------------------------------------------------------- commands
struct ViewU { float vp0[4], vp1[4], efb[4]; int32_t flags[4]; float vr[2][16]; };
struct XfU { gx::GpuXf xf; int32_t lmask[4]; };
struct PixU { int32_t reg[16], konst[16], aref[4]; float fog[4]; int32_t fogc[4], indmtx[24]; float sts[32], texsz[16], su[16], zr[2], calpha, pad; };
static_assert(sizeof(ViewU) == 192 && sizeof(XfU) == 1488 && sizeof(PixU) == 544);

struct Place {                  // how a draw is placed in a VR view
    const float* view[2] = {};  // game view -> eye (3x4), per eye
    const float* tan[2] = {};
    bool far_away = false;
};

// Rows of the matrix that takes the game's clip x, y, w, 1 to the eye's clip position.
void eye_matrix(const GpuState& st, const float e[12], const float tan[4], bool far_away, float m[16]) {
    const double p0 = st.proj[0], p1 = st.proj[1], p2 = st.proj[2], p3 = st.proj[3], p4 = st.proj[4], p5 = st.proj[5];
    const double v[3][3] = {{1 / p0, 0, p1 / p0}, {0, 1 / p2, p3 / p2}, {0, 0, -1}};  // clip x, y, w -> view
    double ev[3][4];
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) ev[r][c] = e[r * 4] * v[0][c] + e[r * 4 + 1] * v[1][c] + e[r * 4 + 2] * v[2][c];
        ev[r][3] = far_away ? 0.0 : e[r * 4 + 3];
    }
    const double l = tan[0], ri = tan[1], u = tan[2], d = tan[3];
    const double sx = 2 / (ri - l), ox = (ri + l) / (ri - l), sy = 2 / (u - d), oy = (u + d) / (u - d);
    for (int c = 0; c < 4; c++) {
        m[c] = float(sx * ev[0][c] + ox * ev[2][c]);
        m[4 + c] = float(sy * ev[1][c] + oy * ev[2][c]);
        m[8 + c] = float(p4 * ev[2][c] + (c == 3 ? p5 : 0));
        m[12 + c] = float(-ev[2][c]);
    }
}

void run_draw(Target& t, size_t ci, const Place* place, bool panel) {
    const GpuFrame& f = *g_cur.f;
    const GpuCmd& cmd = f.cmds[ci];
    const GpuState& st = f.states[cmd.state];
    const DrawCfg& c = st.cfg;
    if (!cmd.idx_count) return;
    float zr[2];
    gx::plane_depths(st, zr);
    const float flat = g_cur.flat[ci];
    static std::string key;
    gx::program_key(key, c, int(cmd.ntex), cmd.zsnap && flat < 0, st.vcfg);
    PipeState ps{};
    const uint32_t bm = c.blend;
    ps.blend = (bm & 0x18) | ((bm & 1) ? (bm & 0xFE1) : (bm & 2) ? (bm & 0xF002) : 0);
    ps.dst_alpha = c.dst_has_alpha; ps.panel = panel; ps.stereo = t.layers == 2; ps.samples = uint8_t(t.msaa); ps.rate = t.use_rate;
    key.append(reinterpret_cast<const char*>(&ps), sizeof(ps));
    VkPipeline pipe = pipeline_for(key);
    if (!pipe) return;
    VkImageView tex[8];
    VkSampler smp[8];
    for (int m = 0; m < 8; m++) {   // (first: reading a copy in another format interrupts the rendering)
        bool used = false;
        for (int s = 0; s < c.stages; s++) used |= c.st[s].tex_enabled && c.st[s].texmap == m;
        for (int i = 0; i < c.nind; i++) used |= c.ind_map[i] == m;
        tex[m] = used ? texture_for(t, c.tex[m]) : g_white.view;
        const Texture* tx = c.tex[m];
        const bool aniso = used && g_set.aniso > 1 && tx && tx->efb_copy < 0 && !tx->mips.empty() && c.linear[m] && (c.min_filter[m] == 5 || c.min_filter[m] == 6);
        smp[m] = used ? sampler_for(c.min_filter[m], c.linear[m], std::min<uint32_t>(c.wrap_s[m], 2), std::min<uint32_t>(c.wrap_t[m], 2), aniso ? g_set.aniso : 1)
                      : sampler_for(0, false, 0, 0);
    }
    begin_pass(t);
    if (g_bound != pipe) { vkCmdBindPipeline(g_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe); g_bound = pipe; }
    bind_textures(tex, smp);
    // uniforms
    ViewU v{};
    v.vp0[0] = st.vp[0]; v.vp0[1] = st.vp[1]; v.vp0[2] = st.vp[2];
    v.vp1[0] = st.vp[3] - 342.f - c.xoff; v.vp1[1] = st.vp[4] - 342.f - c.yoff; v.vp1[2] = st.vp[5];
    v.efb[0] = float(EFB_W); v.efb[1] = float(EFB_H);
    if (place) {
        v.vp0[0] = 320; v.vp0[1] = -224; v.vp1[0] = 320; v.vp1[1] = 224;  // the eye's view fills the picture
        v.flags[0] = 1;
        for (int e = 0; e < t.layers; e++) eye_matrix(st, place->view[e], place->tan[e], place->far_away, v.vr[e]);
    }
    uniform(0, &v, sizeof(v));
    if (st.vcfg.mode == 1) {
        XfU x;
        x.xf = st.xf;
        for (int i = 0; i < 4; i++) x.lmask[i] = int32_t(st.vcfg.lp[i >> 1][i & 1] >> 8);
        uniform(1, &x, sizeof(x));
    }
    PixU p{};
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 4; k++) { p.reg[i * 4 + k] = c.tev_reg[i][k]; p.konst[i * 4 + k] = c.konst[i][k]; }
    p.aref[0] = int32_t(c.alpha_cmp & 0xFF); p.aref[1] = int32_t(c.alpha_cmp >> 8 & 0xFF);
    for (int s = 0; s < c.stages; s++) {
        const Texture* tx = c.tex[c.st[s].texmap & 7];
        const int tc = c.st[s].texcoord & 7;
        p.sts[s * 2] = c.su_s[tc] / (tx && tx->w ? float(tx->w) : 1.f);
        p.sts[s * 2 + 1] = c.su_t[tc] / (tx && tx->w ? float(tx->h) : 1.f);
    }
    if (c.const_alpha_en) p.calpha = float(c.const_alpha) / 255.f;
    if (c.nind)
        for (int m = 0; m < 3; m++) {
            const int16_t* x = c.ind_mtx[m];
            int32_t* o = p.indmtx + m * 8;
            o[0] = x[0]; o[1] = x[2]; o[2] = x[4]; o[3] = c.ind_shift[m];
            o[4] = x[1]; o[5] = x[3]; o[6] = x[5];
        }
    for (int m = 0; m < 8; m++) {
        const Texture* tx = c.tex[m];
        p.texsz[m * 2] = tx && tx->w ? float(tx->w) : 1.f;
        p.texsz[m * 2 + 1] = tx && tx->h ? float(tx->h) : 1.f;
        p.su[m * 2] = c.su_s[m]; p.su[m * 2 + 1] = c.su_t[m];
    }
    if (c.fog_sel >= 2) {
        p.fog[0] = c.fog_a; p.fog[1] = c.fog_c; p.fog[2] = float(c.fog_bmag); p.fog[3] = float(c.fog_bshift);
        for (int i = 0; i < 3; i++) p.fogc[i] = c.fog_color[i];
    }
    p.zr[0] = zr[0]; p.zr[1] = zr[1];
    uniform(2, &p, sizeof(p));
    bind_uniforms();
    // fixed state
    VkRect2D sc;
    if (place) sc = rect(0, 0, t.color.w, t.color.h);
    else {
        const int x0 = std::max(0, c.scissor_x0), y0 = std::max(0, c.scissor_y0);
        const int x1 = std::min(EFB_W - 1, c.scissor_x1), y1 = std::min(EFB_H - 1, c.scissor_y1);
        sc = x1 < x0 || y1 < y0 ? rect(0, 0, 0, 0) : rect(t.SX(x0), t.SY(y0), t.SX(x1 + 1) - t.SX(x0), t.SY(y1 + 1) - t.SY(y0));
    }
    const float vp[6] = {0, 0, float(t.SX(EFB_W)), float(t.SY(EFB_H)), flat >= 0 ? flat : 0.f, flat >= 0 ? flat : 1.f};
    const uint32_t cull = st.cull == 0 ? VK_CULL_MODE_NONE : st.cull == 1 ? VK_CULL_MODE_BACK_BIT : st.cull == 2 ? VK_CULL_MODE_FRONT_BIT : VK_CULL_MODE_FRONT_AND_BACK;
    set_dynamic(vp, sc, cull, c.z_enable, c.z_enable && c.z_update, c.z_func & 7);
    const VkDeviceSize off = cmd.vtx_off;
    vkCmdBindVertexBuffers(g_cmd, 0, 1, &g_cur.vtx.buf, &off);
    vkCmdDrawIndexed(g_cmd, cmd.idx_count, 1, cmd.idx_first, 0, 0);
    g_stats.draws++;
    g_stats.triangles += cmd.idx_count / 3;
}

void run_clear(Target& t, const GpuCmd& c) {
    const int x0 = std::clamp(t.SX(c.x), 0, t.color.w), y0 = std::clamp(t.SY(c.y), 0, t.color.h);
    const int x1 = std::clamp(t.SX(c.x + c.w), 0, t.color.w), y1 = std::clamp(t.SY(c.y + c.h), 0, t.color.h);
    if (x1 <= x0 || y1 <= y0 || !(c.cu || c.au || c.zu)) return;
    begin_pass(t);
    const VkRect2D r = rect(x0, y0, x1 - x0, y1 - y0);
    float col[4];
    for (int i = 0; i < 4; i++) col[i] = float(c.color >> (8 * i) & 255) / 255.f;
    VkClearAttachment a[2];
    uint32_t n = 0;
    if (c.cu && c.au) {
        a[n] = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {}};
        memcpy(a[n++].clearValue.color.float32, col, 16);
    }
    if (c.zu) { a[n] = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, {}}; a[n++].clearValue.depthStencil = {float(double(c.z) / 16777215.0), 0}; }
    VkClearRect cr{r, 0, 1};
    if (n) vkCmdClearAttachments(g_cmd, n, a, 1, &cr);
    if (c.cu != c.au) {  // only the colors, or only alpha
        FixedKey k;
        k.depth = 1; k.stereo = t.layers == 2; k.samples = t.msaa; k.rate = t.use_rate;
        k.mask = c.cu ? 7 : 8;
        fixed_draw(fixed_pipeline(k, kFullVS, kColorFS), col, 16, VK_NULL_HANDLE, VK_NULL_HANDLE, r);
    }
}

void run_copy_tex(Target& t, const GpuCmd& c) {
    // (see gx_gpu.cpp, run_copy_tex)
    const bool comp = c.base_copy_id != 0, stereo = t.layers == 2;
    const int w = std::max(1, t.SX(std::max(1, comp ? c.base_w : c.out_w))), h = std::max(1, t.SY(std::max(1, comp ? c.base_h : c.out_h)));
    const int xoff = comp ? t.SX(c.dst_col) : 0, yoff = comp ? t.SY(c.dst_row) : 0;
    const int bw = comp ? std::min(w - xoff, std::max(1, t.SX(c.dst_col + std::max(1, c.out_w)) - xoff)) : w;
    const int bh = comp ? std::min(h - yoff, std::max(1, t.SY(c.dst_row + std::max(1, c.out_h)) - yoff)) : h;
    const int sx = t.SX(c.x), sy = t.SY(c.y);
    Img& src = readable_color(t, rect(sx, sy, c.half ? 2 * bw + 2 : bw, c.half ? 2 * bh + 2 : bh));
    Copy out;
    out.used = g_frames;
    out.raw = acquire(t, w, h);
    struct { int32_t rect[4], mode[4]; } u = {{sx - (c.half ? 2 * xoff : xoff), sy - (c.half ? 2 * yoff : yoff), c.half ? 1 : 0, 0}, {}};
    if (comp) {
        const VkImageSubresourceRange all{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, uint32_t(t.layers)};
        VkClearColorValue zero{};
        use(out.raw, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
        vkCmdClearColorImage(g_cmd, out.raw.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &all);
        auto b = t.copies.find(c.base_copy_id);
        if (b != t.copies.end()) {
            Img& bi = b->second.raw;
            use(out.raw, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            use(bi, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkImageCopy r{};
            r.srcSubresource = r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, uint32_t(t.layers)};
            r.extent = {uint32_t(std::min(w, bi.w)), uint32_t(std::min(h, bi.h)), 1};
            vkCmdCopyImage(g_cmd, bi.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out.raw.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
            use_sampled(bi);
        }
    }
    const int nat = c.copy_fmt_known ? gx::natural_tex_fmt(c.copy_fmt) : -1;
    VkSampler smp = sampler_for(4, true, 0, 0);
    use_color(out.raw, !comp);
    if (!comp && !c.half && nat >= 0 && !(c.copy_fmt == 6 && nat == 6)) {
        out.conv = acquire(t, w, h);
        out.conv_fmt = nat;
        use_color(out.conv, true);
        u.mode[0] = c.copy_fmt; u.mode[1] = nat; u.mode[2] = c.intensity;
        fixed_pass(kCopyBothFS, {{out.raw.target, kColor}, {out.conv.target, kColor}}, rect(0, 0, w, h), stereo, false, &u, sizeof(u), src.view, smp);
        use_sampled(out.conv);
    } else fixed_pass(kCopyFS, {{out.raw.target, kColor}}, rect(xoff, yoff, bw, bh), stereo, comp, &u, 16, src.view, smp);
    use_sampled(out.raw);
    auto old = t.copies.find(c.copy_id);
    if (old != t.copies.end()) { give_back(t, old->second); t.copies.erase(old); }
    for (uint64_t k = 0; k < 16; k++) {  // (a frame drawn again makes the same copies again)
        auto vi = t.views.find(c.copy_id * 16 + k);
        if (vi != t.views.end()) { give_back(t, vi->second); t.views.erase(vi); }
    }
    t.copies[c.copy_id] = out;
    g_stats.tex_copies++;
}

void make_mips(Img& i) {
    if (i.mips <= 1) return;
    auto level = [&](int m, VkImageLayout from, VkImageLayout to, VkAccessFlags2 sa, VkAccessFlags2 da, VkPipelineStageFlags2 ss, VkPipelineStageFlags2 ds) {
        VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, ss, sa, ds, da, from, to, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                                i.img, {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 1, 0, 1}};
        VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        d.imageMemoryBarrierCount = 1; d.pImageMemoryBarriers = &b;
        vkCmdPipelineBarrier2(g_cmd, &d);
    };
    use(i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    for (int m = 1; m <= i.mips; m++) {
        level(m - 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
              VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT);
        if (m == i.mips) break;
        VkImageBlit b{};
        b.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m - 1), 0, 1}; b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(m), 0, 1};
        b.srcOffsets[1] = {std::max(1, i.w >> (m - 1)), std::max(1, i.h >> (m - 1)), 1}; b.dstOffsets[1] = {std::max(1, i.w >> m), std::max(1, i.h >> m), 1};
        vkCmdBlitImage(g_cmd, i.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, i.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b, VK_FILTER_LINEAR);
    }
    i.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL; i.stage = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT; i.access = VK_ACCESS_2_TRANSFER_WRITE_BIT;
}

constexpr int kFillW = 64, kFillH = 48;

struct ShowU { float size[4], rcp[4]; int32_t mode[4]; float uv[4]; };

void run_copy_xfb(Target& t, const GpuCmd& c) {
    const int w = t.SX(c.x + c.w) - t.SX(c.x), h = std::min(t.SY(c.y + c.h), t.color.h) - t.SY(c.y);
    const int mips = 1 + int(std::floor(std::log2(double(std::max(1, std::max(w, h))))));
    if (!g_out || g_out.w != w || g_out.h != h) {
        destroy(g_out);
        create_image(g_out, w, h, 1, mips, 1, kColor, kTargetUsage, true);
    }
    Img& src = readable_color(t, rect(t.SX(c.x), t.SY(c.y), w, h));
    use_color(g_out, true);
    ShowU u{};
    u.size[0] = float(w); u.size[1] = float(h);
    u.rcp[0] = 1.f / float(src.w); u.rcp[1] = 1.f / float(src.h);
    u.mode[2] = g_set.fxaa;
    u.uv[0] = float(t.SX(c.x)) * u.rcp[0]; u.uv[1] = float(t.SY(c.y)) * u.rcp[1];
    u.uv[2] = float(t.SX(c.x) + w) * u.rcp[0]; u.uv[3] = float(t.SY(c.y) + h) * u.rcp[1];
    fixed_pass(kShowFS, {{g_out.target, kColor}}, rect(0, 0, w, h), false, false, &u, sizeof(u), src.view, sampler_for(g_set.fxaa ? 4 : 0, g_set.fxaa, 0, 0));
    make_mips(g_out);
    use_sampled(g_out);
    g_fill_valid = false;
    if (g_set.side_fill && t.wide <= 1.001f) {
        if (!g_fill) create_image(g_fill, kFillW, kFillH, 1, 1, 1, kColor, kTargetUsage, true);
        use_color(g_fill, true);
        const float p[4] = {1.f / kFillW, 1.f / kFillH, std::log2(std::max(1.f, float(w) / kFillW)), 0};
        // (the fill shader reads an array view; the output's is 2D for the window: its level-0 view can't be used either)
        Img& tmp = g_fill_src;
        const int lw = std::max(1, w >> int(p[2])), lh = std::max(1, h >> int(p[2]));
        if (tmp.w != lw || tmp.h != lh) { destroy(tmp); create_image(tmp, lw, lh, 1, 1, 1, kColor, kTargetUsage); }
        use(g_out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        use(tmp, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
        VkImageCopy r{};
        r.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, uint32_t(std::min(int(p[2]), g_out.mips - 1)), 0, 1}; r.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        r.extent = {uint32_t(lw), uint32_t(lh), 1};
        vkCmdCopyImage(g_cmd, g_out.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tmp.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
        use_sampled(tmp);
        use_sampled(g_out);
        const float q[4] = {p[0], p[1], 0, 0};
        fixed_pass(kFillFS, {{g_fill.target, kColor}}, rect(0, 0, kFillW, kFillH), false, false, q, sizeof(q), tmp.view, sampler_for(4, true, 0, 0));
        use_sampled(g_fill);
        g_fill_valid = true;
    }
    g_out_w = w; g_out_h = h;
    g_out_wide = t.wide;
    g_out_seq++;
}

// ---------------------------------------------------------------- what each draw is
void classify(Current& cur) {
    GpuFrame& f = *cur.f;
    std::vector<GpuCmd> cmds;
    cmds.reserve(f.cmds.size() + 4);
    cur.kind.clear();
    bool scene = false;
    memset(cur.cabin, 0, sizeof(cur.cabin));
    auto clip = [&](const GpuCmd& c, uint32_t v, float p[4]) { memcpy(p, f.vtx.data() + c.vtx_off + size_t(v) * c.stride, 16); };
    for (GpuCmd& c : f.cmds) {
        Kind k = Kind::PASS;
        if (c.type == GpuCmd::DRAW && f.vr.valid) {
            const GpuState& st = f.states[c.state];
            const DrawCfg& d = st.cfg;
            const bool whole = std::fabs(st.vp[0]) > 300 && std::fabs(st.vp[1]) > 200;  // (smaller: a part drawn to be copied)
            if (st.ortho && whole) {
                float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f;
                for (uint32_t i = 0; i < c.vcount; i++) {
                    float p[4];
                    clip(c, i, p);
                    const float x = (p[0] * st.vp[0] + st.vp[3] - 342.f - d.xoff - 320.f) / 320.f, y = -(p[1] * st.vp[1] + st.vp[4] - 342.f - d.yoff - 224.f) / 224.f;
                    x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y);
                }
                bool copy = false, tex = false;
                for (int s = 0; s < d.stages; s++)
                    if (d.st[s].tex_enabled && d.tex[d.st[s].texmap & 7]) { tex = true; copy |= d.tex[d.st[s].texmap & 7]->efb_copy >= 0; }
                const bool full = x1 - x0 > 1.9f && y1 - y0 > 1.8f;
                if (copy || (full && !tex)) k = Kind::PASS;
                else if (full || x0 < -1.05f || x1 > 1.05f) k = Kind::VISOR;
                else if (x1 - x0 < 0.4f && y1 - y0 < 0.4f && std::fabs(x0 + x1) < 0.04f && std::fabs(y0 + y1) < 0.06f) k = Kind::CROSSHAIR;
                else k = Kind::HUD;
            } else if (!st.ortho && whole && st.vp[5] < 8388608.f) {
                k = f.vr.vehicle ? Kind::COCKPIT : Kind::GUN_MAIN;
                if (k == Kind::COCKPIT && cur.cabin[2] == 0) { cur.cabin[0] = st.proj[4]; cur.cabin[1] = st.proj[5]; cur.cabin[2] = st.vp[2]; cur.cabin[3] = st.vp[5]; }
                if (k == Kind::GUN_MAIN && cur.gun[2] == 0) { cur.gun[0] = st.proj[4]; cur.gun[1] = st.proj[5]; cur.gun[2] = st.vp[2]; cur.gun[3] = st.vp[5]; }
                if (k == Kind::GUN_MAIN && f.vr.dual && c.idx_count >= 3) {  // both guns can share a draw: the second one is on the left
                    uint32_t* ix = f.idx.data() + c.idx_first;
                    std::vector<uint32_t> left, right;
                    for (uint32_t i = 0; i + 2 < c.idx_count; i += 3) {
                        float x = 0;
                        for (int j = 0; j < 3; j++) { float p[4]; clip(c, ix[i + uint32_t(j)], p); x += p[0] + st.proj[1] * p[3]; }
                        auto& to = x < 0 ? left : right;
                        to.insert(to.end(), ix + i, ix + i + 3);
                    }
                    std::copy(right.begin(), right.end(), ix);
                    std::copy(left.begin(), left.end(), ix + right.size());
                    if (!left.empty()) {
                        GpuCmd l = c;
                        l.idx_first = c.idx_first + uint32_t(right.size());
                        l.idx_count = uint32_t(left.size());
                        cmds.push_back(l);
                        cur.kind.push_back(Kind::GUN_OTHER);
                        c.idx_count = uint32_t(right.size());
                        if (right.empty()) continue;
                    }
                }
            } else if (!st.ortho && whole) {
                k = Kind::WORLD;
                float zr[2];
                gx::plane_depths(st, zr);
                if (c.zsnap && gx::flat_plane_depth(f, c, st, zr) == double(zr[1])) k = Kind::SKY;
                if (!scene && std::fabs(st.vp[2]) > 1.f) {
                    scene = true;
                    cur.depth[0] = st.proj[4]; cur.depth[1] = st.proj[5]; cur.depth[2] = st.vp[2]; cur.depth[3] = st.vp[5];
                }
            }
        }
        cmds.push_back(c);
        cur.kind.push_back(k);
    }
    f.cmds.swap(cmds);
}

void bind_frame() {
    vkCmdBindIndexBuffer(g_cmd, g_cur.idx.buf, 0, VK_INDEX_TYPE_UINT32);
}

void compose(const float a[12], const float b[12], float out[12]) {  // b first, then a
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++)
            out[r * 4 + c] = a[r * 4] * b[c] + a[r * 4 + 1] * b[4 + c] + a[r * 4 + 2] * b[8 + c] + (c == 3 ? a[r * 4 + 3] : 0);
}

// The game's commands for a VR view, up to the finished picture.
struct ViewDraw { Place world, cockpit, sky, gun[2]; bool weapon = false; int main_hand = 1; };
void draw_view(Target& t, const ViewDraw& v) {
    begin_pass(t, true);
    const GpuFrame& f = *g_cur.f;
    for (size_t i = 0; i < f.cmds.size(); i++) {
        const GpuCmd& c = f.cmds[i];
        if (c.type == GpuCmd::COPY_XFB) break;
        if (c.type == GpuCmd::CLEAR) { run_clear(t, c); continue; }
        if (c.type == GpuCmd::COPY_TEX) { run_copy_tex(t, c); continue; }
        switch (g_cur.kind[i]) {
        case Kind::WORLD: run_draw(t, i, &v.world, false); break;
        case Kind::COCKPIT: run_draw(t, i, &v.cockpit, false); break;
        case Kind::SKY: run_draw(t, i, &v.sky, false); break;
        case Kind::GUN_MAIN: case Kind::GUN_OTHER:
            if (v.weapon) run_draw(t, i, &v.gun[g_cur.kind[i] == Kind::GUN_MAIN ? v.main_hand : 1 - v.main_hand], false);
            break;
        case Kind::PASS: run_draw(t, i, nullptr, false); break;
        default: break;
        }
    }
}

// Shading rates: full around the point looked at, then 2x2 and 4x4 pixels per shader run.
void update_rates(Target& t, const VkrEyes& e) {
    t.use_rate = e.foveate && g_fsr_tiles;
    if (!t.use_rate) return;
    const int w = (t.color.w + g_tile_w - 1) / g_tile_w, h = (t.color.h + g_tile_h - 1) / g_tile_h, layers = g_rate_layers;
    const float su = float(g_tile_w) / float(t.color.w), sv = float(g_tile_h) / float(t.color.h);
    if (!t.rate || t.rate.w != w || t.rate.h != h) {
        destroy(t.rate);
        if (!create_image(t.rate, w, h, layers, 1, 1, VK_FORMAT_R8_UINT, VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR)) {
            t.use_rate = g_fsr_tiles = false;
            return;
        }
    }
    const size_t row = size_t(w + 3) & ~size_t(3);
    Up u = upload(row * size_t(h) * size_t(layers), 16);
    for (int l = 0; l < layers; l++)
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                float r = 1e9f;
                for (int v = l; v < 2; v += layers) {  // (one image for both eyes: as fine as either needs)
                    const float tx = e.tan[v][0] + (e.tan[v][1] - e.tan[v][0]) * (float(x) + 0.5f) * su;
                    const float ty = e.tan[v][2] + (e.tan[v][3] - e.tan[v][2]) * (float(y) + 0.5f) * sv;
                    r = std::min(r, std::hypot(tx - e.gaze[v][0], ty - e.gaze[v][1]));
                }
                u.ptr[(size_t(l) * size_t(h) + size_t(y)) * row + size_t(x)] = r < e.inner ? 0 : r < e.outer ? 5 : 10;
            }
    use(t.rate, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
    VkBufferImageCopy c{};
    c.bufferOffset = u.off; c.bufferRowLength = uint32_t(row); c.bufferImageHeight = uint32_t(h);
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, uint32_t(layers)};
    c.imageExtent = {uint32_t(w), uint32_t(h), 1};
    vkCmdCopyBufferToImage(g_cmd, u.buf, t.rate.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    use(t.rate, VK_IMAGE_LAYOUT_FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR, VK_PIPELINE_STAGE_2_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR,
        VK_ACCESS_2_FRAGMENT_SHADING_RATE_ATTACHMENT_READ_BIT_KHR);
}

void show(Img& src, VkImageView dst, VkFormat fmt, int w, int h, bool stereo, int mode) {
    const bool srgb = fmt == VK_FORMAT_R8G8B8A8_SRGB || fmt == VK_FORMAT_B8G8R8A8_SRGB;
    ShowU u{};
    u.size[0] = float(w); u.size[1] = float(h);
    u.rcp[0] = 1.f / float(src.w); u.rcp[1] = 1.f / float(src.h);
    u.mode[0] = srgb; u.mode[1] = mode;
    u.uv[2] = u.uv[3] = 1;
    fixed_pass(kShowFS, {{dst, fmt}}, rect(0, 0, w, h), stereo, false, &u, sizeof(u), src.view, sampler_for(4, true, 0, 0));
}

} // namespace

// ==================================================================== interface

bool vkr_init(const VkrInit& init, std::string& err) {
    if (g_ready) return true;
    if (!core_init(init, err)) { core_shutdown(); return false; }
    VkPhysicalDeviceFragmentShadingRatePropertiesKHR fp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_PROPERTIES_KHR};
    VkPhysicalDeviceDriverProperties dp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
    if (g_ctx.shading_rate) dp.pNext = &fp;
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &dp};
    vkGetPhysicalDeviceProperties2(g_ctx.physical, &p2);
    if (g_ctx.shading_rate) {
        // 16 pixels where the driver has them (NVIDIA always, AMD has 8).
        const VkExtent2D lo = fp.minFragmentShadingRateAttachmentTexelSize, hi = fp.maxFragmentShadingRateAttachmentTexelSize;
        g_tile_w = int(std::max(lo.width, std::min(16u, hi.width))); g_tile_h = int(std::max(lo.height, std::min(16u, hi.height)));
        g_rate_layers = fp.layeredShadingRateAttachments ? 2 : 1;
        g_fsr_tiles = lo.width > 0 && lo.height > 0 && g_tile_w > 0 && g_tile_h > 0;
        g_ctx.shading_rate = g_fsr_tiles;
    } else g_fsr_tiles = false;
    char line[256];
    snprintf(line, sizeof(line), "%s | Vulkan %u.%u, %s %s", p2.properties.deviceName, VK_API_VERSION_MAJOR(p2.properties.apiVersion),
             VK_API_VERSION_MINOR(p2.properties.apiVersion), dp.driverName, dp.driverInfo);
    g_info = line;
    const VkSampleCountFlags sc = g_limits.framebufferColorSampleCounts & g_limits.framebufferDepthSampleCounts & g_limits.sampledImageDepthSampleCounts;
    g_msaa_max = sc & 8 ? 8 : sc & 4 ? 4 : sc & 2 ? 2 : 1;
    g_stats = {};
    shaders_init(init.cache_dir, init.sync_pipelines);
    g_ready = true;
    g_failed = false;
    if (vkr_begin()) {
        const uint32_t white = 0xFFFFFFFFu;
        create_image(g_white, 1, 1, 1, 1, 1, kColor, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        upload_image(g_white, {&white});
        vkr_end();
    }
    log_message("[vulkan] renderer: " + g_info + (g_fsr_tiles ? ", foveated shading " + std::to_string(g_tile_w) + "x" + std::to_string(g_tile_h) + (g_rate_layers == 1 ? " (both eyes alike)" : "") : ""));
    return true;
}

void vkr_shutdown() {
    g_eyes_view = g_hud_view = VK_NULL_HANDLE;
    if (!g_ready) return;
    vkDeviceWaitIdle(g_ctx.device);
    shaders_shutdown();
    for (Target* t : {&g_flat, &g_eyes, &g_hud, &g_scope}) { drop_target(*t); *t = Target{}; }
    g_scope_view = VK_NULL_HANDLE;
    for (auto& [k, t] : g_textures) destroy(t.first);
    g_textures.clear();
    for (Img* i : {&g_white, &g_out, &g_fill, &g_fill_src}) destroy(*i);
    for (Img& i : g_made) destroy(i);
    g_made.clear();
    for (auto& [k, s] : g_samplers) vkDestroySampler(g_ctx.device, s, nullptr);
    g_samplers.clear();
    for (Current* c : {&g_cur, &g_kept}) { destroy(c->vtx); destroy(c->idx); *c = Current{}; }
    destroy(g_mesh_vtx); destroy(g_mesh_idx);
    core_shutdown();
    g_ready = false;
}

bool vkr_ready() { return g_ready; }
const VkrContext& vkr_context() { return g_ctx; }
void vkr_set(const VkrSettings& s) {
    g_set = s;
    g_set.msaa = std::clamp(s.msaa, 1, g_msaa_max);
    g_set.aniso = std::clamp(s.aniso, 1, vkr_max_aniso());
}
int vkr_max_msaa() { return g_msaa_max; }
int vkr_max_aniso() { return std::max(1, int(g_limits.maxSamplerAnisotropy)); }

bool vkr_begin() {
    if (!g_ready || g_failed || !core_begin()) return false;
    g_in = nullptr;
    forget_bindings();
    return true;
}
VkCommandBuffer vkr_cmd() { end_pass(); return g_cmd; }
void vkr_end(VkSemaphore wait, VkSemaphore signal) { end_pass(); core_end(wait, signal); }
void vkr_wait_idle() { if (g_ready) vkDeviceWaitIdle(g_ctx.device); }

void vkr_set_frame(std::unique_ptr<GpuFrame> f) {
    if (!f || !g_cmd) return;
    auto t0 = std::chrono::steady_clock::now();
    end_pass();
    g_frames++;
    if (g_keep && g_cur.f && g_cur.f->vr.valid && !f->vr.valid) std::swap(g_cur, g_kept);
    if (g_cur.f) gx::gpu_recycle_frame(std::move(g_cur.f));
    destroy(g_cur.vtx); destroy(g_cur.idx);
    g_cur.f = std::move(f);
    classify(g_cur);
    GpuFrame& fr = *g_cur.f;
    g_cur.flat.assign(fr.cmds.size(), -1.f);
    for (size_t i = 0; i < fr.cmds.size(); i++) {
        const GpuCmd& c = fr.cmds[i];
        if (c.type != GpuCmd::DRAW || !c.zsnap) continue;
        float zr[2];
        gx::plane_depths(fr.states[c.state], zr);
        g_cur.flat[i] = float(gx::flat_plane_depth(fr, c, fr.states[c.state], zr));
    }
    create_buffer(g_cur.vtx, std::max<size_t>(16, fr.vtx.size()), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT);
    create_buffer(g_cur.idx, std::max<size_t>(16, fr.idx.size() * 4), VK_BUFFER_USAGE_INDEX_BUFFER_BIT);
    if (g_cur.vtx.mem.map && !fr.vtx.empty()) memcpy(g_cur.vtx.mem.map, fr.vtx.data(), fr.vtx.size());
    if (g_cur.idx.mem.map && !fr.idx.empty()) memcpy(g_cur.idx.mem.map, fr.idx.data(), fr.idx.size() * 4);
    for (auto& t : fr.textures) upload_texture(t.get());
    if (g_kept.f) for (auto& t : g_kept.f->textures) upload_texture(t.get());  // (still in use)
    evict();
    g_stats.frames++;
    g_stats.frame_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (g_frames % 1800 == 600) { int d, n, c; shaders_progress(d, n, c); if (d == n) shaders_save(); }
}
bool vkr_next_frame() {
    if (!g_cmd) return false;
    auto f = gx::gpu_take_frame();
    if (!f) return false;
    vkr_set_frame(std::move(f));
    return true;
}
int vkr_frames_queued() { return int(gx::gpu_frames_queued()); }
bool vkr_wait_frame(int timeout_ms) { return gx::gpu_wait_frame(timeout_ms); }
bool vkr_has_frame() { return g_cur.f != nullptr; }
const VrFrameTag& vkr_frame_tag() {
    static const VrFrameTag none{};
    return g_cur.f ? g_cur.f->vr : none;
}

void vkr_keep_frame(bool on) {
    g_keep = on;
    if (on || !g_kept.f) return;
    gx::gpu_recycle_frame(std::move(g_kept.f));
    destroy(g_kept.vtx); destroy(g_kept.idx);
}
bool vkr_has_kept_frame() { return g_kept.f != nullptr; }

void vkr_draw_flat() {
    if (!g_cur.f || !g_cmd) return;
    auto t0 = std::chrono::steady_clock::now();
    const GpuFrame& f = *g_cur.f;
    if (setup_target(g_flat, g_set.sx, g_set.sy, f.wide, EFB_H, 1, g_set.msaa)) begin_pass(g_flat, true);
    if (g_failed) return;
    bind_frame();
    for (size_t i = 0; i < f.cmds.size(); i++) {
        const GpuCmd& c = f.cmds[i];
        switch (c.type) {
        case GpuCmd::DRAW: run_draw(g_flat, i, nullptr, false); break;
        case GpuCmd::CLEAR: run_clear(g_flat, c); break;
        case GpuCmd::COPY_TEX: run_copy_tex(g_flat, c); break;
        case GpuCmd::COPY_XFB: run_copy_xfb(g_flat, c); break;
        }
    }
    end_pass();
    g_stats.frame_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

VkrOutput vkr_flat_output() { return {g_out.view, g_out_w, g_out_h, g_out_seq, g_out_wide, g_fill_valid ? g_fill.view : VK_NULL_HANDLE}; }
VkSampler vkr_linear_sampler() { return sampler_for(g_set.smooth ? 6 : 4, true, 0, 0); }

void vkr_draw_eyes(const VkrEyes& e) {
    struct Swap {  // the kept frame takes the current one's place
        bool on;
        Swap(bool k) : on(k) { if (on) { std::swap(g_cur, g_kept); forget_bindings(); } }
        ~Swap() { if (on) { std::swap(g_cur, g_kept); forget_bindings(); } }
    } swapped(e.kept);
    if (!g_cur.f || !g_cur.f->vr.valid || !g_cmd || e.w <= 0 || e.h <= 0) return;
    end_pass();
    Target& t = g_eyes;
    setup_target(t, e.w / double(EFB_W), e.h / 448.0, 1, 448, 2, e.msaa);
    if (g_failed) return;
    update_rates(t, e);
    ViewDraw v;
    float scene[2][12], cockpit[2][12], gun[2][2][12];
    for (int k = 0; k < 2; k++) {
        compose(e.eye[k], e.scene, scene[k]);
        v.world.view[k] = v.sky.view[k] = scene[k];
        compose(e.eye[k], e.cockpit, cockpit[k]);
        v.cockpit.view[k] = cockpit[k];
        v.world.tan[k] = v.sky.tan[k] = v.cockpit.tan[k] = e.tan[k];
        for (int h = 0; h < 2; h++) {
            compose(e.eye[k], e.gun[h], gun[h][k]);
            v.gun[h].view[k] = gun[h][k];
            v.gun[h].tan[k] = e.tan[k];
        }
    }
    v.sky.far_away = true;
    v.weapon = e.weapon;
    v.main_hand = e.main_hand;
    bind_frame();
    draw_view(t, v);
    draw_meshes(t, e);
    draw_lens(t, e);
    // over the scene: aim lasers, then the weapon wheel and the like
    auto to_eye = [&](int k, const float p[3], float w, float o[4]) {
        for (int r = 0; r < 3; r++) o[r] = e.eye[k][r * 4] * p[0] + e.eye[k][r * 4 + 1] * p[1] + e.eye[k][r * 4 + 2] * p[2] + e.eye[k][r * 4 + 3] * w;
    };
    const bool dots = (e.laser[0].on || e.laser[1].on) && g_cur.depth[2] != 0;
    if (dots || e.nquads) {
        end_pass();
        if (dots) use_sampled(t.depth);
        begin_pass(t, false, true);
        FixedKey k;
        k.stereo = 1; k.samples = t.msaa; k.blend = 1; k.mask = 7;
        const VkRect2D all = rect(0, 0, e.w, e.h);
        if (dots) {
            struct { float view[2][4], z[4], size[4], pos[4][4], dir[4][4], color[4]; } u{};
            memcpy(u.view, e.tan, sizeof(u.view));
            memcpy(u.z, g_cur.depth, 16);
            u.size[0] = float(e.w); u.size[1] = float(e.h); u.size[2] = e.laser_size; u.size[3] = e.laser_width;
            memcpy(u.color, e.laser_color, 16);
            for (int eye = 0; eye < 2; eye++)
                for (int i = 0; i < 2; i++) {
                    to_eye(eye, e.laser[i].pos, 1, u.pos[eye * 2 + i]);
                    to_eye(eye, e.laser[i].dir, 0, u.dir[eye * 2 + i]);
                    u.pos[eye * 2 + i][3] = !e.laser[i].on ? 0.f : e.laser[i].hit ? 2.f : 1.f;
                    u.dir[eye * 2 + i][3] = e.laser[i].length;
                }
            fixed_draw(fixed_pipeline(k, kFullVS, t.msaa > 1 ? kLaserMsFS : kLaserFS), &u, sizeof(u), t.depth.view, VK_NULL_HANDLE, all);
        }
        for (int i = 0; i < e.nquads; i++) {
            const VkrQuad& q = e.quads[i];
            struct { float view[2][4], eye[6][4], center[4], right[4], up[4], uv[4], color[4], shape[4]; } u{};
            memcpy(u.view, e.tan, sizeof(u.view));
            memcpy(u.eye, e.eye, sizeof(u.eye));
            memcpy(u.center, q.center, 12); memcpy(u.right, q.right, 12); memcpy(u.up, q.up, 12);
            memcpy(u.uv, q.uv, 16); memcpy(u.color, q.color, 16);
            u.shape[0] = q.round; u.shape[1] = q.arc; u.shape[2] = q.tex ? 1.f : 0.f; u.shape[3] = q.premultiplied;
            fixed_draw(fixed_pipeline(k, kQuadVS, kQuadFS), &u, sizeof(u), q.tex, sampler_for(4, true, 0, 0), all, 6);
        }
    }
    Img& src = readable_color(t, rect(0, 0, e.w, e.h));
    show(src, e.dst_view, e.dst_format, e.w, e.h, true, 0);
    g_eyes_view = src.view; g_eyes_w = e.w; g_eyes_h = e.h;
}

void vkr_draw_panel(const VkrPanel& p) {
    if (!g_cur.f || !g_cur.f->vr.valid || !g_cmd || p.w <= 0 || p.h <= 0) return;
    end_pass();
    Target& t = p.scope ? g_scope : g_hud;
    setup_target(t, p.w / double(EFB_W), p.h / 448.0, 1, 448, 1, p.scope ? g_set.msaa : 1);
    if (g_failed) return;
    bind_frame();
    if (p.scope) {
        ViewDraw v;
        v.world.view[0] = v.sky.view[0] = v.cockpit.view[0] = p.view;
        v.world.tan[0] = v.sky.tan[0] = v.cockpit.tan[0] = p.tan;
        v.sky.far_away = true;
        draw_view(t, v);
    } else {
        begin_pass(t, true);
        const GpuFrame& f = *g_cur.f;
        for (size_t i = 0; i < f.cmds.size() && f.cmds[i].type != GpuCmd::COPY_XFB; i++) {
            const Kind k = g_cur.kind[i];
            if (f.cmds[i].type == GpuCmd::DRAW && (k == Kind::HUD || (k == Kind::CROSSHAIR && p.crosshair) || (k == Kind::VISOR && p.visor)))
                run_draw(t, i, nullptr, true);
        }
    }
    Img& src = readable_color(t, rect(0, 0, p.w, p.h));
    if (p.dst_view) show(src, p.dst_view, p.dst_format, p.w, p.h, false, p.scope ? 0 : 1);
    if (p.scope) { g_scope_view = src.view; return; }
    g_hud_view = src.view;
    for (const float* k : {p.skip[0], p.skip[1]}) {
        const float none[4] = {};
        const int x0 = int(k[0] * float(p.w)), y0 = int(k[1] * float(p.h)), x1 = int(k[2] * float(p.w)), y1 = int(k[3] * float(p.h));
        if (x1 > x0 && y1 > y0) fixed_pass(kColorFS, {{p.dst_view, p.dst_format}}, rect(x0, y0, x1 - x0, y1 - y0), false, true, none, 16, VK_NULL_HANDLE, VK_NULL_HANDLE);
    }
}
VkImageView vkr_hud_view() { return g_hud_view; }

bool vkr_has_crosshair() {
    return g_cur.f && std::find(g_cur.kind.begin(), g_cur.kind.end(), Kind::CROSSHAIR) != g_cur.kind.end();
}

float vkr_trace(const float pos[3], const float dir[3], float max) {
    if (!g_cur.f) return max;
    const GpuFrame& f = *g_cur.f;
    static std::vector<float> at;  // per vertex: position across the ray (2) and along it
    for (size_t n = 0; n < f.cmds.size(); n++) {
        const GpuCmd& c = f.cmds[n];
        if (c.type != GpuCmd::DRAW || g_cur.kind[n] != Kind::WORLD) continue;
        const GpuState& st = f.states[c.state];
        const float* p = st.proj;
        if (!st.cfg.z_enable || !st.cfg.z_update || p[0] == 0 || p[2] == 0) continue;  // (see-through: glass, smoke, light)
        // Vertices are in clip space: back to view space (x = (cx - p1 z) / p0, y = (cy - p3 z) / p2, z = -w), then
        // into axes across and along the ray.
        const float ux = std::fabs(dir[1]) < .9f ? -dir[2] : 0, uy = std::fabs(dir[1]) < .9f ? 0 : dir[2], uz = std::fabs(dir[1]) < .9f ? dir[0] : -dir[1];
        const float ul = 1 / std::sqrt(ux * ux + uy * uy + uz * uz), u[3] = {ux * ul, uy * ul, uz * ul};
        const float v[3] = {dir[1] * u[2] - dir[2] * u[1], dir[2] * u[0] - dir[0] * u[2], dir[0] * u[1] - dir[1] * u[0]};
        float m[3][4];
        for (int k = 0; k < 3; k++) {
            const float* a = k == 0 ? u : k == 1 ? v : dir;
            m[k][0] = a[0] / p[0]; m[k][1] = a[1] / p[2];
            m[k][2] = a[0] * p[1] / p[0] + a[1] * p[3] / p[2] - a[2];
            m[k][3] = -(a[0] * pos[0] + a[1] * pos[1] + a[2] * pos[2]);
        }
        at.resize(size_t(c.vcount) * 3);
        const uint8_t* src = f.vtx.data() + c.vtx_off;
        float x0 = 1e30f, x1 = -1e30f, y0 = 1e30f, y1 = -1e30f, z0 = 1e30f, z1 = -1e30f;
        for (uint32_t i = 0; i < c.vcount; i++, src += c.stride) {
            float q[4];
            memcpy(q, src, 16);
            float* o = &at[size_t(i) * 3];
            for (int k = 0; k < 3; k++) o[k] = m[k][0] * q[0] + m[k][1] * q[1] + m[k][2] * q[3] + m[k][3];
            x0 = std::min(x0, o[0]); x1 = std::max(x1, o[0]); y0 = std::min(y0, o[1]); y1 = std::max(y1, o[1]);
            z0 = std::min(z0, o[2]); z1 = std::max(z1, o[2]);
        }
        if (x0 > 0 || x1 < 0 || y0 > 0 || y1 < 0 || z0 > max || z1 < 0) continue;
        for (uint32_t i = 0; i + 2 < c.idx_count; i += 3) {
            const uint32_t* ix = &f.idx[c.idx_first + i];
            if (ix[0] >= c.vcount || ix[1] >= c.vcount || ix[2] >= c.vcount) continue;
            const float *a = &at[size_t(ix[0]) * 3], *b = &at[size_t(ix[1]) * 3], *d = &at[size_t(ix[2]) * 3];
            const float wa = b[0] * d[1] - b[1] * d[0], wb = d[0] * a[1] - d[1] * a[0], wd = a[0] * b[1] - a[1] * b[0];
            if (!((wa >= 0 && wb >= 0 && wd >= 0) || (wa <= 0 && wb <= 0 && wd <= 0))) continue;
            const float sum = wa + wb + wd;
            if (sum == 0) continue;
            const float t = (wa * a[2] + wb * b[2] + wd * d[2]) / sum;
            if (t > .02f && t < max) max = t;
        }
    }
    return max;
}

void vkr_blit(const VkrBlit& b) {
    if (!g_cmd || !b.src || b.x1 <= b.x0 || b.y1 <= b.y0) return;
    const int x0 = std::clamp(int(std::lround(b.x0)), 0, b.w), x1 = std::clamp(int(std::lround(b.x1)), 0, b.w);
    const int y0 = std::clamp(int(std::lround(b.y0)), 0, b.h), y1 = std::clamp(int(std::lround(b.y1)), 0, b.h);
    if (x1 <= x0 || y1 <= y0) return;
    ShowU u{};
    u.size[0] = float(b.w); u.size[1] = float(b.h);
    u.mode[0] = b.format == VK_FORMAT_R8G8B8A8_SRGB || b.format == VK_FORMAT_B8G8R8A8_SRGB;
    u.mode[1] = b.opaque ? 0 : 1;
    const float sx = (b.uv[2] - b.uv[0]) / (b.x1 - b.x0), sy = (b.uv[3] - b.uv[1]) / (b.y1 - b.y0);  // (the shader's uv is over the whole target)
    u.uv[0] = b.uv[0] - sx * b.x0; u.uv[1] = b.uv[1] - sy * b.y0;
    u.uv[2] = u.uv[0] + sx * float(b.w); u.uv[3] = u.uv[1] + sy * float(b.h);
    fixed_pass(kShowFS, {{b.dst, b.format}}, rect(x0, y0, x1 - x0, y1 - y0), false, true, &u, sizeof(u), b.src, sampler_for(4, true, 0, 0));
}

VkrOutput vkr_eyes_output() { return {g_eyes_view, g_eyes_w, g_eyes_h, g_frames, 1, VK_NULL_HANDLE}; }

VkImageView vkr_hud_icons() {
    static uint64_t good = 0;
    static std::unordered_set<uint64_t> other;
    if (!g_cur.f) return VK_NULL_HANDLE;
    for (const auto& t : g_cur.f->textures) {
        if (!t || t->w != 512 || t->h != 512 || t->rgba.size() < 512 * 512) continue;
        if (t->id != good) {
            if (other.count(t->id)) continue;
            uint64_t h = 1469598103934665603ull;  // the chainsaw's icon
            for (int y = 388; y < 407; y++)
                for (int x = 276; x < 334; x++) h = (h ^ t->rgba[size_t(y) * 512 + size_t(x)]) * 1099511628211ull;
            if (h != 0xf77813d1b21c70e7ull) { other.insert(t->id); continue; }
            good = t->id;
        }
        auto it = g_textures.find(t->id);
        if (it != g_textures.end()) return it->second.first.view;
    }
    return VK_NULL_HANDLE;
}

void vkr_set_meshes(const void* vertices, size_t bytes, const uint32_t* indices, size_t count) {
    destroy(g_mesh_vtx); destroy(g_mesh_idx);
    if (!create_buffer(g_mesh_vtx, bytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) || !create_buffer(g_mesh_idx, count * 4, VK_BUFFER_USAGE_INDEX_BUFFER_BIT)) {
        destroy(g_mesh_vtx); destroy(g_mesh_idx);
        return;
    }
    memcpy(g_mesh_vtx.mem.map, vertices, bytes);
    memcpy(g_mesh_idx.mem.map, indices, count * 4);
}

VkImageView vkr_texture(int w, int h, const void* rgba) {
    end_pass();
    Img i;
    if (!g_cmd || !create_image(i, w, h, 1, 1, 1, kColor, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return VK_NULL_HANDLE;
    upload_image(i, {rgba});
    g_made.push_back(i);
    return i.view;
}

void vkr_free_texture(VkImageView v) {
    for (Img& i : g_made) if (v && i.view == v) { destroy(i); return; }
}

VkrImage vkr_make_image(int w, int h, int layers, VkFormat format) {
    Img i;
    VkrImage o;
    if (!create_image(i, w, h, layers, 1, 1, format, kTargetUsage)) return o;
    const bool own = !g_cmd;
    if (own && !vkr_begin()) return o;
    end_pass();
    use_color(i, true);
    if (own) vkr_end();
    g_made.push_back(i);
    return {i.img, i.view, w, h, layers, format, int(g_made.size() - 1)};
}
void vkr_free_image(VkrImage& i) {
    if (i.slot >= 0) destroy(g_made[size_t(i.slot)]);
    i = VkrImage{};
}

void vkr_use_image(VkrImage& i, bool sample) {
    if (!g_cmd || i.slot < 0) return;
    end_pass();
    Img& m = g_made[size_t(i.slot)];
    if (sample) use_sampled(m); else use_color(m);
}
void vkr_clear_image(VkrImage& i, const float rgba[4]) {
    if (!g_cmd || i.slot < 0) return;
    end_pass();
    Img& m = g_made[size_t(i.slot)];
    use(m, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT, true);
    VkClearColorValue c;
    memcpy(c.float32, rgba, 16);
    const VkImageSubresourceRange r{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
    vkCmdClearColorImage(g_cmd, m.img, m.layout, &c, 1, &r);
    use_color(m);
}

static bool read_back(VkImage img, VkImageLayout layout, int w, int h, int layer, std::vector<uint32_t>& rgba) {
    Buf b;
    if (!img || !create_buffer(b, size_t(w) * size_t(h) * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true) || !vkr_begin()) return false;
    auto barrier = [&](VkImageLayout from, VkImageLayout to) {
        VkImageMemoryBarrier2 m{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, nullptr, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT, from, to,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
        VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        d.imageMemoryBarrierCount = 1; d.pImageMemoryBarriers = &m;
        vkCmdPipelineBarrier2(g_cmd, &d);
    };
    barrier(layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy c{};
    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, uint32_t(layer), 1};
    c.imageExtent = {uint32_t(w), uint32_t(h), 1};
    vkCmdCopyImageToBuffer(g_cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.buf, 1, &c);
    barrier(VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, layout);
    vkr_end();
    vkr_wait_idle();
    rgba.resize(size_t(w) * size_t(h));
    memcpy(rgba.data(), b.mem.map, rgba.size() * 4);
    destroy(b);
    return true;
}
bool vkr_read_flat(std::vector<uint32_t>& rgba, int& w, int& h) {
    w = g_out_w; h = g_out_h;
    return g_out && read_back(g_out.img, g_out.layout, w, h, 0, rgba);
}
bool vkr_read_image(const VkrImage& i, int layer, std::vector<uint32_t>& rgba) {
    return i.slot >= 0 && read_back(i.image, g_made[size_t(i.slot)].layout, i.w, i.h, layer, rgba);
}

bool vkr_read_eye(int eye, std::vector<uint32_t>& rgba, int& w, int& h) {
    if (!g_eyes_view) return false;
    const Img& i = g_eyes_view == g_eyes.color.view ? g_eyes.color : g_eyes.resolve;
    w = g_eyes_w; h = g_eyes_h;
    return i.view == g_eyes_view && read_back(i.img, i.layout, w, h, eye, rgba);
}

GpuStats vkr_stats() {
    GpuStats s = g_stats;
    int d, n, c;
    shaders_progress(d, n, c);
    s.programs = uint64_t(d); s.cached_programs = uint64_t(std::max(0, d - c));
    return s;
}
bool vkr_take_gpu_time(double& ms, int& n) { return g_ready && core_gpu_time(ms, n); }
std::string vkr_info() { return g_info; }
bool vkr_progress(int& done, int& total) {
    int c;
    shaders_progress(done, total, c);
    return done < total && c > 20;
}

} // namespace ssne
