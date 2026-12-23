// Shared by the OpenGL and Vulkan renderers: GLSL for the game's TEV / vertex setups, setup keys and depth rules.
#pragma once
#include <string>
#include <vector>

#include "gx_gpu_frame.h"

namespace ssne::gx {

// GLSL 3.30 sources (gx_vk.cpp converts them for Vulkan).
std::string gen_vs(int ntex);                       // mode 0: vertices transformed and lit on the CPU
std::string gen_vs_tl(const GpuVcfg& vc);           // mode 1: GPU vertex processing
std::string gen_fs(const DrawCfg& c, int ntex, bool zsnap);
// Key of everything the generated shaders depend on, and back.
void program_key(std::string& k, const DrawCfg& c, int ntex, bool zsnap, const GpuVcfg& vc);
bool decode_program_key(const std::string& k, DrawCfg& c, int& ntex, bool& zsnap, GpuVcfg& vc);
void plane_depths(const GpuState& st, float zr[2]);
double flat_plane_depth(const GpuFrame& f, const GpuCmd& cmd, const GpuState& st, const float zr[2]);
int natural_tex_fmt(uint32_t copy_fmt);

// Lists of setup keys: a header line, then a key per line in hex.
constexpr const char* kSetupsHeader = "ssne-shader-setups 1";  // bump with program_key's format
const char* shipped_setups();                                  // gathered by playing through (shader_setups.inc)
std::string to_hex(const std::string& b);
bool from_hex(const std::string& h, std::string& b);
std::vector<std::string> read_setups(const std::string& text);

// Encode an EFB texel (RGBA8) as copy format `copy`, then decode it as texture format `tex`, exactly like the
// CPU copy encoder and texture decoder do.
#define SSNE_REINT_FUNC \
    "int e4(int v) { return v * 17; }\nint e5(int v) { return (v << 3) | (v >> 2); }\nint e6(int v) { return (v << 2) | (v >> 4); }\n" \
    "int e3(int v) { return (v << 5) | (v << 2) | (v >> 1); }\n" \
    "vec4 reint(vec4 texel, ivec4 u_mode) {\n" \
    "  ivec4 p = ivec4(floor(texel * 255.0 + 0.5));\n" \
    "  int I = u_mode.z != 0 ? clamp((66 * p.r + 129 * p.g + 25 * p.b + 128) / 256 + 16, 0, 255) : p.r;\n" \
    "  int v = 0; ivec4 rgba8 = ivec4(0);\n" \
    "  switch (u_mode.x) {\n" \
    "    case 0: v = I >> 4; break;\n" \
    "    case 1: case 8: v = I; break;\n" \
    "    case 2: v = ((p.a >> 4) << 4) | (I >> 4); break;\n" \
    "    case 7: v = p.a; break;\n" \
    "    case 9: v = p.g; break;\n" \
    "    case 10: v = p.b; break;\n" \
    "    case 3: v = (p.a << 8) | I; break;\n" \
    "    case 11: v = (p.g << 8) | p.r; break;\n" \
    "    case 12: v = (p.b << 8) | p.g; break;\n" \
    "    case 4: v = ((p.r >> 3) << 11) | ((p.g >> 2) << 5) | (p.b >> 3); break;\n" \
    "    case 5: v = p.a >= 224 ? (0x8000 | ((p.r >> 3) << 10) | ((p.g >> 3) << 5) | (p.b >> 3))\n" \
    "                            : (((p.a >> 5) << 12) | ((p.r >> 4) << 8) | ((p.g >> 4) << 4) | (p.b >> 4)); break;\n" \
    "    default: rgba8 = p; break;\n" \
    "  }\n" \
    "  ivec4 r;\n" \
    "  switch (u_mode.y) {\n" \
    "    case 0: { int i = e4(v & 15); r = ivec4(i); break; }\n" \
    "    case 1: r = ivec4(v & 255); break;\n" \
    "    case 2: { int i = e4(v & 15); r = ivec4(i, i, i, e4((v >> 4) & 15)); break; }\n" \
    "    case 3: { int i = v & 255; r = ivec4(i, i, i, (v >> 8) & 255); break; }\n" \
    "    case 4: r = ivec4(e5((v >> 11) & 31), e6((v >> 5) & 63), e5(v & 31), 255); break;\n" \
    "    case 5: if ((v & 0x8000) != 0) r = ivec4(e5((v >> 10) & 31), e5((v >> 5) & 31), e5(v & 31), 255);\n" \
    "            else r = ivec4(e4((v >> 8) & 15), e4((v >> 4) & 15), e4(v & 15), e3((v >> 12) & 7)); break;\n" \
    "    default: r = rgba8; break;\n" \
    "  }\n" \
    "  return vec4(r) / 255.0;\n" \
    "}\n"

} // namespace ssne::gx
