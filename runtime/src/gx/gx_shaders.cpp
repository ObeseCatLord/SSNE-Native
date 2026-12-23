// GLSL generation for the GPU renderers (see gx_shaders.h).
#include "gx_shaders.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace ssne::gx {

#include "shader_setups.inc"  // kShippedSetups
const char* shipped_setups() { return kShippedSetups; }

const char* kFixedK[8] = {"255", "223", "191", "159", "128", "96", "64", "32"};

std::string konst_color(uint32_t sel) {
    if (sel < 8) return std::string("ivec3(") + kFixedK[sel] + ")";
    if (sel >= 12 && sel <= 15) return "u_konst[" + std::to_string(sel - 12) + "].rgb";
    if (sel >= 16) return "ivec3(u_konst[" + std::to_string((sel - 16) & 3) + "][" + std::to_string((sel - 16) >> 2) + "])";
    return "ivec3(0)";
}
std::string konst_alpha(uint32_t sel) {
    if (sel < 8) return kFixedK[sel];
    if (sel >= 12 && sel <= 15) return "u_konst[" + std::to_string(sel - 12) + "].a";
    if (sel >= 16) return "u_konst[" + std::to_string((sel - 16) & 3) + "][" + std::to_string((sel - 16) >> 2) + "]";
    return "0";
}

std::string color_in(uint32_t sel, const StageCfg& st) {
    switch (sel) {
    case 0: return "R[0].rgb"; case 1: return "R[0].aaa";
    case 2: return "R[1].rgb"; case 3: return "R[1].aaa";
    case 4: return "R[2].rgb"; case 5: return "R[2].aaa";
    case 6: return "R[3].rgb"; case 7: return "R[3].aaa";
    case 8: return "tx.rgb"; case 9: return "tx.aaa";
    case 10: return "rc.rgb"; case 11: return "rc.aaa";
    case 12: return "ivec3(255)"; case 13: return "ivec3(128)";
    case 14: return konst_color(st.kcsel);
    default: return "ivec3(0)";
    }
}
std::string alpha_in(uint32_t sel, const StageCfg& st) {
    switch (sel) {
    case 0: return "R[0].a"; case 1: return "R[1].a"; case 2: return "R[2].a"; case 3: return "R[3].a";
    case 4: return "tx.a"; case 5: return "rc.a"; case 6: return konst_alpha(st.kasel);
    default: return "0";
    }
}

const char* kComp[8] = {"false", "(a < r)", "(a == r)", "(a <= r)", "(a > r)", "(a != r)", "(a >= r)", "true"};

// Mode 1 (GPU vertex processing): lighting and texture coordinate generation, mirroring decode_vertices_fast
// (same expressions in the same order; the per-batch parameters come from GpuXf, the configuration is baked in).
std::string gen_vs_tl(const GpuVcfg& vc) {
    const GpuVtxLayout L = gpu_vtx_layout(vc.attrs);
    std::string s = "#version 330 core\n"
                    "layout(location=0) in vec4 a_pos;\nlayout(location=1) in vec4 a_col0;\nlayout(location=2) in vec4 a_col1;\n";
    if (vc.attrs & VA_GEO) s += "layout(location=3) in vec3 a_vpos;\nlayout(location=4) in vec3 a_vnrm;\n";
    if (vc.attrs & VA_RPOS) s += "layout(location=5) in vec3 a_rpos;\n";
    if (vc.attrs & VA_RNRM) s += "layout(location=6) in vec3 a_rnrm;\n";
    for (int i = 0; i < 8; i++)
        if (L.tc[i] >= 0) s += "layout(location=" + std::to_string(7 + i) + ") in vec2 a_tc" + std::to_string(i) + ";\n";
    s += "uniform vec4 u_vp0, u_vp1;\nuniform vec2 u_efb;\n"
         "uniform vec4 u_tm[24], u_pm[24], u_mat[2], u_amb[2], u_lpos[8], u_ldir[8], u_lcol[8], u_latt[16];\n"
         "uniform int u_lmask[4];\n"
         "out vec4 v_col0, v_col1;\n";
    for (uint32_t i = 0; i < vc.ntg; i++) s += "out vec3 v_tex" + std::to_string(i) + ";\n";
    s += "void main() {\n"
         "  vec4 p = a_pos;\n"
         "  float px = p.x * u_vp0.x + u_vp1.x * p.w;\n"
         "  float py = p.y * u_vp0.y + u_vp1.y * p.w;\n"
         "  float pz = (p.z * u_vp0.z + u_vp1.z * p.w) * (1.0 / 16777216.0);\n"
         "  gl_Position = vec4(px * 2.0 / u_efb.x - p.w, py * 2.0 / u_efb.y - p.w, pz * 2.0 - p.w, p.w);\n"
         "  gl_ClipDistance[0] = p.z + p.w + abs(p.w) * 1e-5;\n  gl_ClipDistance[1] = -p.z + abs(p.w) * 1e-5;\n"
         "  gl_ClipDistance[2] = p.w - 1e-5;\n"
         "  vec4 vc0 = a_col0 * 255.0, vc1 = a_col1 * 255.0;\n";
    s += "  vec4 c0 = vec4(0.0), c1 = vec4(0.0);\n";
    for (uint32_t c = 0; c < vc.lchans; c++) {
        std::string cs = std::to_string(c), vcol = (vc.attrs & (c ? VA_VCOL1 : VA_VCOL0)) ? "vc" + cs : "vec4(255.0)";
        for (int part = 0; part < 2; part++) {
            uint32_t lp = vc.lp[c][part];
            std::string sw = part ? ".a" : ".rgb", dst = "c" + cs + sw;
            std::string mat = (lp & 2) ? vcol + sw : "u_mat[" + cs + "]" + sw;
            std::string amb = (lp & 4) ? vcol + sw : "u_amb[" + cs + "]" + sw;
            if (!(lp & 1)) { s += "  " + dst + " = " + mat + ";\n"; continue; }
            std::string ty = part ? "float" : "vec3";
            s += "  { " + ty + " lit = " + amb + ";\n";
            uint32_t fn = lp >> 3 & 3;
            bool atten = lp >> 5 & 1, spot = lp >> 6 & 1;
            // Which lights: a uniform (u_lmask[channel * 2 + part]), so light combinations don't each need a program.
            // Light geometry as in light_geo (recomputed per part: same expressions, same results).
            std::string mask = "u_lmask[" + std::to_string(c * 2 + uint32_t(part)) + "]";
            for (int l = (lp >> 8) ? 0 : 8; l < 8; l++) {
                std::string n = std::to_string(l), a = "u_latt[" + std::to_string(2 * l) + "]", b = "u_latt[" + std::to_string(2 * l + 1) + "]";
                std::string diff = fn == 0 ? "1.0" : fn == 1 ? "ndl" : "max(0.0, ndl)";
                s += "    if ((" + mask + " & " + std::to_string(1 << l) + ") != 0) {\n"
                     "      vec3 L" + n + " = u_lpos[" + n + "].xyz - a_vpos;\n"
                     "      float d2_" + n + " = L" + n + ".x * L" + n + ".x + L" + n + ".y * L" + n + ".y + L" + n + ".z * L" + n + ".z;\n"
                     "      float d_" + n + " = sqrt(d2_" + n + ");\n"
                     "      if (d_" + n + " > 0.0) L" + n + " /= d_" + n + ";\n"
                     "      float ndl = a_vnrm.x * L" + n + ".x + a_vnrm.y * L" + n + ".y + a_vnrm.z * L" + n + ".z;\n";
                s += "      float diff = " + diff + ", att = 1.0;\n";
                if (atten) {
                    if (spot)
                        s += "      float ca = max(0.0, -(L" + n + ".x * u_ldir[" + n + "].x + L" + n + ".y * u_ldir[" + n + "].y + L" + n +
                             ".z * u_ldir[" + n + "].z));\n"
                             "      float num = max(0.0, " + a + ".x + " + a + ".y * ca + " + a + ".z * ca * ca);\n"
                             "      float den = " + a + ".w + " + b + ".x * d_" + n + " + " + b + ".y * d2_" + n + ";\n";
                    else
                        s += "      float h = a_vnrm.x * u_ldir[" + n + "].x + a_vnrm.y * u_ldir[" + n + "].y + a_vnrm.z * u_ldir[" + n + "].z;\n"
                             "      float cc = ndl > 0.0 ? max(0.0, h) : 0.0;\n"
                             "      float num = max(0.0, " + a + ".x + " + a + ".y * cc + " + a + ".z * cc * cc);\n"
                             "      float den = " + a + ".w + " + b + ".x * cc + " + b + ".y * cc * cc;\n";
                    s += "      att = den > 0.0 ? num / den : num;\n";
                }
                s += "      lit += u_lcol[" + n + "]" + sw + " * diff * att; }\n";
            }
            s += "    " + dst + " = " + mat + " * clamp(lit / 255.0, 0.0, 1.0); }\n";
        }
    }
    s += "  v_col0 = clamp(floor(c0 + 0.5), 0.0, 255.0);\n  v_col1 = clamp(floor(c1 + 0.5), 0.0, 255.0);\n";
    for (uint32_t t = 0; t < vc.ntg; t++) {
        uint32_t tg = vc.tg[t], type = tg & 7, src = tg >> 3 & 31, es = tg >> 11 & 7;
        bool stq = tg >> 8 & 1, abc1 = tg >> 9 & 1, dnorm = tg >> 10 & 1;
        std::string ts = std::to_string(t), r0 = std::to_string(3 * t), r1 = std::to_string(3 * t + 1), r2 = std::to_string(3 * t + 2);
        s += "  vec3 tg" + ts + ";\n  { float s, t, q;\n";
        if (type == 0) {
            s += "    vec4 inp = vec4(0.0, 0.0, 1.0, 1.0);\n";
            if (src == 0 && (vc.attrs & VA_RPOS)) s += "    inp.xyz = a_rpos;\n";
            else if (src == 1 && (vc.attrs & VA_RNRM)) s += "    inp.xyz = a_rnrm;\n";
            else if (src >= 5 && src <= 12) s += L.tc[src - 5] >= 0 ? "    inp.xy = a_tc" + std::to_string(src - 5) + ";\n" : "    inp.xy = vec2(0.0);\n";
            if (!abc1) s += "    inp.z = 1.0;\n";
            auto row = [&](const std::string& r) {
                return "u_tm[" + r + "].x * inp.x + u_tm[" + r + "].y * inp.y + u_tm[" + r + "].z * inp.z + u_tm[" + r + "].w * inp.w";
            };
            s += "    s = " + row(r0) + ";\n    t = " + row(r1) + ";\n    q = " + (stq ? row(r2) : std::string("1.0")) + ";\n";
        } else if (type == 1) {
            s += "    s = tg" + std::to_string(es) + ".x; t = tg" + std::to_string(es) + ".y; q = tg" + std::to_string(es) + ".z;\n";
        } else {
            s += "    s = c0.r / 255.0; t = c0.g / 255.0; q = 1.0;\n";
        }
        if (vc.dual) {
            if (dnorm) s += "    { float len = sqrt(s * s + t * t + q * q); if (len > 0.0) { s /= len; t /= len; q /= len; } }\n";
            auto row = [&](const std::string& r) {
                return "u_pm[" + r + "].x * s + u_pm[" + r + "].y * t + u_pm[" + r + "].z * q + u_pm[" + r + "].w";
            };
            s += "    { float s2 = " + row(r0) + ", t2 = " + row(r1) + ", q2 = " + (stq ? row(r2) : std::string("1.0")) +
                 ";\n      s = s2; t = t2; q = q2; }\n";
        }
        s += "    tg" + ts + " = vec3(s, t, q); }\n  v_tex" + ts + " = tg" + ts + ";\n";
    }
    s += "}\n";
    return s;
}

std::string gen_vs(int ntex) {
    std::string s = "#version 330 core\n"
                    "layout(location=0) in vec4 a_pos;\nlayout(location=1) in vec4 a_col0;\nlayout(location=2) in vec4 a_col1;\n";
    for (int i = 0; i < ntex; i++) s += "layout(location=" + std::to_string(3 + i) + ") in vec3 a_tex" + std::to_string(i) + ";\n";
    s += "uniform vec4 u_vp0, u_vp1;\nuniform vec2 u_efb;\nout vec4 v_col0, v_col1;\n";
    for (int i = 0; i < ntex; i++) s += "out vec3 v_tex" + std::to_string(i) + ";\n";
    s += "void main() {\n"
         "  vec4 p = a_pos;\n"
         "  float px = p.x * u_vp0.x + u_vp1.x * p.w;\n"
         "  float py = p.y * u_vp0.y + u_vp1.y * p.w;\n"
         "  float pz = (p.z * u_vp0.z + u_vp1.z * p.w) * (1.0 / 16777216.0);\n"
         "  gl_Position = vec4(px * 2.0 / u_efb.x - p.w, py * 2.0 / u_efb.y - p.w, pz * 2.0 - p.w, p.w);\n"
         "  // GX clips z < -w and z > 0; geometry exactly on a plane (common for full-screen quads) must survive\n"
         "  gl_ClipDistance[0] = p.z + p.w + abs(p.w) * 1e-5;\n  gl_ClipDistance[1] = -p.z + abs(p.w) * 1e-5;\n"
         "  gl_ClipDistance[2] = p.w - 1e-5;\n"
         "  v_col0 = a_col0 * 255.0;\n  v_col1 = a_col1 * 255.0;\n";
    for (int i = 0; i < ntex; i++) s += "  v_tex" + std::to_string(i) + " = a_tex" + std::to_string(i) + ";\n";
    s += "}\n";
    return s;
}

std::string gen_fs(const DrawCfg& c, int ntex, bool zsnap) {
    std::string s = "#version 330 core\n";
    s += "in vec4 v_col0, v_col1;\n";
    for (int i = 0; i < ntex; i++) s += "in vec3 v_tex" + std::to_string(i) + ";\n";
    s += "uniform sampler2D u_samp[8];\nuniform ivec4 u_reg[4];\nuniform ivec4 u_konst[4];\nuniform ivec4 u_aref;\n"
         "uniform vec2 u_stscale[16];\nuniform float u_calpha;\nuniform vec2 u_zrange;\n"
         "uniform vec4 u_fog;   // a, c, b magnitude, b shift\nuniform ivec4 u_fogcolor;\n"
         "uniform ivec4 u_indmtx[6];  // per matrix: (ma, mc, me, shift), (mb, md, mf, 0)\n"
         "uniform vec2 u_texsz[8];    // texture size per map (game texels)\nuniform vec2 u_su[8];  // SU scale per texcoord\n"
         "layout(location=0, index=0) out vec4 o_col;\nlayout(location=0, index=1) out vec4 o_src1;\n"
         "void main() {\n"
         "  ivec4 R[4];\n  R[0] = u_reg[0]; R[1] = u_reg[1]; R[2] = u_reg[2]; R[3] = u_reg[3];\n"
         "  ivec4 ras0 = ivec4(floor(v_col0 + 0.5)), ras1 = ivec4(floor(v_col1 + 0.5));\n"
         "  float zsnap = gl_FragCoord.z;\n";
    if (zsnap)  // only for draws touching a clip plane (see gx_gpu_record.cpp): writing depth disables early z
        s += "  // Depth on the near/far clip planes is snapped exactly to the plane, so geometry lying on a plane (screen\n"
             "  // quads) and geometry clipped by it compare equal, like on the console.\n"
             "  if (abs(zsnap - u_zrange.x) < 4e-6) zsnap = u_zrange.x; else if (abs(zsnap - u_zrange.y) < 4e-6) zsnap = u_zrange.y;\n"
             "  zsnap = clamp(zsnap, 0.0, 1.0);\n"
             "  gl_FragDepth = zsnap;\n";
    s += "  ivec4 tx, rc;\n";
    const char* ch = "rgba";
    auto fixuv = [&](int coord) {  // fixed-point (1/128 texel) texture coordinate, as the hardware computes it
        if (coord >= ntex) return std::string("ivec2(0)");
        std::string v = "v_tex" + std::to_string(coord), n = std::to_string(coord);
        return "ivec2(" + v + ".xy / (" + v + ".z != 0.0 ? " + v + ".z : 1.0) * u_su[" + n + "] * 128.0)";
    };
    // Indirect texturing: a stage can use an indirect command without any indirect lookups (nind 0, its offsets are
    // then 0; the water's edge in the lost level Forum of Trajan): the variables exist whenever a stage needs them.
    bool ind_used = c.nind > 0;
    for (int si = 0; si < c.stages; si++) ind_used |= c.st[si].ind != 0 || c.st[si].ras_chan >= 2;  // (alpha bump)
    if (ind_used) s += "  ivec3 iind[4]; ivec2 tevc = ivec2(0); int abump = 0;\n";
    if (c.nind) {
        for (int i = 0; i < c.nind; i++) {
            std::string m = std::to_string(c.ind_map[i]);
            s += "  { ivec2 u = " + fixuv(c.ind_coord[i]) + "; u = ivec2(u.x >> " + std::to_string(c.ind_ss[i]) + ", u.y >> " +
                 std::to_string(c.ind_ts[i]) + ");\n    ivec4 r = ivec4(floor(texture(u_samp[" + m + "], vec2(u) / 128.0 / u_texsz[" + m +
                 "]) * 255.0 + 0.5));\n    iind[" + std::to_string(i) + "] = ivec3(r.a, r.b, r.g); }\n";
        }
    }
    for (int si = 0; si < c.stages; si++) {
        const StageCfg& st = c.st[si];
        s += "  // stage " + std::to_string(si) + "\n";
        if (st.ind) {
            uint32_t cmd = st.ind;
            uint32_t bt = cmd & 3, fmt = (cmd >> 2) & 3, bias = (cmd >> 4) & 7, bs = (cmd >> 7) & 3, mid = (cmd >> 9) & 15;
            uint32_t sw = (cmd >> 13) & 7, tw = (cmd >> 16) & 7, fb = (cmd >> 20) & 1;
            static const char* bump_mask[4] = {"248", "224", "240", "248"};
            static const char* fmt_mask[4] = {"255", "31", "15", "7"};
            s += "  { ivec3 crd = " + (int(bt) < c.nind ? "iind[" + std::to_string(bt) + "]" : std::string("ivec3(0)")) + ";\n";
            if (bs) s += std::string("    abump = crd.") + "xyz"[bs - 1] + " & " + bump_mask[fmt] + ";\n";
            s += std::string("    crd &= ") + fmt_mask[fmt] + ";\n";
            for (int k = 0; k < 3; k++)
                if (bias & (1u << k)) s += std::string("    crd.") + "xyz"[k] + (fmt == 0 ? " -= 128;\n" : " += 1;\n");
            s += "    ivec2 uv = " + fixuv(st.texcoord) + ";\n    ivec2 tr = ivec2(0);\n";
            int m = -1;
            if (mid >= 1 && mid <= 3) {
                m = int(mid) - 1;
                std::string a = "u_indmtx[" + std::to_string(2 * m) + "]", b = "u_indmtx[" + std::to_string(2 * m + 1) + "]";
                s += "    tr = ivec2(" + a + ".x * crd.x + " + a + ".y * crd.y + " + a + ".z * crd.z, " + b + ".x * crd.x + " + b +
                     ".y * crd.y + " + b + ".z * crd.z) >> 3;\n";
            } else if (mid >= 5 && mid <= 7) {
                m = int(mid) - 5;
                s += "    tr = (uv * crd.x) >> 8;\n";
            } else if (mid >= 9 && mid <= 11) {
                m = int(mid) - 9;
                s += "    tr = (uv * crd.y) >> 8;\n";
            }
            if (m >= 0) {
                std::string sh = "u_indmtx[" + std::to_string(2 * m) + "].w";
                s += "    tr = " + sh + " >= 0 ? (tr >> " + sh + ") : (tr << -" + sh + ");\n";
            }
            auto wrap = [](const std::string& v, uint32_t mode) -> std::string {
                static const char* sz[6] = {"", "32767", "16383", "8191", "4095", "2047"};
                if (mode == 0 || mode == 7) return v;
                if (mode == 6) return "0";
                return "(" + v + " & " + sz[mode] + ")";
            };
            s += "    ivec2 w = ivec2(" + wrap("uv.x", sw) + ", " + wrap("uv.y", tw) + ") + tr;\n";
            s += fb ? "    tevc += w; }\n" : "    tevc = w; }\n";
        } else if (ind_used) {
            s += "  tevc = " + fixuv(st.texcoord) + ";\n";
        }
        if (st.tex_enabled && st.ind) {
            std::string m = std::to_string(st.texmap);
            s += "  { ivec4 raw = ivec4(floor(texture(u_samp[" + m + "], vec2(tevc) / 128.0 / u_texsz[" + m + "]) * 255.0 + 0.5));\n"
                 "    tx = ivec4(raw." + ch[st.swap_tex[0]] + ", raw." + ch[st.swap_tex[1]] + ", raw." + ch[st.swap_tex[2]] +
                 ", raw." + ch[st.swap_tex[3]] + "); }\n";
        } else if (st.tex_enabled) {
            std::string tcv = st.texcoord < ntex ? "v_tex" + std::to_string(st.texcoord) : "vec3(0.0)";
            s += "  { vec3 t = " + tcv + "; float q = t.z != 0.0 ? t.z : 1.0;\n"
                 "    ivec4 raw = ivec4(floor(texture(u_samp[" + std::to_string(st.texmap) + "], t.xy / q * u_stscale[" +
                 std::to_string(si) + "]) * 255.0 + 0.5));\n"
                 "    tx = ivec4(raw." + ch[st.swap_tex[0]] + ", raw." + ch[st.swap_tex[1]] + ", raw." + ch[st.swap_tex[2]] +
                 ", raw." + ch[st.swap_tex[3]] + "); }\n";
        } else {
            s += "  tx = ivec4(255);\n";
        }
        if (st.ras_chan >= 2) {
            s += st.ras_chan == 2 ? "  rc = ivec4(abump);\n" : "  rc = ivec4(abump | (abump >> 5));\n";
        } else if (st.ras_chan >= 0) {
            std::string r = st.ras_chan == 0 ? "ras0" : "ras1";
            s += "  rc = ivec4(" + r + "." + ch[st.swap_ras[0]] + ", " + r + "." + ch[st.swap_ras[1]] + ", " + r + "." +
                 ch[st.swap_ras[2]] + ", " + r + "." + ch[st.swap_ras[3]] + ");\n";
        } else {
            s += "  rc = ivec4(0);\n";
        }
        // color
        uint32_t ce = st.cenv, ae = st.aenv;
        {
            uint32_t sd = ce & 15, sc = (ce >> 4) & 15, sb = (ce >> 8) & 15, sa = (ce >> 12) & 15;
            uint32_t bias = (ce >> 16) & 3, op = (ce >> 18) & 1, clampf = (ce >> 19) & 1, scale = (ce >> 20) & 3;
            uint32_t dest = (ce >> 22) & 3;
            s += "  { ivec3 a = " + color_in(sa, st) + " & 255, b = " + color_in(sb, st) + " & 255, cc = " + color_in(sc, st) +
                 " & 255, d = " + color_in(sd, st) + ";\n    ivec3 v;\n";
            if (bias == 3) {
                uint32_t mode = (scale << 1) | op;
                switch (mode) {
                case 0: s += "    bool cnd = a.r > b.r; v = d + (cnd ? cc : ivec3(0));\n"; break;
                case 1: s += "    bool cnd = a.r == b.r; v = d + (cnd ? cc : ivec3(0));\n"; break;
                case 2: s += "    bool cnd = (a.g * 256 + a.r) > (b.g * 256 + b.r); v = d + (cnd ? cc : ivec3(0));\n"; break;
                case 3: s += "    bool cnd = (a.g * 256 + a.r) == (b.g * 256 + b.r); v = d + (cnd ? cc : ivec3(0));\n"; break;
                case 4: s += "    bool cnd = (a.b * 65536 + a.g * 256 + a.r) > (b.b * 65536 + b.g * 256 + b.r); v = d + (cnd ? cc : ivec3(0));\n"; break;
                case 5: s += "    bool cnd = (a.b * 65536 + a.g * 256 + a.r) == (b.b * 65536 + b.g * 256 + b.r); v = d + (cnd ? cc : ivec3(0));\n"; break;
                case 6: s += "    v = d + ivec3(greaterThan(a, b)) * cc;\n"; break;
                default: s += "    v = d + ivec3(equal(a, b)) * cc;\n"; break;
                }
            } else {
                s += "    ivec3 c2 = cc + (cc >> 7);\n";
                s += std::string("    ivec3 lrp = ((a << 8) + (b - a) * c2 + ") + (op ? "127" : "128") + ") >> 8;\n";
                s += std::string("    v = d ") + (op ? "- lrp" : "+ lrp") + ";\n";
                if (bias == 1) s += "    v += 128;\n"; else if (bias == 2) s += "    v -= 128;\n";
                if (scale == 1) s += "    v *= 2;\n"; else if (scale == 2) s += "    v *= 4;\n"; else if (scale == 3) s += "    v >>= 1;\n";
            }
            s += clampf ? "    v = clamp(v, 0, 255);\n" : "    v = clamp(v, -1024, 1023);\n";
            s += "    ivec3 cres = v;\n";
            // alpha
            uint32_t ad = (ae >> 4) & 7, ac = (ae >> 7) & 7, ab = (ae >> 10) & 7, aa = (ae >> 13) & 7;
            uint32_t abias = (ae >> 16) & 3, aop = (ae >> 18) & 1, aclamp = (ae >> 19) & 1, ascale = (ae >> 20) & 3;
            uint32_t adest = (ae >> 22) & 3;
            s += "    int aa = " + alpha_in(aa, st) + " & 255, ab = " + alpha_in(ab, st) + " & 255, ac = " + alpha_in(ac, st) +
                 " & 255, ad = " + alpha_in(ad, st) + ";\n    int av;\n";
            if (abias == 3) {
                uint32_t mode = (ascale << 1) | aop;
                s += (mode & 1) ? "    av = ad + ((aa == ab) ? ac : 0);\n" : "    av = ad + ((aa > ab) ? ac : 0);\n";
            } else {
                s += "    int ac2 = ac + (ac >> 7);\n";
                s += std::string("    int alrp = ((aa << 8) + (ab - aa) * ac2 + ") + (aop ? "127" : "128") + ") >> 8;\n";
                s += std::string("    av = ad ") + (aop ? "- alrp" : "+ alrp") + ";\n";
                if (abias == 1) s += "    av += 128;\n"; else if (abias == 2) s += "    av -= 128;\n";
                if (ascale == 1) s += "    av *= 2;\n"; else if (ascale == 2) s += "    av *= 4;\n"; else if (ascale == 3) s += "    av >>= 1;\n";
            }
            s += aclamp ? "    av = clamp(av, 0, 255);\n" : "    av = clamp(av, -1024, 1023);\n";
            s += "    R[" + std::to_string(dest) + "].rgb = cres;\n";
            s += "    R[" + std::to_string(adest) + "].a = av; }\n";
        }
    }
    s += "  ivec4 o = clamp(R[0], 0, 255);\n";
    if (!c.atest_always) {
        uint32_t ac = c.alpha_cmp;
        uint32_t f0 = (ac >> 16) & 7, f1 = (ac >> 19) & 7, logic = (ac >> 22) & 3;
        std::string c0 = kComp[f0], c1 = kComp[f1];
        auto sub = [](std::string e, const char* ref) {
            for (size_t p; (p = e.find(" r)")) != std::string::npos;) e.replace(p, 3, std::string(" ") + ref + ")");
            for (size_t p; (p = e.find("(a ")) != std::string::npos;) e.replace(p, 3, "(o.a ");
            return e;
        };
        std::string r0 = sub(c0, "u_aref.x"), r1 = sub(c1, "u_aref.y");
        const char* ops[4] = {"&&", "||", "!=", "=="};
        s += "  if (!((" + r0 + ") " + ops[logic] + " (" + r1 + "))) discard;\n";
    }
    if (c.fog_sel >= 2) {  // GX fog (same math as the software renderer)
        s += "  { int zi = int(zsnap * 16777215.0 + 0.5);\n";
        s += c.fog_proj == 0 ? "    float den = u_fog.z - float(zi >> int(u_fog.w));\n    float ze = den != 0.0 ? (u_fog.x * 16777216.0) / den : 0.0;\n"
                             : "    float ze = u_fog.x * float(zi) / 16777216.0;\n";
        s += "    float f = clamp(ze - u_fog.y, 0.0, 1.0);\n";
        switch (c.fog_sel) {
        case 4: s += "    f = 1.0 - exp2(-8.0 * f);\n"; break;
        case 5: s += "    f = 1.0 - exp2(-8.0 * f * f);\n"; break;
        case 6: s += "    f = exp2(-8.0 * (1.0 - f));\n"; break;
        case 7: s += "    f = exp2(-8.0 * (1.0 - f) * (1.0 - f));\n"; break;
        default: break;
        }
        s += "    int ifog = int(floor(f * 256.0 + 0.5));\n    o.rgb = (o.rgb * (256 - ifog) + u_fogcolor.rgb * ifog) >> 8; }\n";
    }
    s += c.const_alpha_en ? "  o_col = vec4(vec3(o.rgb) / 255.0, u_calpha);\n" : "  o_col = vec4(o) / 255.0;\n";
    s += "  o_src1 = vec4(float(o.a) / 255.0);\n}\n";
    return s;
}

void program_key(std::string& k, const DrawCfg& c, int ntex, bool zsnap, const GpuVcfg& vc) {
    k.clear();
    auto put = [&](uint32_t v) { k.append(reinterpret_cast<const char*>(&v), 4); };
    put(vc.mode);
    if (vc.mode == 1) {
        put(vc.attrs); put(vc.ntg); put(vc.dual); put(vc.lchans);
        for (uint32_t t = 0; t < vc.ntg; t++) put(vc.tg[t]);
        for (int ch = 0; ch < 2; ch++)  // light masks are uniforms: only whether a part has lights at all
            for (int part = 0; part < 2; part++) put((vc.lp[ch][part] & 0xFF) | ((vc.lp[ch][part] >> 8) ? 0x100u : 0u));
    }
    put(uint32_t(c.stages)); put(uint32_t(ntex));
    for (int i = 0; i < c.stages; i++) {
        const StageCfg& st = c.st[i];
        put(st.cenv); put(st.aenv);
        put(uint32_t(st.texmap) | uint32_t(st.texcoord) << 4 | uint32_t(st.tex_enabled) << 8 | uint32_t(st.ras_chan + 1) << 9);
        put(st.kcsel | st.kasel << 8);
        uint32_t sw = 0;
        for (int j = 0; j < 4; j++) sw |= uint32_t(st.swap_ras[j]) << (j * 2) | uint32_t(st.swap_tex[j]) << (8 + j * 2);
        put(sw);
        put(st.ind);
    }
    put(uint32_t(c.nind));
    for (int i = 0; i < c.nind; i++)
        put(uint32_t(c.ind_map[i]) | uint32_t(c.ind_coord[i]) << 4 | uint32_t(c.ind_ss[i]) << 8 | uint32_t(c.ind_ts[i]) << 12);
    put(c.atest_always ? 0xFFFFFFFFu : (c.alpha_cmp >> 16));
    put(c.const_alpha_en);
    put(uint32_t(c.fog_sel) | uint32_t(c.fog_proj) << 8 | uint32_t(zsnap) << 16);
}

// Inverse of program_key: the setup a key was made from (the fields the shader generators read; the rest zero).
// False when the key doesn't decode to exactly itself (another key format).
bool decode_program_key(const std::string& k, DrawCfg& c, int& ntex, bool& zsnap, GpuVcfg& vc) {
    size_t pos = 0;
    bool ok = true;
    auto get = [&]() -> uint32_t {
        uint32_t v = 0;
        if (pos + 4 > k.size()) { ok = false; return 0; }
        memcpy(&v, k.data() + pos, 4);
        pos += 4;
        return v;
    };
    c = DrawCfg{};
    vc = GpuVcfg{};
    vc.mode = get();
    if (vc.mode > 1) return false;
    if (vc.mode == 1) {
        vc.attrs = get(); vc.ntg = get(); vc.dual = get(); vc.lchans = get();
        if (vc.ntg > 8 || vc.lchans > 2) return false;
        for (uint32_t t = 0; t < vc.ntg; t++) vc.tg[t] = get();
        for (int ch = 0; ch < 2; ch++)
            for (int part = 0; part < 2; part++) vc.lp[ch][part] = get();
    }
    c.stages = int(get());
    ntex = int(get());
    if (c.stages < 1 || c.stages > 16 || ntex < 0 || ntex > 8) return false;
    for (int i = 0; i < c.stages && ok; i++) {
        StageCfg& st = c.st[i];
        st.cenv = get(); st.aenv = get();
        uint32_t w = get();
        st.texmap = int(w & 0xF); st.texcoord = int(w >> 4 & 0xF); st.tex_enabled = w >> 8 & 1; st.ras_chan = int(w >> 9) - 1;
        w = get();
        st.kcsel = w & 0xFF; st.kasel = w >> 8;
        w = get();
        for (int j = 0; j < 4; j++) { st.swap_ras[j] = int(w >> (j * 2) & 3); st.swap_tex[j] = int(w >> (8 + j * 2) & 3); }
        st.ind = get();
    }
    c.nind = int(get());
    if (c.nind < 0 || c.nind > 4) return false;
    for (int i = 0; i < c.nind; i++) {
        uint32_t w = get();
        c.ind_map[i] = uint8_t(w & 0xF); c.ind_coord[i] = uint8_t(w >> 4 & 0xF);
        c.ind_ss[i] = uint8_t(w >> 8 & 0xF); c.ind_ts[i] = uint8_t(w >> 12 & 0xF);
    }
    uint32_t a = get();
    c.atest_always = a == 0xFFFFFFFFu;
    c.alpha_cmp = c.atest_always ? 0 : a << 16;
    c.const_alpha_en = get() != 0;
    uint32_t f = get();
    c.fog_sel = uint8_t(f & 0xFF); c.fog_proj = uint8_t(f >> 8 & 0xFF); zsnap = f >> 16 & 1;
    if (!ok || pos != k.size()) return false;
    std::string again;
    program_key(again, c, ntex, zsnap, vc);
    return again == k;
}

// Depth of the near (z = -w) and far (z = 0) planes for a viewport, quantized like the 24-bit z buffer (u_zrange).
void plane_depths(const GpuState& st, float zr[2]) {
    auto q = [](double d) { return float(std::floor(std::clamp(d, 0.0, 1.0) * 16777215.0 + 0.5) / 16777215.0); };
    zr[0] = q((double(st.vp[5]) - double(st.vp[2])) / 16777216.0);
    zr[1] = q(double(st.vp[5]) / 16777216.0);
}

// A depth-snapping draw whose vertices all lie within 3e-6 of one clip plane (full-screen quads on the near plane,
// the sky on the far plane, the HUD): the shader would snap every fragment (|z - plane| < 4e-6, the near plane
// first) to that plane. Returns the plane's depth, else -1. The caller then collapses the depth range onto it,
// which gives every fragment exactly that depth without writing gl_FragDepth, so early depth testing stays on.
// (Window depth is linear in screen space, so fragments stay within the vertices' range; the 1e-6 margin covers
// the GPU's float rounding.)
double flat_plane_depth(const GpuFrame& f, const GpuCmd& cmd, const GpuState& st, const float zr[2]) {
    if (!cmd.vcount) return -1;
    bool on_near = true, on_far = std::abs(double(zr[1]) - double(zr[0])) > 1e-5;
    for (uint32_t i = 0; i < cmd.vcount && (on_near || on_far); i++) {
        float pp[4];
        memcpy(pp, f.vtx.data() + cmd.vtx_off + size_t(i) * cmd.stride, 16);
        if (!(pp[3] > 1e-5f)) return -1;
        double d = (double(pp[2]) / double(pp[3]) * double(st.vp[2]) + double(st.vp[5])) / 16777216.0;
        on_near = on_near && std::abs(d - zr[0]) < 3e-6;
        on_far = on_far && std::abs(d - zr[1]) < 3e-6;
    }
    return on_near ? zr[0] : on_far ? zr[1] : -1;
}

// The texture format a game reads an EFB copy format back as (same bits): I4/I8/IA4/IA8/RGB565/RGB5A3/RGBA8 for
// the matching copy formats, I8 for the single-channel copies (A8, R8, G8, B8), IA8 for RG8/GB8. -1: none.
int natural_tex_fmt(uint32_t copy_fmt) {
    static const int8_t m[16] = {0, 1, 2, 3, 4, 5, 6, 1, 1, 1, 1, 3, 3, -1, -1, -1};
    return copy_fmt < 16 ? m[copy_fmt] : -1;
}

std::string to_hex(const std::string& b) {
    static const char* d = "0123456789abcdef";
    std::string h;
    h.reserve(b.size() * 2);
    for (unsigned char ch : b) { h += d[ch >> 4]; h += d[ch & 15]; }
    return h;
}

bool from_hex(const std::string& h, std::string& b) {
    if (h.size() % 2) return false;
    b.clear();
    auto nib = [](char ch) { return ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1; };
    for (size_t i = 0; i < h.size(); i += 2) {
        int hi = nib(h[i]), lo = nib(h[i + 1]);
        if (hi < 0 || lo < 0) return false;
        b += char(hi << 4 | lo);
    }
    return true;
}

// Adds the setups of a list (header line, then a key per line) to the pre-warm queue; returns the keys read.
std::vector<std::string> read_setups(const std::string& text) {
    std::vector<std::string> keys;
    size_t pos = 0;
    bool header = true;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        std::string line = text.substr(pos, nl == std::string::npos ? std::string::npos : nl - pos);
        pos = nl == std::string::npos ? text.size() : nl + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (header) { if (line != kSetupsHeader) return {}; header = false; continue; }
        std::string key;
        if (!line.empty() && from_hex(line, key)) keys.push_back(std::move(key));
    }
    return keys;
}

} // namespace ssne::gx
