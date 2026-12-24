// Draws captured frames (SSNE_GPU_CAPTURE) with the Vulkan renderer: the flat image and, for gameplay frames, both eyes
// of a simulated headset plus the HUD layer. Needs no window or headset.
//   vk-replay <capture dir> <out dir> [--scale N] [--msaa N] [--sync] [--eye SIZE] [--head X:Y:Z:YAW:PITCH:ROLL]
// vk-replay --demo <out dir> [options]: the same with a made-up frame, checking the pictures (tests).
//             [--gun X:Y:Z:YAW:PITCH] [--foveate] [--flat-only] [--repeat N] [--device N] [--cache DIR] [--scope] [--guns]
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "../runtime/src/gx/gx_gpu_frame.h"
#include "ssne/gx_vk.h"

using namespace ssne;

static void write_ppm(const std::string& path, const std::vector<uint32_t>& px, int w, int h, bool over_checker = false) {
    FILE* o = fopen(path.c_str(), "wb");
    if (!o) return;
    fprintf(o, "P6\n%d %d\n255\n", w, h);
    std::vector<uint8_t> row(size_t(w) * 3);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint32_t c = px[size_t(y) * size_t(w) + size_t(x)];
            int a = over_checker ? int(c >> 24) : 255, bg = ((x ^ y) & 16) ? 60 : 90;
            for (int k = 0; k < 3; k++) row[size_t(x) * 3 + size_t(k)] = uint8_t(std::min(255, int(c >> (8 * k) & 255) + bg * (255 - a) / 255));
        }
        fwrite(row.data(), 1, row.size(), o);
    }
    fclose(o);
}

// view -> tracking for a pose: columns right, up, back; yaw to the right, pitch up, roll clockwise (radians)
static void pose(const float p[6], float m[12]) {
    const float cy = std::cos(p[3]), sy = std::sin(p[3]), cp = std::cos(p[4]), sp = std::sin(p[4]), cr = std::cos(p[5]), sr = std::sin(p[5]);
    const float right[3] = {cy, 0, sy}, back[3] = {-sy * cp, -sp, cy * cp}, up[3] = {-sy * sp, cp, cy * sp};
    for (int k = 0; k < 3; k++) {
        m[k * 4] = cr * right[k] - sr * up[k]; m[k * 4 + 1] = sr * right[k] + cr * up[k]; m[k * 4 + 2] = back[k]; m[k * 4 + 3] = p[k];
    }
}
static void invert(const float a[12], float o[12]) {
    for (int r = 0; r < 3; r++) {
        for (int c = 0; c < 3; c++) o[r * 4 + c] = a[c * 4 + r];
        o[r * 4 + 3] = -(a[r] * a[3] + a[4 + r] * a[7] + a[8 + r] * a[11]);
    }
}

// The first-person weapon's triangles in view space (units): "texture x y z" per corner. The grip and muzzle positions
// of the VR weapon table (port/src/vr.cpp) are read off plots of these.
static void write_guns(const gx::GpuFrame& f, const std::string& path) {
    FILE* o = fopen(path.c_str(), "w");
    if (!o) return;
    for (const gx::GpuCmd& c : f.cmds) {
        if (c.type != gx::GpuCmd::DRAW) continue;
        const gx::GpuState& st = f.states[c.state];
        if (st.ortho || std::fabs(st.vp[0]) <= 300 || std::fabs(st.vp[1]) <= 200 || st.vp[5] >= 8388608.f) continue;
        const gx::Texture* t = st.cfg.stages && st.cfg.st[0].tex_enabled ? st.cfg.tex[st.cfg.st[0].texmap & 7] : nullptr;
        for (uint32_t i = 0; i < c.idx_count; i++) {
            float q[4];
            memcpy(q, f.vtx.data() + c.vtx_off + size_t(f.idx[c.idx_first + i]) * c.stride, 16);
            const float z = -q[3];
            fprintf(o, "%llu %.4f %.4f %.4f\n", (unsigned long long)(t ? t->id : 0), (q[0] - st.proj[1] * z) / st.proj[0], (q[1] - st.proj[3] * z) / st.proj[2], z);
        }
    }
    fclose(o);
}

// --demo: a made-up gameplay frame (needs no game): a red box 2 units ahead over a checkered floor, a blue "gun" and a
// green HUD bar.
static std::unique_ptr<gx::GpuFrame> demo_frame() {
    auto f = std::make_unique<gx::GpuFrame>();
    auto t = std::make_shared<gx::Texture>();
    t->w = t->h = 64; t->id = 1;
    for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) t->rgba.push_back((x ^ y) & 8 ? 0xFFFFFFFFu : 0xFFA0A0A0u);
    f->textures.push_back(t);
    auto state = [&](bool ortho, bool gun, bool blend) {
        gx::GpuState st;
        memset(static_cast<void*>(&st), 0, sizeof(st));
        gx::DrawCfg& c = st.cfg;
        c.stages = c.ntex = 1;
        gx::StageCfg& s = c.st[0];
        s.cenv = 15u << 12 | 8u << 8 | 10u << 4 | 15u | 1u << 19;             // texture * vertex color
        s.aenv = 7u << 13 | 4u << 10 | 5u << 7 | 7u << 4 | 1u << 19;
        s.tex_enabled = true;
        for (int i = 0; i < 4; i++) s.swap_ras[i] = s.swap_tex[i] = i;
        c.tex[0] = t.get();
        c.wrap_s[0] = c.wrap_t[0] = 1; c.linear[0] = true; c.min_filter[0] = 4; c.su_s[0] = c.su_t[0] = 64;
        c.atest_always = true;
        c.z_enable = c.z_update = !ortho; c.z_func = 3;
        c.blend = 0x18 | (blend ? 1u | 4u << 8 | 5u << 5 : 0u);
        c.scissor_x1 = 639; c.scissor_y1 = 447;
        const float zs = gun ? 800000.f : 16777215.f, vp[6] = {320, -224, zs, 662, 566, zs};
        memcpy(st.vp, vp, sizeof(vp));
        const float n = 0.1f, r = 4000.f, persp[6] = {1, 0, 1.333f, 0, -n / (r - n), -r * n / (r - n)}, flat[6] = {1, 0, 1, 0, 1, 0};
        memcpy(st.proj, ortho ? flat : persp, sizeof(persp));
        st.ortho = ortho;
        f->states.push_back(st);
    };
    auto quad = [&](uint32_t si, const float p[4][3], uint32_t color, float uv) {
        const gx::GpuState& st = f->states[si];
        gx::GpuCmd c{};
        c.type = gx::GpuCmd::DRAW;
        c.state = si; c.vtx_off = uint32_t(f->vtx.size()); c.stride = 36; c.ntex = 1; c.vcount = 4;
        c.idx_first = uint32_t(f->idx.size()); c.idx_count = 6;
        for (int i = 0; i < 4; i++) {
            float v[9];
            if (st.ortho) { v[0] = p[i][0]; v[1] = p[i][1]; v[2] = p[i][2]; v[3] = 1; }
            else { v[0] = p[i][0] * st.proj[0]; v[1] = p[i][1] * st.proj[2]; v[2] = p[i][2] * st.proj[4] + st.proj[5]; v[3] = -p[i][2]; }
            memcpy(&v[4], &color, 4); memcpy(&v[5], &color, 4);
            v[6] = i == 1 || i == 2 ? uv : 0.f; v[7] = i >= 2 ? uv : 0.f; v[8] = 1;
            const uint8_t* b = reinterpret_cast<const uint8_t*>(v);
            f->vtx.insert(f->vtx.end(), b, b + 36);
        }
        for (uint32_t k : {0u, 1u, 2u, 0u, 2u, 3u}) f->idx.push_back(k);
        f->cmds.push_back(c);
    };
    gx::GpuCmd clear{};
    clear.type = gx::GpuCmd::CLEAR; clear.w = 640; clear.h = 448; clear.color = 0xFF402010; clear.z = 0xFFFFFF; clear.cu = clear.au = clear.zu = true;
    f->cmds.push_back(clear);
    state(false, false, false); state(false, true, false); state(true, false, true);
    const float floor[4][3] = {{-20, -1, -0.5f}, {20, -1, -0.5f}, {20, -1, -40}, {-20, -1, -40}};
    const float box[4][3] = {{-0.4f, -0.4f, -2}, {0.4f, -0.4f, -2}, {0.4f, 0.4f, -2}, {-0.4f, 0.4f, -2}};
    const float gun[4][3] = {{0.15f, -0.3f, -0.5f}, {0.25f, -0.3f, -0.5f}, {0.25f, -0.2f, -0.6f}, {0.15f, -0.2f, -0.6f}};
    const float bar[4][3] = {{-0.9f, -0.9f, -0.5f}, {-0.4f, -0.9f, -0.5f}, {-0.4f, -0.8f, -0.5f}, {-0.9f, -0.8f, -0.5f}};
    quad(0, floor, 0xFFB0B0B0, 20); quad(0, box, 0xFF0000FF, 1); quad(1, gun, 0xFFFF0000, 1); quad(2, bar, 0xFF00FF00, 1);
    gx::GpuCmd show{};
    show.type = gx::GpuCmd::COPY_XFB; show.w = 640; show.h = 448;
    f->cmds.push_back(show);
    f->vr.valid = true; f->vr.weapon = 1;
    f->vr.cam[0] = f->vr.cam[5] = f->vr.cam[10] = 1;
    return f;
}
// Share of the picture where one color (0 red, 1 green, 2 blue) dominates, and the middle of it (0..1).
struct Blob { float share = 0, x = 0, y = 0; };
static Blob find_blob(const std::vector<uint32_t>& px, int w, int h, int ch) {
    Blob b;
    size_t n = 0;
    double sx = 0, sy = 0;
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const uint32_t c = px[size_t(y) * size_t(w) + size_t(x)];
        const int v = int(c >> (8 * ch) & 255), a = int(c >> (8 * ((ch + 1) % 3)) & 255), d = int(c >> (8 * ((ch + 2) % 3)) & 255);
        if (v > 100 && v > 2 * a && v > 2 * d) { n++; sx += x; sy += y; }
    }
    if (n) b = {float(n) / float(w) / float(h), float(sx / double(n)) / float(w), float(sy / double(n)) / float(h)};
    return b;
}
static int g_failed = 0;
static void check(const char* what, bool ok, float got) { printf("%s %s (%.4f)\n", ok ? "ok    " : "FAILED", what, got); g_failed += !ok; }

int main(int argc, char** argv) {
    std::string in, out;
    int scale = 2, msaa = 1, eye = 1024, repeat = 1, skip_vr = 0;
    bool demo = false, foveate = false, scope = false, guns = false;
    float head[6] = {}, gun[6] = {0.2f, -0.25f, -0.4f, 0, 0, 0};
    VkrInit init;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&] { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--scale") scale = atoi(next());
        else if (a == "--msaa") msaa = atoi(next());
        else if (a == "--eye") eye = atoi(next());
        else if (a == "--repeat") repeat = atoi(next());
        else if (a == "--device") init.device_index = atoi(next());
        else if (a == "--cache") init.cache_dir = next();
        else if (a == "--demo") demo = init.sync_pipelines = true;
        else if (a == "--sync") init.sync_pipelines = true;
        else if (a == "--foveate") foveate = true;
        else if (a == "--scope") scope = true;
        else if (a == "--guns") guns = true;
        else if (a == "--flat-only") skip_vr = 1;
        else if (a == "--head") sscanf(next(), "%f:%f:%f:%f:%f:%f", head, head + 1, head + 2, head + 3, head + 4, head + 5);
        else if (a == "--gun") sscanf(next(), "%f:%f:%f:%f:%f", gun, gun + 1, gun + 2, gun + 3, gun + 4);
        else if (in.empty() && !demo) in = a;
        else out = a;
    }
    if ((in.empty() && !demo) || out.empty()) { fprintf(stderr, "usage: vk-replay <capture dir> <out dir> [options]\n"); return 2; }
    std::string err;
    if (!vkr_init(init, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    VkrSettings set;
    set.sx = set.sy = scale; set.msaa = msaa;
    vkr_set(set);
    std::vector<std::string> files;
    if (demo) { files.push_back(""); std::filesystem::create_directories(out); }
    else for (auto& e : std::filesystem::directory_iterator(in)) files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    VkrImage eyes = vkr_make_image(eye, eye, 2, VK_FORMAT_R8G8B8A8_UNORM), hud = vkr_make_image(1280, 960, 1, VK_FORMAT_R8G8B8A8_UNORM),
             lens = vkr_make_image(512, 512, 1, VK_FORMAT_R8G8B8A8_UNORM);
    for (size_t n = 0; n < files.size(); n++) {
        auto f = demo ? demo_frame() : gx::gpu_load_captured_frame(files[n], err);
        if (!f) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        VrFrameTag tag = f->vr;
        if (guns) { char g[64]; snprintf(g, sizeof(g), "/guns_%05zu.txt", n); write_guns(*f, out + g); }
        double cpu = 0, trace_ms = 0;
        int cpu_n = 0;
        vkr_begin();
        vkr_set_frame(std::move(f));
        vkr_draw_flat();
        vkr_end();
        std::vector<uint32_t> px;
        int w, h;
        char name[64];
        snprintf(name, sizeof(name), "/out_%05zu.ppm", n);
        const bool flat_ok = vkr_read_flat(px, w, h);
        if (flat_ok) write_ppm(out + name, px, w, h);
        if (demo) {
            const Blob r = flat_ok ? find_blob(px, w, h, 0) : Blob{}, g = flat_ok ? find_blob(px, w, h, 1) : Blob{};
            check("window: box in the middle", std::fabs(r.x - .5f) < .01f && std::fabs(r.y - .5f) < .01f, r.x);
            check("window: size of the box", std::fabs(r.share - .2f * .2667f) < .01f, r.share);
            check("window: HUD bar", std::fabs(g.x - .175f) < .01f && std::fabs(g.y - .925f) < .01f, g.x);
        }
        printf("frame %zu: %s weapon %d%s", n, tag.valid ? "gameplay" : "flat", tag.weapon, tag.dual ? " (two)" : "");
        if (tag.valid && !skip_vr) {
            VkrEyes e;
            e.w = e.h = eye; e.msaa = msaa;
            float hm[12];
            pose(head, hm);
            const float ident[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
            memcpy(e.scene, ident, 48); memcpy(e.cockpit, ident, 48);
            for (int k = 0; k < 2; k++) {
                float em[12];
                memcpy(em, hm, 48);
                for (int r = 0; r < 3; r++) em[r * 4 + 3] += hm[r * 4] * (k ? 0.038f : -0.038f);  // 64 mm apart at 1.2 units per metre
                invert(em, e.eye[k]);
                const float t[4] = {k ? -0.9f : -1.1f, k ? 1.1f : 0.9f, 1.0f, -1.0f};
                memcpy(e.tan[k], t, 16);
                e.gaze[k][0] = k ? 0.1f : -0.1f;
                float g[6];
                memcpy(g, gun, sizeof(g));
                if (!k) g[0] = -g[0];
                pose(g, e.gun[k]);
                e.laser[k].on = k == 1 || tag.dual;
                for (int r = 0; r < 3; r++) { e.laser[k].pos[r] = e.gun[k][r * 4 + 3]; e.laser[k].dir[r] = -e.gun[k][r * 4 + 2]; }
                const auto t0 = std::chrono::steady_clock::now();
                e.laser[k].length = vkr_trace(e.laser[k].pos, e.laser[k].dir, 120);  // (the game's view is the tracking space here)
                e.laser[k].hit = e.laser[k].length < 120;
                trace_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            e.weapon = true;
            e.foveate = foveate;
            VkrMesh mesh[2];
            if (demo) {  // two glowing squares over the box: a dark one covers the left half of a bright one further away
                struct { int16_t pos[4]; int8_t nrm[4]; uint8_t col[4]; } v[8];
                for (int i = 0; i < 8; i++) {
                    const bool near = i >= 4;
                    const float x = (i & 1 ? (near ? 0.f : .1f) : -.1f), y = .55f + (i & 2 ? .1f : -.1f), z = near ? -.9f : -1.f;
                    v[i] = {{int16_t(x * 8191), int16_t(y * 8191), int16_t(z * 8191), 32767}, {0, 0, 127, -91}, {uint8_t(near ? 40 : 255), uint8_t(near ? 40 : 255), uint8_t(near ? 40 : 255), 170}};
                }
                const uint32_t ix[12] = {4, 5, 6, 5, 7, 6, 0, 1, 2, 1, 3, 2};
                vkr_set_meshes(v, sizeof(v), ix, 12);
                for (int i = 0; i < 2; i++) { mesh[i].first = uint32_t(i) * 6; mesh[i].count = 6; memcpy(mesh[i].place, ident, 48); }
                e.meshes = mesh; e.nmeshes = 2;
                check("aim beam: ends at the box", e.laser[1].hit && std::fabs(e.laser[1].length - 1.6f) < .01f, e.laser[1].length);
            }
            e.dst = eyes.image; e.dst_view = eyes.view; e.dst_format = eyes.format;
            VkrQuad q[2];
            float c0[3] = {0.0f, 0.1f, -0.5f};
            for (auto& k : q) { memcpy(k.center, c0, 12); k.right[0] = 0.05f; k.right[1] = k.right[2] = 0; k.up[1] = 0.05f; k.up[0] = k.up[2] = 0; }
            q[0].round = 1; q[0].color[0] = 0.1f; q[0].color[1] = 0.1f; q[0].color[2] = 0.15f; q[0].color[3] = 0.6f;
            q[1].round = 1.85f; q[1].arc = 0.7f; q[1].color[0] = 0.3f; q[1].color[2] = 0.2f;
            e.quads = q; e.nquads = scope ? 0 : 2;
            VkrPanel p;
            p.w = 1280; p.h = 960; p.dst = hud.image; p.dst_view = hud.view; p.dst_format = hud.format;
            VkrPanel l;
            l.scope = true; l.w = l.h = 512; l.dst = lens.image; l.dst_view = lens.view; l.dst_format = lens.format;
            const float lt[4] = {-0.15f, 0.15f, 0.15f, -0.15f};
            memcpy(l.tan, lt, 16); memcpy(l.view, ident, 48);
            if (scope) {  // glass over the middle of the box, showing it five times as large
                e.lens.on = true; e.lens.center[2] = -.35f; e.lens.right[0] = e.lens.up[1] = .03f;
                for (int i = 0; i < 4; i++) l.tan[i] = (i == 0 || i == 3 ? -1.f : 1.f) * e.lens.edge / 5;
            }
            double ms; int gn;
            vkr_take_gpu_time(ms, gn);
            for (int r = 0; r < repeat; r++) {
                auto t0 = std::chrono::steady_clock::now();
                vkr_begin();
                auto t1 = std::chrono::steady_clock::now();
                if (scope) vkr_draw_panel(l);
                vkr_draw_eyes(e);
                vkr_draw_panel(p);
                vkr_end();
                cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                cpu_n++;
                (void)t0;
            }
            for (int k = 0; k < 2; k++) {
                snprintf(name, sizeof(name), "/eye_%05zu_%c.ppm", n, k ? 'r' : 'l');
                const bool got = vkr_read_image(eyes, k, px);
                if (got) write_ppm(out + name, px, eye, eye);
                if (demo) {  // the box is straight ahead of the head's middle: 38 mm * 1.2 units to the side of each eye, 2 away
                    const Blob r = got ? find_blob(px, eye, eye, 0) : Blob{}, b = got ? find_blob(px, eye, eye, 2) : Blob{}, g = got ? find_blob(px, eye, eye, 1) : Blob{};
                    const float x = (k ? -.019f : .019f) * .5f + (k ? .45f : .55f);
                    check(k ? "right eye: box" : "left eye: box", std::fabs(r.x - x) < .004f && std::fabs(r.y - .5f) < .02f, r.x - x);
                    check(k ? "right eye: size" : "left eye: size", std::fabs(r.share - .04f) < .006f, r.share);
                    check(k ? "right eye: gun" : "left eye: gun", b.share > .0005f, b.share);
                    auto at = [&](float x, float y, float z) {  // the picture where a point of the room is, and its neighbors
                        const float *m = e.eye[k], *t = e.tan[k];
                        const float vx = m[0] * x + m[1] * y + m[2] * z + m[3], vy = m[4] * x + m[5] * y + m[6] * z + m[7], vz = -(m[8] * x + m[9] * y + m[10] * z + m[11]);
                        const int cx = int((vx / vz - t[0]) / (t[1] - t[0]) * float(eye)), cy = int((t[2] - vy / vz) / (t[2] - t[3]) * float(eye));
                        std::vector<uint32_t> c;
                        for (int j = -2; j <= 2; j++) for (int i = -2; i <= 2; i++) if (got && cx + i >= 0 && cx + i < eye && cy + j >= 0 && cy + j < eye) c.push_back(px[size_t(cy + j) * size_t(eye) + size_t(cx + i)]);
                        return c;
                    };
                    int red = -255, bright = 255, dark = 0;
                    for (uint32_t c : at(.2f, -.25f, -1.1f)) red = std::max(red, int(c & 255) - int(c >> 8 & 255));
                    for (uint32_t c : at(.05f, .55f, -1)) bright = std::min(bright, int(c & 255));
                    for (uint32_t c : at(-.05f, .55f, -.9f)) dark = std::max(dark, int(c & 255));
                    check(k ? "right eye: aim beam" : "left eye: aim beam", red > 60, float(red));
                    check(k ? "right eye: models" : "left eye: models", bright > 200 && bright < 255 + 1 && dark > 0 && dark < 100, float(bright - dark));
                    if (scope) {
                        int rim = 255, in = 0;
                        for (uint32_t c : at(0, .0294f, -.35f)) rim = std::min(rim, int(c & 255));
                        for (uint32_t c : at(.015f, .015f, -.35f)) in = std::max(in, int(c & 255) - int(c >> 8 & 255));
                        check(k ? "right eye: scope" : "left eye: scope", in > 60 && rim < 60, float(in - rim));
                    }
                    // green: only the wheel's ring above the middle, not the HUD bar at the bottom left
                    check(k ? "right eye: wheel, no HUD" : "left eye: wheel, no HUD", scope ? g.share == 0 : g.share > .0005f && std::fabs(g.y - .4f) < .03f, g.y);
                }
            }
            snprintf(name, sizeof(name), "/hud_%05zu.ppm", n);
            const bool got = vkr_read_image(hud, 0, px);
            if (demo) {
                const Blob g = got ? find_blob(px, 1280, 960, 1) : Blob{}, r = got ? find_blob(px, 1280, 960, 0) : Blob{};
                check("HUD layer: bar", std::fabs(g.x - .175f) < .01f && std::fabs(g.y - .925f) < .01f, g.x);
                check("HUD layer: nothing else", r.share == 0 && got && px[0] == 0, r.share);
            }
            if (got) write_ppm(out + name, px, 1280, 960, true);
            snprintf(name, sizeof(name), "/lens_%05zu.ppm", n);
            if (scope && vkr_read_image(lens, 0, px)) write_ppm(out + name, px, 512, 512, true);
            vkr_take_gpu_time(ms, gn);
            printf("  both eyes + HUD: CPU %.2f ms, GPU %.2f ms, aim lasers %.2f ms", cpu / cpu_n, gn ? ms / gn : 0.0, trace_ms);
        }
        printf("\n");
    }
    auto st = vkr_stats();
    printf("%llu draws, %llu copies, %llu reinterpretations, %llu images\n", (unsigned long long)st.draws, (unsigned long long)st.tex_copies,
           (unsigned long long)st.reinterpretations, (unsigned long long)st.render_targets);
    printf("%s\n", vkr_info().c_str());
    vkr_shutdown();
    return g_failed ? 1 : 0;
}
