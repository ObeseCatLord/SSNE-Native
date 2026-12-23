// Draws captured frames (SSNE_GPU_CAPTURE) with the Vulkan renderer: the flat image and, for gameplay frames, both eyes
// of a simulated headset plus the HUD layer. Needs no window or headset.
//   vk-replay <capture dir> <out dir> [--scale N] [--msaa N] [--sync] [--eye SIZE] [--head X:Y:Z:YAW:PITCH:ROLL]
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

int main(int argc, char** argv) {
    std::string in, out;
    int scale = 2, msaa = 1, eye = 1024, repeat = 1, skip_vr = 0;
    bool foveate = false, scope = false, guns = false;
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
        else if (a == "--sync") init.sync_pipelines = true;
        else if (a == "--foveate") foveate = true;
        else if (a == "--scope") scope = true;
        else if (a == "--guns") guns = true;
        else if (a == "--flat-only") skip_vr = 1;
        else if (a == "--head") sscanf(next(), "%f:%f:%f:%f:%f:%f", head, head + 1, head + 2, head + 3, head + 4, head + 5);
        else if (a == "--gun") sscanf(next(), "%f:%f:%f:%f:%f", gun, gun + 1, gun + 2, gun + 3, gun + 4);
        else if (in.empty()) in = a;
        else out = a;
    }
    if (in.empty() || out.empty()) { fprintf(stderr, "usage: vk-replay <capture dir> <out dir> [options]\n"); return 2; }
    std::string err;
    if (!vkr_init(init, err)) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
    VkrSettings set;
    set.sx = set.sy = scale; set.msaa = msaa;
    vkr_set(set);
    std::vector<std::string> files;
    for (auto& e : std::filesystem::directory_iterator(in)) files.push_back(e.path().string());
    std::sort(files.begin(), files.end());
    VkrImage eyes = vkr_make_image(eye, eye, 2, VK_FORMAT_R8G8B8A8_UNORM), hud = vkr_make_image(1280, 960, 1, VK_FORMAT_R8G8B8A8_UNORM),
             lens = vkr_make_image(512, 512, 1, VK_FORMAT_R8G8B8A8_UNORM);
    for (size_t n = 0; n < files.size(); n++) {
        auto f = gx::gpu_load_captured_frame(files[n], err);
        if (!f) { fprintf(stderr, "%s\n", err.c_str()); return 1; }
        VrFrameTag tag = f->vr;
        if (guns) { char g[64]; snprintf(g, sizeof(g), "/guns_%05zu.txt", n); write_guns(*f, out + g); }
        double cpu = 0;
        int cpu_n = 0;
        vkr_begin();
        vkr_set_frame(std::move(f));
        vkr_draw_flat();
        vkr_end();
        std::vector<uint32_t> px;
        int w, h;
        char name[64];
        snprintf(name, sizeof(name), "/out_%05zu.ppm", n);
        if (vkr_read_flat(px, w, h)) write_ppm(out + name, px, w, h);
        printf("frame %zu: %s weapon %d%s", n, tag.valid ? "gameplay" : "flat", tag.weapon, tag.dual ? " (two)" : "");
        if (tag.valid && !skip_vr) {
            VkrEyes e;
            e.w = e.h = eye; e.msaa = msaa;
            float hm[12];
            pose(head, hm);
            const float ident[12] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
            memcpy(e.scene, ident, 48);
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
            }
            e.weapon = true;
            e.foveate = foveate;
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
            double ms; int gn;
            vkr_take_gpu_time(ms, gn);
            for (int r = 0; r < repeat; r++) {
                auto t0 = std::chrono::steady_clock::now();
                vkr_begin();
                auto t1 = std::chrono::steady_clock::now();
                vkr_draw_eyes(e);
                vkr_draw_panel(p);
                if (scope) vkr_draw_panel(l);
                vkr_end();
                cpu += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                cpu_n++;
                (void)t0;
            }
            for (int k = 0; k < 2; k++) {
                snprintf(name, sizeof(name), "/eye_%05zu_%c.ppm", n, k ? 'r' : 'l');
                if (vkr_read_image(eyes, k, px)) write_ppm(out + name, px, eye, eye);
            }
            snprintf(name, sizeof(name), "/hud_%05zu.ppm", n);
            if (vkr_read_image(hud, 0, px)) write_ppm(out + name, px, 1280, 960, true);
            snprintf(name, sizeof(name), "/lens_%05zu.ppm", n);
            if (scope && vkr_read_image(lens, 0, px)) write_ppm(out + name, px, 512, 512, true);
            vkr_take_gpu_time(ms, gn);
            printf("  both eyes + HUD: CPU %.2f ms, GPU %.2f ms", cpu / cpu_n, gn ? ms / gn : 0.0);
        }
        printf("\n");
    }
    auto st = vkr_stats();
    printf("%llu draws, %llu copies, %llu reinterpretations, %llu images\n", (unsigned long long)st.draws, (unsigned long long)st.tex_copies,
           (unsigned long long)st.reinterpretations, (unsigned long long)st.render_targets);
    vkr_shutdown();
    return 0;
}
