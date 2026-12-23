#include "cabin.h"

#ifdef SSNE_VULKAN
#include <cstring>
#include <string>
#include <vector>

#include "cabins_bin.h"
#include "ssne/gx_vk.h"

// The file (little endian): "SSCB", version, models, parts, vertices, indices; per model name[16], light[3], first part,
// parts; per part name[16], pivot[12], first index, indices; the vertices (position / 4 as 4 x snorm16; normal and gloss
// (< 0: glows) as snorm8; color and baked light / 1.5 as unorm8); the indices (32 bit).
namespace port::cabin {
namespace {
struct FileModel { char name[16]; float light[3]; uint32_t first, count; };
struct FilePart { char name[16]; float pivot[12]; uint32_t first, count; };
struct Named { std::string name; Model m; };
std::vector<std::string> g_names;
std::vector<Part> g_parts;
std::vector<Named> g_models;
int g_state = 0;                 // 1: loaded, -1: unusable
}

bool load() {
    if (g_state) return g_state > 0;
    g_state = -1;
    const uint8_t* p = cabins_bin;
    uint32_t h[6];
    if (sizeof(cabins_bin) < sizeof(h)) return false;
    memcpy(h, p, sizeof(h));
    const size_t models = sizeof(h), parts = models + sizeof(FileModel) * h[2], vtx = parts + sizeof(FilePart) * h[3], idx = vtx + size_t(16) * h[4];
    if (memcmp(p, "SSCB", 4) || h[1] != 1 || idx + size_t(4) * h[5] != sizeof(cabins_bin)) return false;
    g_names.resize(h[3]); g_parts.resize(h[3]);
    g_models.clear();
    for (uint32_t i = 0; i < h[3]; i++) {
        FilePart f;
        memcpy(&f, p + parts + sizeof(f) * i, sizeof(f));
        f.name[15] = 0;
        g_names[i] = f.name;
        g_parts[i].name = g_names[i].c_str();
        memcpy(g_parts[i].pivot, f.pivot, sizeof(f.pivot));
        g_parts[i].first = f.first; g_parts[i].count = f.count;
    }
    for (uint32_t i = 0; i < h[2]; i++) {
        FileModel f;
        memcpy(&f, p + models + sizeof(f) * i, sizeof(f));
        f.name[15] = 0;
        if (f.first + f.count > h[3]) return false;
        Named n{f.name, {g_parts.data() + f.first, int(f.count), {f.light[0], f.light[1], f.light[2]}}};
        g_models.push_back(n);
    }
    std::vector<uint32_t> ix(h[5]);
    memcpy(ix.data(), p + idx, ix.size() * 4);
    ssne::vkr_set_meshes(p + vtx, size_t(16) * h[4], ix.data(), ix.size());
    g_state = 1;
    return true;
}
void forget() { if (g_state > 0) g_state = 0; }

const Model& model(const char* name) {
    static const Model none;
    for (const Named& n : g_models) if (n.name == name) return n.m;
    return none;
}
const Part* part(const Model& m, const char* name) {
    for (int i = 0; i < m.count; i++) if (!strcmp(m.parts[i].name, name)) return &m.parts[i];
    return nullptr;
}

} // namespace port::cabin
#endif
