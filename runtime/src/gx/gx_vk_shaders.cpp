// Shaders and pipelines of the Vulkan renderer: the game's setups (GLSL from gx_shaders.cpp, adapted for Vulkan) are
// compiled by worker threads; SPIR-V, the driver's pipeline cache and the list of pipelines met are kept on disk.
#include "ssne/file.h"
#include "gx_vk_shaders.h"

#include <glslang/Include/glslang_c_interface.h>
#include <glslang/Public/resource_limits_c.h>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#include "gx_shaders.h"
#include "ssne/runtime.h"

namespace ssne::vk {

VkPipelineLayout g_layout = VK_NULL_HANDLE;

namespace {

uint64_t fnv(const void* d, size_t n, uint64_t h = 1469598103934665603ull) {
    auto p = static_cast<const uint8_t*>(d);
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

std::string g_dir;
bool g_sync = false;
VkPipelineCache g_pcache = VK_NULL_HANDLE;
std::mutex g_mx;                      // the queue, SPIR-V cache and files
std::condition_variable g_cv;
struct Job { std::string key; Pipe* pipe; };   // pipe null: SPIR-V only
std::deque<Job> g_jobs;
std::vector<std::thread> g_workers;
bool g_quit = false;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_spirv;
FILE* g_spirv_file = nullptr;
FILE* g_pipes_file = nullptr;
std::unordered_map<std::string, std::unique_ptr<Pipe>> g_pipes;
std::atomic<int> g_todo{0}, g_done{0}, g_compiled{0};
size_t g_pcache_saved = 0;

// ---- GLSL 3.30 -> Vulkan GLSL
void sub(std::string& s, const std::string& a, const std::string& b, bool all = false) {
    for (size_t p = s.find(a); p != std::string::npos; p = s.find(a, p + b.size())) { s.replace(p, a.size(), b); if (!all) return; }
}
const char* kHeader =
    "#version 450\n#extension GL_EXT_multiview : enable\n#extension GL_EXT_scalar_block_layout : enable\n";

std::string to_vk_vs(std::string s) {
    sub(s, "#version 330 core\n", kHeader);
    sub(s, "uniform vec4 u_vp0, u_vp1;\nuniform vec2 u_efb;\n",
        "layout(set=0, binding=0, std430) uniform View { vec4 u_vp0, u_vp1, u_efb; ivec4 u_flags; vec4 u_vr[8]; };\n");
    sub(s, "uniform vec4 u_tm[24], u_pm[24], u_mat[2], u_amb[2], u_lpos[8], u_ldir[8], u_lcol[8], u_latt[16];\nuniform int u_lmask[4];\n",
        "layout(set=0, binding=1, std430) uniform Xf { vec4 u_tm[24], u_pm[24], u_mat[2], u_amb[2], u_lpos[8], u_ldir[8], u_lcol[8], u_latt[16]; int u_lmask[4]; };\n");
    sub(s, "out vec4 v_col0, v_col1;\n", "invariant gl_Position;\nlayout(location=0) out vec4 v_col0;\nlayout(location=1) out vec4 v_col1;\n");
    for (int i = 0; i < 8; i++) {
        std::string n = std::to_string(i);
        sub(s, "out vec3 v_tex" + n + ";", "layout(location=" + std::to_string(2 + i) + ") out vec3 v_tex" + n + ";");
    }
    // VR: the game's clip position becomes the eye's. x, y and w are linear in the view-space position, so one matrix
    // per view (rows, applied to x, y, w, 1) undoes the game's projection, moves the point into the eye's space and
    // projects it again. The game's own depth mapping stays, so its depth tests work as before.
    sub(s, "  vec4 p = a_pos;\n",
        "  vec4 p = a_pos;\n"
        "  if (u_flags.x != 0) { vec4 q = vec4(a_pos.xyw, 1.0); int e = gl_ViewIndex * 4;\n"
        "    p = vec4(dot(u_vr[e], q), dot(u_vr[e + 1], q), dot(u_vr[e + 2], q), dot(u_vr[e + 3], q)); }\n");
    sub(s, "pz * 2.0 - p.w, p.w)", "pz, p.w)");  // depth 0..1
    return s;
}

std::string to_vk_fs(std::string s) {
    sub(s, "#version 330 core\n", kHeader);
    sub(s, "in vec4 v_col0, v_col1;\n", "layout(location=0) in vec4 v_col0;\nlayout(location=1) in vec4 v_col1;\n");
    for (int i = 0; i < 8; i++) {
        std::string n = std::to_string(i);
        sub(s, "in vec3 v_tex" + n + ";", "layout(location=" + std::to_string(2 + i) + ") in vec3 v_tex" + n + ";");
    }
    size_t a = s.find("uniform sampler2D u_samp[8];"), b = s.find("layout(location=0, index=0)");
    if (a != std::string::npos && b != std::string::npos)
        s.replace(a, b - a,
                  "layout(set=1, binding=0) uniform sampler2DArray u_samp[8];\n"
                  "layout(set=0, binding=2, std430) uniform Pix { ivec4 u_reg[4], u_konst[4], u_aref; vec4 u_fog; ivec4 u_fogcolor, u_indmtx[6];\n"
                  "  vec2 u_stscale[16], u_texsz[8], u_su[8], u_zrange; float u_calpha; };\n"
                  "layout(constant_id=0) const bool kCover = false;\n"
                  // copies of the picture have a layer per eye; other textures have one (the layer is clamped)
                  "vec4 tex2(int m, vec2 uv) { return texture(u_samp[m], vec3(uv, float(gl_ViewIndex))); }\n");
    for (int i = 0; i < 8; i++) sub(s, "texture(u_samp[" + std::to_string(i) + "], ", "tex2(" + std::to_string(i) + ", ", true);
    sub(s, "  o_src1 = ", "  if (kCover) o_col.a = 1.0;\n  o_src1 = ");
    return s;
}

bool compile_glsl(const std::string& src, bool vertex, std::vector<uint32_t>& out, std::string& log) {
    glslang_input_t in{};
    in.language = GLSLANG_SOURCE_GLSL;
    in.stage = vertex ? GLSLANG_STAGE_VERTEX : GLSLANG_STAGE_FRAGMENT;
    in.client = GLSLANG_CLIENT_VULKAN;
    in.client_version = GLSLANG_TARGET_VULKAN_1_3;
    in.target_language = GLSLANG_TARGET_SPV;
    in.target_language_version = GLSLANG_TARGET_SPV_1_5;
    in.code = src.c_str();
    in.default_version = 450;
    in.default_profile = GLSLANG_CORE_PROFILE;
    in.messages = glslang_messages_t(GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT);
    in.resource = glslang_default_resource();
    glslang_shader_t* sh = glslang_shader_create(&in);
    bool ok = glslang_shader_preprocess(sh, &in) && glslang_shader_parse(sh, &in);
    if (!ok) log = glslang_shader_get_info_log(sh);
    if (ok) {
        glslang_program_t* pr = glslang_program_create();
        glslang_program_add_shader(pr, sh);
        ok = glslang_program_link(pr, GLSLANG_MSG_SPV_RULES_BIT | GLSLANG_MSG_VULKAN_RULES_BIT);
        if (ok) {
            glslang_program_SPIRV_generate(pr, in.stage);
            out.resize(glslang_program_SPIRV_get_size(pr));
            glslang_program_SPIRV_get(pr, out.data());
        } else log = glslang_program_get_info_log(pr);
        glslang_program_delete(pr);
    }
    glslang_shader_delete(sh);
    return ok && !out.empty();
}

// SPIR-V of a source, from the cache when it has been compiled before.
std::vector<uint32_t> spirv_for(const std::string& src, bool vertex) {
    uint64_t h = fnv(src.data(), src.size(), vertex ? 1469598103934665603ull : 0x9E3779B97F4A7C15ull);
    {
        std::lock_guard<std::mutex> l(g_mx);
        auto it = g_spirv.find(h);
        if (it != g_spirv.end()) return it->second;
    }
    std::vector<uint32_t> code;
    std::string log;
    if (!compile_glsl(src, vertex, code, log)) { log_message("[vulkan] shader error:\n" + log + "\n" + src); return {}; }
    g_compiled++;
    std::lock_guard<std::mutex> l(g_mx);
    if (g_spirv.emplace(h, code).second && g_spirv_file) {
        uint32_t n = uint32_t(code.size());
        fwrite(&h, 8, 1, g_spirv_file); fwrite(&n, 4, 1, g_spirv_file); fwrite(code.data(), 4, n, g_spirv_file);
        fflush(g_spirv_file);
    }
    return code;
}

VkShaderModule module_for(const std::vector<uint32_t>& code) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4, code.data()};
    VkShaderModule m = VK_NULL_HANDLE;
    vkCreateShaderModule(g_ctx.device, &ci, nullptr, &m);
    return m;
}

VkBlendFactor factor(uint32_t f, bool src, bool dst_alpha) {
    switch (f) {
    case 0: return VK_BLEND_FACTOR_ZERO;
    case 1: return VK_BLEND_FACTOR_ONE;
    case 2: return src ? VK_BLEND_FACTOR_DST_COLOR : VK_BLEND_FACTOR_SRC_COLOR;
    case 3: return src ? VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 4: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 5: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    case 6: return dst_alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_ONE;
    default: return dst_alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ZERO;
    }
}
const VkLogicOp kLogic[16] = {VK_LOGIC_OP_CLEAR, VK_LOGIC_OP_AND, VK_LOGIC_OP_AND_REVERSE, VK_LOGIC_OP_COPY, VK_LOGIC_OP_AND_INVERTED,
                              VK_LOGIC_OP_NO_OP, VK_LOGIC_OP_XOR, VK_LOGIC_OP_OR, VK_LOGIC_OP_NOR, VK_LOGIC_OP_EQUIVALENT, VK_LOGIC_OP_INVERT,
                              VK_LOGIC_OP_OR_REVERSE, VK_LOGIC_OP_COPY_INVERTED, VK_LOGIC_OP_OR_INVERTED, VK_LOGIC_OP_NAND, VK_LOGIC_OP_SET};

struct Build {
    std::vector<uint32_t> vs, fs;
    std::vector<VkVertexInputAttributeDescription> attrs;
    uint32_t stride = 0;
    VkPipelineColorBlendAttachmentState blend{};
    bool logic = false;
    VkLogicOp logic_op = VK_LOGIC_OP_COPY;
    int targets = 1;
    VkFormat formats[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    bool depth = true, clamp = true, cover = false, rate = false;
    uint32_t views = 0;
    int samples = 1;
};

VkPipeline create(const Build& b) {
    VkShaderModule vm = module_for(b.vs), fm = module_for(b.fs);
    VkSpecializationMapEntry me{0, 0, 4};
    VkBool32 cover = b.cover;
    VkSpecializationInfo sp{1, &me, 4, &cover};
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vm, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fm, "main", &sp}};
    VkVertexInputBindingDescription vb{0, b.stride, VK_VERTEX_INPUT_RATE_VERTEX};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = b.stride ? 1 : 0; vi.pVertexBindingDescriptions = &vb;
    vi.vertexAttributeDescriptionCount = uint32_t(b.attrs.size()); vi.pVertexAttributeDescriptions = b.attrs.data();
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, nullptr, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_FALSE};
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, nullptr, 0, 1, nullptr, 1, nullptr};
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.depthClampEnable = b.clamp;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;  // positive area in window coordinates with row 0 on top
    rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, nullptr, 0, VkSampleCountFlagBits(b.samples)};
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.maxDepthBounds = 1;
    VkPipelineColorBlendAttachmentState at[2] = {b.blend, b.blend};
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, nullptr, 0, b.logic && g_logic_op, b.logic_op, uint32_t(b.targets), at};
    const VkDynamicState dyn[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_CULL_MODE,
                                  VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP};
    VkPipelineDynamicStateCreateInfo dy{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 6, dyn};
    VkPipelineFragmentShadingRateStateCreateInfoKHR fr{VK_STRUCTURE_TYPE_PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR};
    fr.fragmentSize = {1, 1};
    fr.combinerOps[0] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_KEEP_KHR;
    fr.combinerOps[1] = VK_FRAGMENT_SHADING_RATE_COMBINER_OP_REPLACE_KHR;
    VkPipelineRenderingCreateInfo ri{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
    if (b.rate) ri.pNext = &fr;
    ri.viewMask = b.views;
    ri.colorAttachmentCount = uint32_t(b.targets); ri.pColorAttachmentFormats = b.formats;
    ri.depthAttachmentFormat = b.depth ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_UNDEFINED;
    VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, &ri};
    if (b.rate) ci.flags |= VK_PIPELINE_CREATE_RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR;
    ci.stageCount = 2; ci.pStages = st;
    ci.pVertexInputState = &vi; ci.pInputAssemblyState = &ia; ci.pViewportState = &vp; ci.pRasterizationState = &rs;
    ci.pMultisampleState = &ms; ci.pDepthStencilState = &ds; ci.pColorBlendState = &cb; ci.pDynamicState = &dy;
    ci.layout = g_layout;
    VkPipeline p = VK_NULL_HANDLE;
    VkResult r = vkCreateGraphicsPipelines(g_ctx.device, g_pcache, 1, &ci, nullptr, &p);
    if (r != VK_SUCCESS) log_message("[vulkan] pipeline creation failed (" + std::to_string(r) + ")");
    vkDestroyShaderModule(g_ctx.device, vm, nullptr);
    vkDestroyShaderModule(g_ctx.device, fm, nullptr);
    return p;
}

// Key: the shader setup, then the PipeState.
void save_cache();

void run_job(const Job& j) {
    if (j.key.empty()) { save_cache(); return; }
    PipeState ps{};
    if (j.pipe) memcpy(&ps, j.key.data() + j.key.size() - sizeof(ps), sizeof(ps));
    // (The list may come from another graphics card or driver.)
    if (j.pipe && ((ps.rate && !g_ctx.shading_rate) || ps.samples > 8 || (ps.samples & (ps.samples - 1)) ||
                   (ps.samples > 1 && !(g_limits.framebufferColorSampleCounts & g_limits.framebufferDepthSampleCounts & ps.samples)))) { j.pipe->failed = true; return; }
    std::string setup = j.pipe ? j.key.substr(0, j.key.size() - sizeof(ps)) : j.key;
    gx::DrawCfg c;
    gx::GpuVcfg vc;
    int ntex = 0;
    bool zsnap = false;
    if (!gx::decode_program_key(setup, c, ntex, zsnap, vc)) { if (j.pipe) j.pipe->failed = true; return; }
    Build b;
    b.vs = spirv_for(to_vk_vs(vc.mode == 1 ? gx::gen_vs_tl(vc) : gx::gen_vs(ntex)), true);
    b.fs = spirv_for(to_vk_fs(gx::gen_fs(c, ntex, zsnap)), false);
    if (!j.pipe) return;
    if (b.vs.empty() || b.fs.empty()) { j.pipe->failed = true; return; }
    auto attr = [&](int loc, int off, VkFormat f) { if (off >= 0) b.attrs.push_back({uint32_t(loc), 0, f, uint32_t(off)}); };
    attr(0, 0, VK_FORMAT_R32G32B32A32_SFLOAT);
    attr(1, 16, VK_FORMAT_R8G8B8A8_UNORM);
    attr(2, 20, VK_FORMAT_R8G8B8A8_UNORM);
    if (vc.mode == 1) {
        const gx::GpuVtxLayout L = gx::gpu_vtx_layout(vc.attrs);
        attr(3, L.vpos, VK_FORMAT_R32G32B32_SFLOAT); attr(4, L.vnrm, VK_FORMAT_R32G32B32_SFLOAT);
        attr(5, L.rpos, VK_FORMAT_R32G32B32_SFLOAT); attr(6, L.rnrm, VK_FORMAT_R32G32B32_SFLOAT);
        for (int i = 0; i < 8; i++) attr(7 + i, L.tc[i], VK_FORMAT_R32G32_SFLOAT);
        b.stride = L.stride;
    } else {
        for (int i = 0; i < ntex; i++) attr(3 + i, 24 + 12 * i, VK_FORMAT_R32G32B32_SFLOAT);
        b.stride = uint32_t(24 + 12 * ntex);
    }
    // blending, as apply_state (gx_gpu.cpp)
    const uint32_t bm = ps.blend;
    auto& o = b.blend;
    if (bm & 1) {
        o.blendEnable = VK_TRUE;
        if (bm & (1 << 11)) {
            o.srcColorBlendFactor = o.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
            o.colorBlendOp = VK_BLEND_OP_REVERSE_SUBTRACT;
            o.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            o.dstAlphaBlendFactor = c.const_alpha_en ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE;
            o.alphaBlendOp = c.const_alpha_en ? VK_BLEND_OP_ADD : VK_BLEND_OP_REVERSE_SUBTRACT;
        } else {
            const uint32_t sf = bm >> 8 & 7, df = bm >> 5 & 7;
            o.srcColorBlendFactor = factor(sf, true, ps.dst_alpha); o.dstColorBlendFactor = factor(df, false, ps.dst_alpha);
            o.colorBlendOp = o.alphaBlendOp = VK_BLEND_OP_ADD;
            o.srcAlphaBlendFactor = c.const_alpha_en ? VK_BLEND_FACTOR_ONE : factor(sf, true, ps.dst_alpha);
            o.dstAlphaBlendFactor = c.const_alpha_en ? VK_BLEND_FACTOR_ZERO : factor(df, false, ps.dst_alpha);
            // (color factors in the alpha equation mean the alpha of that color, in Vulkan as in OpenGL)
        }
        if (ps.panel) {  // drawn onto a transparent picture whose alpha collects how much of each pixel is covered
            o.alphaBlendOp = VK_BLEND_OP_ADD;
            const bool glow = (bm >> 5 & 7) == 1 || (bm & (1 << 11));  // additive: lights up without covering
            o.srcAlphaBlendFactor = glow ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_SRC1_ALPHA;
            o.dstAlphaBlendFactor = glow ? VK_BLEND_FACTOR_ONE : VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
        }
    } else if (bm & 2) { b.logic = true; b.logic_op = kLogic[bm >> 12 & 15]; }
    const VkColorComponentFlags rgb = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT;
    const bool cu = bm & (1 << 3), au = (bm & (1 << 4)) && ps.dst_alpha;
    o.colorWriteMask = ps.panel ? (cu ? rgb | VK_COLOR_COMPONENT_A_BIT : 0) : (cu ? rgb : 0) | (au ? VK_COLOR_COMPONENT_A_BIT : 0);
    b.cover = ps.panel;
    b.views = ps.stereo ? 3 : 0;
    b.samples = std::max<int>(1, ps.samples);
    b.rate = ps.rate;
    if (b.samples > 1 && b.logic) b.logic = g_logic_op;
    VkPipeline p = create(b);
    if (p) j.pipe->pipe.store(p, std::memory_order_release); else j.pipe->failed = true;
}

void worker() {
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> l(g_mx);
            g_cv.wait(l, [] { return g_quit || !g_jobs.empty(); });
            if (g_quit) return;
            j = std::move(g_jobs.front());
            g_jobs.pop_front();
        }
        run_job(j);
        g_done++;
    }
}

void enqueue(Job j, bool urgent) {
    {
        std::lock_guard<std::mutex> l(g_mx);
        if (urgent) g_jobs.push_front(std::move(j)); else g_jobs.push_back(std::move(j));
    }
    g_todo++;
    g_cv.notify_one();
}

std::string read_file(const std::string& path) {
    std::string t;
    if (FILE* f = open_file(path, "rb")) {
        char buf[65536];
        for (size_t n; (n = fread(buf, 1, sizeof(buf), f)) > 0;) t.append(buf, n);
        fclose(f);
    }
    return t;
}
std::unordered_map<std::string, VkPipeline> g_fixed;  // fixed_pipeline (owned by g_pipes)
constexpr const char* kPipesHeader = "ssne-vk-pipelines 1";

} // namespace

void shaders_init(const std::string& dir, bool sync) {
    g_dir = dir;
    g_sync = sync;
    g_quit = false;
    g_todo = g_done = g_compiled = 0;
    glslang_initialize_process();
    VkDescriptorSetLayout sets[2] = {g_dsl_uniforms, g_dsl_textures};
    VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 2, sets};
    vkCreatePipelineLayout(g_ctx.device, &li, nullptr, &g_layout);
    std::string pc = dir.empty() ? "" : read_file(dir + "/vk_pipelines.bin");
    VkPipelineCacheCreateInfo ci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO, nullptr, 0, pc.size(), pc.data()};
    if (vkCreatePipelineCache(g_ctx.device, &ci, nullptr, &g_pcache) != VK_SUCCESS) {
        ci.initialDataSize = 0;
        vkCreatePipelineCache(g_ctx.device, &ci, nullptr, &g_pcache);
    }
    g_pcache_saved = pc.size();
    std::vector<std::string> pipes;
    if (!dir.empty()) {
        // SPIR-V: hash, word count, words, repeated; a torn end (crash while writing) is cut off.
        std::string sp = read_file(dir + "/vk_spirv.bin");
        size_t o = 0;
        while (o + 12 <= sp.size()) {
            uint64_t h; uint32_t n;
            memcpy(&h, &sp[o], 8); memcpy(&n, &sp[o + 8], 4);
            if (n < 5 || n > (4u << 20) || o + 12 + size_t(n) * 4 > sp.size()) break;
            std::vector<uint32_t> code(n);
            memcpy(code.data(), &sp[o + 12], size_t(n) * 4);
            if (code[0] != 0x07230203) break;
            g_spirv.emplace(h, std::move(code));
            o += 12 + size_t(n) * 4;
        }
        if (o != sp.size()) { if (FILE* f = open_file((dir + "/vk_spirv.bin"), "wb")) { fwrite(sp.data(), 1, o, f); fclose(f); } }
        g_spirv_file = open_file((dir + "/vk_spirv.bin"), "ab");
        std::string text = read_file(dir + "/vk_setups.txt");
        size_t p = text.find('\n');
        const bool good = p != std::string::npos && text.substr(0, p) == kPipesHeader;
        while (good && p + 1 < text.size()) {
            size_t e = text.find('\n', p + 1);
            if (e == std::string::npos) break;
            std::string key;
            if (gx::from_hex(text.substr(p + 1, e - p - 1), key) && key.size() > sizeof(PipeState)) pipes.push_back(std::move(key));
            p = e;
        }
        g_pipes_file = open_file((dir + "/vk_setups.txt"), good ? "ab" : "wb");
        if (g_pipes_file && !good) fprintf(g_pipes_file, "%s\n", kPipesHeader);
    }
    const int cores = std::max(2, int(std::thread::hardware_concurrency()));
    if (!sync) for (int i = 0; i < std::clamp(cores / 2, 1, 6); i++) g_workers.emplace_back(worker);
    if (sync || getenv("SSNE_NO_SHADER_PREWARM")) return;
    // Pipelines of earlier sessions first, then the shaders of the setups known to occur in the game.
    for (auto& k : pipes) {
        auto& slot = g_pipes[k];
        if (slot) continue;
        slot = std::make_unique<Pipe>();
        enqueue({k, slot.get()}, false);
    }
    size_t shaders = 0;
    for (auto& k : gx::read_setups(gx::shipped_setups())) { enqueue({std::move(k), nullptr}, false); shaders++; }
    log_message("[vulkan] shaders: " + std::to_string(pipes.size()) + " pipelines from earlier sessions, " + std::to_string(shaders) +
                " setups to prepare, " + std::to_string(g_workers.size()) + " threads");
}

VkPipeline pipeline_for(const std::string& key) {
    auto it = g_pipes.find(key);
    if (it == g_pipes.end()) {
        it = g_pipes.emplace(key, std::make_unique<Pipe>()).first;
        if (g_pipes_file) { fprintf(g_pipes_file, "%s\n", gx::to_hex(key).c_str()); fflush(g_pipes_file); }
        if (g_sync) run_job({key, it->second.get()});
        else enqueue({key, it->second.get()}, true);
    }
    return it->second->pipe.load(std::memory_order_acquire);
}

VkPipeline fixed_pipeline(const FixedKey& k, const char* vs, const char* fs) {
    auto& made = g_fixed;
    std::string key(reinterpret_cast<const char*>(&k), sizeof(k));
    key.append(reinterpret_cast<const char*>(&fs), sizeof(fs));
    auto it = made.find(key);
    if (it != made.end()) return it->second;
    Build b;
    b.vs = spirv_for(std::string(kHeader) + vs, true);
    b.fs = spirv_for(std::string(kHeader) + fs, false);
    if (b.vs.empty() || b.fs.empty()) return made[key] = VK_NULL_HANDLE;
    b.targets = k.targets;
    b.formats[0] = k.format; b.formats[1] = VK_FORMAT_R8G8B8A8_UNORM;
    b.depth = k.depth; b.clamp = false; b.rate = k.rate;
    b.views = k.stereo ? 3 : 0;
    b.samples = k.samples;
    if (k.mesh) {
        b.stride = 16;
        b.attrs = {{0, 0, VK_FORMAT_R16G16B16A16_SNORM, 0}, {1, 0, VK_FORMAT_R8G8B8A8_SNORM, 8}, {2, 0, VK_FORMAT_R8G8B8A8_UNORM, 12}};
    }
    b.blend.colorWriteMask = k.mask;
    if (k.blend) {
        b.blend.blendEnable = VK_TRUE;
        b.blend.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA; b.blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        b.blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO; b.blend.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    }
    VkPipeline p = create(b);
    { std::lock_guard<std::mutex> l(g_mx); g_pipes["fixed" + key] = std::make_unique<Pipe>(); g_pipes["fixed" + key]->pipe = p; }
    return made[key] = p;
}

void shaders_progress(int& done, int& total, int& compiled) { done = g_done; total = g_todo; compiled = g_compiled; }

// The driver's cache is written when compiling has calmed down (and at the end): a crash then costs little.
void shaders_save() { if (g_workers.empty()) save_cache(); else enqueue({}, false); }  // (tens of MB: not between two frames)
namespace {
void save_cache() {
    if (g_dir.empty() || !g_pcache) return;
    size_t n = 0;
    vkGetPipelineCacheData(g_ctx.device, g_pcache, &n, nullptr);
    if (!n || n == g_pcache_saved) return;
    std::vector<uint8_t> d(n);
    if (vkGetPipelineCacheData(g_ctx.device, g_pcache, &n, d.data()) != VK_SUCCESS) return;
    const std::string path = g_dir + "/vk_pipelines.bin", tmp = path + ".tmp";
    FILE* f = open_file(tmp, "wb");
    if (!f) return;
    bool ok = fwrite(d.data(), 1, n, f) == n;
    ok = fclose(f) == 0 && ok;
    if (ok) ok = replace_file(tmp, path);
    if (!ok) remove_file(tmp);
    g_pcache_saved = n;
}
} // namespace

void shaders_shutdown() {
    {
        std::lock_guard<std::mutex> l(g_mx);
        g_quit = true;
        g_jobs.clear();
    }
    g_cv.notify_all();
    for (auto& t : g_workers) t.join();
    g_workers.clear();
    shaders_save();
    for (auto& [k, p] : g_pipes) if (VkPipeline v = p->pipe.load()) vkDestroyPipeline(g_ctx.device, v, nullptr);
    g_pipes.clear();
    g_fixed.clear();
    vkDestroyPipelineCache(g_ctx.device, g_pcache, nullptr);
    vkDestroyPipelineLayout(g_ctx.device, g_layout, nullptr);
    g_pcache = VK_NULL_HANDLE; g_layout = VK_NULL_HANDLE;
    g_spirv.clear();
    if (g_spirv_file) { fclose(g_spirv_file); g_spirv_file = nullptr; }
    if (g_pipes_file) { fclose(g_pipes_file); g_pipes_file = nullptr; }
    glslang_finalize_process();
}

} // namespace ssne::vk
