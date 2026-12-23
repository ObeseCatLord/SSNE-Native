// Models for driving in VR: the vehicles' cabins with their controls, and the driver's hands (port/models/cabins.bin,
// made by tools/blender/vehicle_cabins.py).
#pragma once
#include <cstdint>

namespace port::cabin {

struct Part {
    const char* name;            // "body", or a moving part: "wheel", "stick", "throttle", "speed", ...
    float pivot[12];             // part -> model (3x4, row-major; right, up, back)
    uint32_t first, count;       // indices, for ssne::VkrMesh
};
struct Model { const Part* parts = nullptr; int count = 0; float light[3] = {1, 1, 1}; };

bool load();                     // hands the models to the renderer (Vulkan ready), once; false: none
void forget();                   // the renderer was shut down
const Model& model(const char* name);              // "jeep", "submarine", "hand_open", "hand_grip"
const Part* part(const Model& m, const char* name);  // null: none

} // namespace port::cabin
