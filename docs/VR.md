# VR

The game runs in a headset through OpenXR, drawn by the Vulkan renderer. Start it with `--vr` (or tick **Play in VR** in
F12 > VR), with SteamVR, Monado or WiVRn running. `--no-vr` turns it off for one run. Without a headset the game waits up
to ten seconds and then plays in the window.

## Controls

No keyboard is needed.

| Control | In the level | In menus |
|---|---|---|
| Trigger, weapon hand | Fire | Select, skip films |
| Trigger, other hand | Zoom / reload / ammo type; with a gun in each hand: fire too | Select |
| Grips | Jump (Index: only with A) | Back |
| Free hand's grip, in front of the weapon | Hold the weapon with both hands | |
| Left stick | Walk, drive | Move |
| Right stick | Turn; up / down: previous / next weapon | |
| Wheel button, held | Weapon wheel | X (left), Y (right); also a stick pressed |
| Menu button | Pause; held: VR options | Back to the game |
| Both sticks pressed (Vive: both grips and the left trackpad) | Recenter | |
| Stick pressed and tilted | Left: D-pad, right: C-stick | same |

The buttons shown on screen are those of your controllers. The settings (F12 > VR > Controls) list them all.

The weapon goes to the hand whose wheel you picked it with. With both hands on it, it points along the line between them.
The chainsaw and the bomb are held normally, and so are the pistols and Uzis.

In the wheel, point, reach or tilt the stick, then let go. Below the weapons are NETRICSA, the game menu, quick save, quick
load and the VR options. In the options, point and pull the trigger; the sticks scroll and a grip is the right button.

| Controller | Zoom / reload | Use | Wheel | Menu |
|---|---|---|---|---|
| Touch, Pico, Reverb | X | A | Y / B | left menu |
| Steam Frame | D-pad down or X | A | D-pad left / B (NETRICSA: Y) | View or Menu |
| Index | left A | right B (jump: right A) | press a trackpad | left B |
| Vive | other trigger | right menu | press a trackpad | left menu |
| Windows Mixed Reality | other trigger | left menu | press a trackpad | right menu |

Guns have an aim laser that ends where the shot lands, and a readout with the ammunition left. Health and ammunition are on
the wrists: hold an arm across your chest to read them. The sniper rifle's
scope shows a live, magnified picture on its glass: bring it to your eye to look through it, the red point is where the shot
goes. The zoom button switches between normal, double and half magnification. If a gun does not sit right in your hand, move it under "Position of each weapon".

### Vehicles

You sit in the driver's seat, in a cabin with working controls. Hold a grip near one to take it; let go and it springs back.

| Vehicle | Controls |
|---|---|
| Jeep | Steering wheel, with one or both hands. Left stick: gas and brake. The speedometer and the health dial work. |
| Submarine | Control stick: push to dive, pull to climb, lean or twist to turn. Throttle at the left: stays where you leave it. |

The thumbsticks drive too, and the triggers fire. Both sticks pressed puts your head back at the seat. "Sit in the driver's
seat of vehicles" turns the cabins off and brings the game's outside camera back.

"Keep the horizon level" stops the seat from leaning with the vehicle. "Smooth vehicle motion" moves you at the headset's
rate in between the game's 60 frames a second.

### Menus, split screen

The level stays around you, darkened, while the game is paused. Films, the main menu and split screen are shown on a large
screen. In split screen the left stick walks, the right one looks, and the wheel buttons change weapons.

If you close the game from the headset's own menu, your place is saved first: F12 > Save states > "When the headset closed
the game". Putting the headset on recenters the view.

"Pause in the background" (F12 settings, on by default) also pauses the game while the headset is off or its system menu
is open.

## Rendering

- Both eyes are drawn in one pass (`VK_KHR_multiview`).
- Foveated rendering uses the fragment shading rate. With eye tracking (`XR_EXT_eye_gaze_interaction`) the sharp area
  follows the gaze (in the middle while the eyes are lost); "Always" keeps it in the middle on headsets without it.
- Steam Frame, streamed: the game runs on the PC through SteamVR like with any headset. Native: the ARM64 Linux build starts
  in VR with the lighter "standalone headset" settings (see "Linux on ARM64" in [BUILDING.md](BUILDING.md)).

## Code

| File | |
|---|---|
| `port/src/xr.cpp` | OpenXR: runtime, session, swapchains, controller bindings |
| `port/src/vr.cpp` | Player tracking, input, weapon wheel, driving, HUD, menus, scope |
| `port/src/vr_prompts.h` | Button prompts and menu buttons of each controller |
| `port/src/cabin.cpp` | The cabins and gloves (`port/models/cabins.bin`, built into the program) |
| `tools/blender/vehicle_cabins.py` | Models them and bakes their light: `blender -b --factory-startup -P tools/blender/vehicle_cabins.py -- port/models/cabins.bin` |
| `port/src/video.cpp` | One interface over the OpenGL and Vulkan renderers |
| `runtime/src/gx/gx_vk*.cpp` | Vulkan renderer |
| `runtime/src/hle.cpp` | Game hooks: aim, look, walking, shots |

For testing without a headset, use Monado's remote or simulated driver. `SSNE_VR_SHOTS=T1,T2` saves both eyes at those
seconds, `SSNE_VR_TRACE=1` logs every change of the game's buttons, `SSNE_VR_EYE_SCALE` scales the eye
images, `SSNE_VR_CONTROLLER=touch_controller` (or another OpenXR profile's name) shows another controller's prompts and `SSNE_VR_EXIT_AT=T`
closes the game as the headset's menu does.
