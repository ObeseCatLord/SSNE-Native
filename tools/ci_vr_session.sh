#!/bin/bash
# Starts the game's window in VR against Monado's simulated headset, without a display, headset or game (tests).
#   tools/ci_vr_session.sh <SSNE-Native-Game> <out dir>
set -e
EXE=$(realpath "$1"); mkdir -p "$2"; OUT=$(realpath "$2"); T=$(mktemp -d)
export XDG_RUNTIME_DIR=$T XDG_CONFIG_HOME=$T/config XRT_COMPOSITOR_NULL=1 XRT_NO_STDIN=1 SIMULATED_ENABLE=1 SDL_AUDIODRIVER=dummy
chmod 700 "$T"
export XR_RUNTIME_JSON=${XR_RUNTIME_JSON:-/usr/share/openxr/1/openxr_monado.json}
Xvfb :77 -screen 0 1280x720x24 > "$OUT/xvfb.log" 2>&1 & X=$!
# (older Monado versions stop when stdin isn't a pipe or terminal)
mkfifo "$T/stdin"; exec 9<> "$T/stdin"
monado-service < "$T/stdin" > "$OUT/monado.log" 2>&1 & M=$!
trap 'kill $X $M 2>/dev/null || true' EXIT
sleep 3
cp "$EXE" "$T/game"; cd "$T"
DISPLAY=:77 SSNE_VR_SHOTS=6 SSNE_SCREENSHOT=$OUT/window.bmp SSNE_SCREENSHOT_AT=9 timeout 60 ./game --vr || echo "exit $?"
cp ssne.log "$OUT/"; find . -name 'vr_*.bmp' -exec cp {} "$OUT/" \;
grep -E "ERROR|WARN" "$OUT/monado.log" | tail -n 30; cat ssne.log; ls -l "$OUT"
grep -q "Vulkan" ssne.log; if grep -q "No headset" ssne.log; then exit 1; fi; test -s "$OUT/window.bmp"; ls "$OUT"/vr_*.bmp > /dev/null
