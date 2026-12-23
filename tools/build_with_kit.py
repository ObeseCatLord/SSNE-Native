#!/usr/bin/env python3
"""Builds the game with a release's build kit, like the launcher's Install Game, from the command line.

  build_with_kit.py <release dir> <main.dol> <out file> [--compiler C++] [--recomp ssne-recomp] [--disc G3BP9G]

It can also build for another machine, e.g. on a PC for the Steam Frame (ARM64), whose SteamOS has no C++ compiler:
unpack the Linux-aarch64 release and use an ARM64 cross compiler and this PC's own translator:

  build_with_kit.py SSNE-aarch64 game_data/sys/main.dol SSNE-aarch64/SSNE-Native-Game \\
      --compiler aarch64-linux-gnu-g++ --recomp SSNE-x86_64/build-kit/ssne-recomp

The result is made from your disc: it is only for you.
"""
import argparse, os, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("release"); ap.add_argument("dol"); ap.add_argument("out")
ap.add_argument("--compiler"); ap.add_argument("--recomp"); ap.add_argument("--disc", default="")
ap.add_argument("--test-main", help="tests: link this program with the runtime instead of the game's window")
ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
a = ap.parse_args()

kit = Path(a.release).resolve() / "build-kit"
ini = {}
for line in (kit / "kit.ini").read_text(encoding="utf-8").splitlines():
    if "=" in line and not line.lstrip().startswith("#"):
        k, v = line.split("=", 1)
        ini[k.strip()] = v.strip()
def words(key): return [w.replace("kit:", kit.as_posix() + "/") for w in ini.get(key, "").split()]

compiler = a.compiler
if not compiler:
    compiler = ini["compiler"]
    if "toolchain_dir" in ini: compiler = str(kit / ini["toolchain_dir"].replace("kit:", "") / compiler)
cxx = [compiler] + words("compiler_flags")
def run(cmd):
    r = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    if r.returncode: sys.exit("failed: %s\n%s" % (" ".join(map(str, cmd))[:600], r.stdout[-6000:]))
    return r.stdout

with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    recomp = a.recomp or words("recomp")[0]
    symbols = words("symbols." + a.disc) or words("symbols")
    run([recomp, a.dol, tmp / "gen", "--no-comments"] + ([] if a.test_main else ["--map"] + symbols))
    sources = sorted((tmp / "gen").glob("*.cpp"))
    if a.test_main: sources.append(Path(a.test_main).resolve())
    objs = [tmp / (s.stem + ".o") for s in sources]
    print("compiling %d files" % len(sources), flush=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(lambda so: run(cxx + words("cxxflags") + ["-I" + str(tmp / "gen"), "-c", so[0], "-o", so[1]]), zip(sources, objs)))
    link = []
    for w in words("link"):
        if w == "{objs}": link += objs
        elif a.test_main and ("/lib/port/" in w or "SDL2main" in w or w == "-mwindows"): continue
        else: link.append(w)
    if a.compiler and "-lGL" in link:
        # Another machine's compiler has no libGL. The game only needs its name and functions at link time.
        nm = shutil.which("nm") or "nm"
        names = set()
        for lib in list((kit / "lib").glob("*.a")) + list((kit / "lib/port").glob("*.o")):
            names |= set(re.findall(r" U (gl[A-Z]\w+)$", run([nm, "-u", lib]), re.M))
        (tmp / "gl.c").write_text("".join("void %s(void) {}\n" % n for n in sorted(names)))
        run([compiler, "-x", "c", "-shared", "-fPIC", "-Wl,-soname,libGL.so.1", tmp / "gl.c", "-o", tmp / "libGL.so"])
        link += ["-L" + str(tmp), "-static-libstdc++", "-static-libgcc"]
    run(cxx + ["-o", a.out] + link)
print("written:", a.out)
