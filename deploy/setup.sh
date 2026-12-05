#!/bin/bash
# Build the deployment stack from Unitree's public repositories at pinned commits, plus the InstantTrack overlay.
#
#   bash deploy/setup.sh [DIR]          # default DIR = deploy/third_party (git-ignored)
#
# 1. clones unitreerobotics/{unitree_sdk2, unitree_rl_lab, unitree_mujoco, unitree_sdk2_python} (GitHub);
# 2. builds unitree_sdk2 into DIR/install (no sudo, nothing installed system-wide);
# 3. copies deploy/unitree_rl_lab/ over the unitree_rl_lab clone (State_InstantTrack, keyboard transitions, CMake)
#    and builds the controller g1_ctrl and the observation parity test;
# 4. creates the simulator environment DIR/simenv (Python 3.10: cyclonedds 0.10.2, unitree_sdk2py, MuJoCo,
#    ONNX Runtime) for deploy/sim2sim.py and deploy/sim_dds.py;
# 5. runs the observation parity test (C++ controller vs deploy/policy.py).
# Needs: git, cmake, g++, uv, and the Ubuntu packages libeigen3-dev libboost-program-options-dev libyaml-cpp-dev
# libspdlog-dev libfmt-dev. On the robot's aarch64 computer it downloads ONNX Runtime for aarch64.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
DIR=$(realpath -m "${1:-deploy/third_party}")
mkdir -p "$DIR"

declare -A PIN=(
  [unitree_sdk2]=b7fec60
  [unitree_rl_lab]=4960b84
  [unitree_mujoco]=1eb6642
  [unitree_sdk2_python]=814556d
)
for r in "${!PIN[@]}"; do
  if [ ! -d "$DIR/$r/.git" ]; then
    git clone -q "https://github.com/unitreerobotics/$r.git" "$DIR/$r"
  fi
  git -C "$DIR/$r" checkout -q "${PIN[$r]}"
  echo "$r @ $(git -C "$DIR/$r" log -1 --format='%h %cd' --date=short)"
done

# unitree_sdk2 -> DIR/install
cmake -S "$DIR/unitree_sdk2" -B "$DIR/unitree_sdk2/build" -DCMAKE_INSTALL_PREFIX="$DIR/install" -DBUILD_EXAMPLES=OFF > "$DIR/sdk_build.log"
cmake --build "$DIR/unitree_sdk2/build" -j"$(nproc)" >> "$DIR/sdk_build.log"
cmake --install "$DIR/unitree_sdk2/build" >> "$DIR/sdk_build.log"

# ONNX Runtime for aarch64 (unitree_rl_lab ships the x86-64 build only)
if [ "$(uname -m)" = "aarch64" ] && [ ! -d "$DIR/unitree_rl_lab/deploy/thirdparty/onnxruntime-linux-aarch64-1.22.0" ]; then
  TP="$DIR/unitree_rl_lab/deploy/thirdparty"
  URL=https://github.com/microsoft/onnxruntime/releases/download/v1.22.0/onnxruntime-linux-aarch64-1.22.0.tgz
  if ! curl -sfL "$URL" | tar -xz -C "$TP" 2>/dev/null; then
    # fallback: the library of the official manylinux aarch64 wheel, with the (architecture-independent) headers of
    # the x86-64 package that unitree_rl_lab ships
    O="$TP/onnxruntime-linux-aarch64-1.22.0"
    WHL=$(curl -sf https://pypi.org/pypi/onnxruntime/1.22.0/json | python3 -c "import json,sys; print([u['url'] for u in json.load(sys.stdin)['urls'] if 'cp310' in u['filename'] and 'aarch64' in u['filename']][0])")
    rm -rf "$O" && mkdir -p "$O/lib" && curl -sfL -o "$O/ort.whl" "$WHL" \
      && unzip -qjo "$O/ort.whl" onnxruntime/capi/libonnxruntime.so.1.22.0 -d "$O/lib" && rm "$O/ort.whl" \
      && ln -sf libonnxruntime.so.1.22.0 "$O/lib/libonnxruntime.so.1" && ln -sf libonnxruntime.so.1 "$O/lib/libonnxruntime.so" \
      && cp -r "$TP/onnxruntime-linux-x64-1.22.0/include" "$O/" \
      || { echo "Could not get ONNX Runtime 1.22 for aarch64: put it (include/, lib/) at $O and rerun"; exit 1; }
  fi
fi

# overlay + controller
cp -r "$ROOT/deploy/unitree_rl_lab/." "$DIR/unitree_rl_lab/"
G1="$DIR/unitree_rl_lab/deploy/robots/g1_29dof"
[ -f "$G1/config/config_upstream.yaml" ] || cp "$G1/config/config.yaml" "$G1/config/config_upstream.yaml"
cmake -S "$G1" -B "$G1/build" -DUNITREE_SDK_PREFIX="$DIR/install" > "$DIR/ctrl_build.log"
cmake --build "$G1/build" -j"$(nproc)" >> "$DIR/ctrl_build.log"
echo "controller: $G1/build/g1_ctrl"

# Unitree's C++ simulator (unitree_mujoco/simulate) with the official MuJoCo 3.3.6 release: MuJoCo >= 3.4 decodes
# STL meshes through plugins that unitree_mujoco does not load ("no decoder found for mesh file")
MJ="$DIR/mujoco-3.3.6"
[ -d "$MJ" ] || curl -sfL https://github.com/google-deepmind/mujoco/releases/download/3.3.6/mujoco-3.3.6-linux-$(uname -m).tar.gz | tar -xz -C "$DIR"
SIM="$DIR/unitree_mujoco/simulate"
ln -sfn "$MJ" "$SIM/mujoco"
# deploy/unitree_mujoco.patch: G1 29-DoF scene on domain 0 / lo, and an elastic band that starts with the feet on
# the ground (band_length) and lets go by itself when the controller switches to walking or policy gains
git -C "$DIR/unitree_mujoco" apply --check "$ROOT/deploy/unitree_mujoco.patch" 2>/dev/null \
  && git -C "$DIR/unitree_mujoco" apply "$ROOT/deploy/unitree_mujoco.patch"
cmake -S "$SIM" -B "$SIM/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$DIR/install/lib/cmake" \
  -DCMAKE_EXE_LINKER_FLAGS="-Wl,-rpath,$MJ/lib" > "$DIR/sim_build.log"
cmake --build "$SIM/build" -j"$(nproc)" --target unitree_mujoco >> "$DIR/sim_build.log"
echo "simulator: $SIM/build/unitree_mujoco (G1 29-DoF, domain 0, lo, self-releasing elastic band)"

# simulator environment
if [ ! -x "$DIR/simenv/bin/python" ]; then
  uv venv -q -p 3.10 "$DIR/simenv"
fi
uv pip install -q -p "$DIR/simenv/bin/python" cyclonedds==0.10.2 mujoco==3.11.0 onnxruntime==1.22.0 numpy imageio
uv pip install -q -p "$DIR/simenv/bin/python" --no-deps -e "$DIR/unitree_sdk2_python"
echo "simulator environment: $DIR/simenv"

"$DIR/simenv/bin/python" "$ROOT/deploy/test_obs_parity.py" "$G1/build/instanttrack_obs_test"
cat <<EOF

Next:
  uv run python deploy/export_scene.py                      # training scene for sim2sim --model training
  uv run python tools/export_onnx.py --robot g1_real --ckpt <ckpt> --motion <clip.csv> --out $G1/config/policy/instanttrack/<clip>.onnx
  $DIR/simenv/bin/python deploy/sim2sim.py $G1/config/policy/instanttrack/<clip>.onnx --model unitree
  $DIR/simenv/bin/python deploy/make_config.py $G1/config/policy/instanttrack/*.onnx --root $G1 --out $G1/config/config.yaml
See deploy/README.md for the DDS sim-to-sim test and the robot procedure.
EOF
