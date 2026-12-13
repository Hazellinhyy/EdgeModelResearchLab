#!/usr/bin/env bash
set -euo pipefail
env_dir="$(cd -- "$1" && pwd)"
for executable in git cmake; do
  command -v "$executable" >/dev/null || { echo "缺少 $executable，请安装 Xcode Command Line Tools 和 CMake。" >&2; exit 1; }
done
if [[ -x "$env_dir/bin/llama-server" ]]; then
  devices="$("$env_dir/bin/llama-server" --list-devices 2>&1)" || devices=""
  if grep -Eq 'MTL[0-9]|Metal[0-9]*:' <<< "$devices"; then exit 0; fi
fi
source_dir="$env_dir/llama.cpp-metal"
if [[ ! -d "$source_dir/.git" ]]; then
  git clone --depth 1 --branch b11429 https://github.com/ggml-org/llama.cpp.git "$source_dir"
fi
cmake -S "$source_dir" -B "$source_dir/build" -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build "$source_dir/build" --config Release --target llama-server -j "$(sysctl -n hw.logicalcpu)"
server="$source_dir/build/bin/llama-server"
"$server" --version
devices="$("$server" --list-devices 2>&1)"
printf '%s\n' "$devices"
grep -Eq 'MTL[0-9]|Metal[0-9]*:' <<< "$devices"
ln -sfn "../llama.cpp-metal/build/bin/llama-server" "$env_dir/bin/llama-server"
