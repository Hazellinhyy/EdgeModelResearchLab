#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
on_error() {
  rc=$?
  trap - ERR
  printf '安装中断（状态 %s）\n' "$rc" >&2
  ./doctor.sh || true
  exit "$rc"
}
trap on_error ERR

engine_mode=auto
metal_mode=ask
sd_args=()
install_sd=false
groups=(--group core)
while (($#)); do
  case "$1" in
    --group)
      [[ $# -ge 2 ]] || { echo '缺少 --group 参数' >&2; exit 2; }
      case "$2" in core|benchmark|training|vision|image-generation|dev) ;; *) echo "未知依赖组：$2" >&2; exit 2;; esac
      groups+=(--group "$2"); shift 2 ;;
    --skip-engine) engine_mode=skip; shift ;;
    --build-metal) metal_mode=build; shift ;;
    --install-sd-cli) install_sd=true; shift ;;
    --sd-cli-archive)
      [[ $# -ge 2 ]] || { echo '缺少 sd-cli 压缩包路径' >&2; exit 2; }
      install_sd=true; sd_args=(--archive "$2"); shift 2 ;;
    --help) echo '用法：./install_macos.sh [--group NAME] [--skip-engine] [--build-metal] [--install-sd-cli | --sd-cli-archive ZIP]'; exit 0 ;;
    *) echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

[[ "$(uname -s)" == Darwin ]] || { echo '此安装器仅支持 macOS。' >&2; exit 2; }
macos="$(sw_vers -productVersion)"
arch="$(uname -m)"
printf 'macOS %s · %s\n' "$macos" "$arch"
[[ "${macos%%.*}" -ge 13 ]] || { echo '需要 macOS 13 或更新版本。' >&2; exit 2; }
case "$arch" in arm64|x86_64) ;; *) echo "不支持的架构：$arch" >&2; exit 2;; esac

for brew_bin in /opt/homebrew/bin/brew /usr/local/bin/brew; do
  if ! command -v brew >/dev/null && [[ -x "$brew_bin" ]]; then
    eval "$("$brew_bin" shellenv)"
  fi
done
if command -v brew >/dev/null; then brew --version; else echo 'Homebrew 未安装。安装并启用 shellenv：https://brew.sh/'; fi
if ! command -v uv >/dev/null; then
  echo '请先安装 uv：https://docs.astral.sh/uv/getting-started/installation/（也可 brew install uv）' >&2
  exit 2
fi
uv --version
uv python find 3.11 || uv python install 3.11
# A managed environment separate from any existing developer .venv.
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-.venv-uv}"
if [[ "$install_sd" == true ]]; then groups+=(--group image-generation); fi
uv sync --locked --inexact --python 3.11 "${groups[@]}"
"${UV_PROJECT_ENVIRONMENT}/bin/python" --version
"${UV_PROJECT_ENVIRONMENT}/bin/python" - <<'PY'
from lab.paths import datasets_dir, models_dir, results_dir
for path in (models_dir(), datasets_dir(), results_dir()):
    path.mkdir(parents=True, exist_ok=True)
    print(path)
PY

engine_status=0
if [[ "$engine_mode" == auto ]]; then
  server="$(PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH" "$UV_PROJECT_ENVIRONMENT/bin/python" -m scripts.runtime_tools engine-path || true)"
  if [[ -z "$server" ]]; then
    if ! command -v brew >/dev/null; then
      echo '找不到可用 llama-server。请按 https://brew.sh/ 安装 Homebrew，然后重试。' >&2
      engine_status=1
    elif brew install llama.cpp; then
      server="$(brew --prefix llama.cpp)/bin/llama-server"
    else
      echo 'Homebrew 安装 llama.cpp 失败，具体错误见上方。' >&2
      engine_status=1
    fi
  fi
  if [[ -n "$server" ]]; then
    if ! "$server" --version; then
      echo "llama-server 版本检查失败：$server" >&2
      engine_status=1
    else
      devices="$("$server" --list-devices 2>&1)" || engine_status=1
      printf '%s\n' "$devices"
      if grep -Eq 'MTL[0-9]|Metal[0-9]*:' <<< "$devices"; then
        echo 'Apple Metal 设备检测通过。'
      else
        echo '当前 llama-server 未枚举到 Metal GPU。'
        if [[ "$metal_mode" == ask && -t 0 ]]; then
          read -r -p '从固定版本源码编译 Metal llama.cpp？[y/N] ' answer || answer=n
          if [[ "$answer" == y || "$answer" == Y ]]; then metal_mode=build; fi
        fi
        if [[ "$metal_mode" == build ]]; then
          if bash scripts/build_metal.sh "$UV_PROJECT_ENVIRONMENT"; then
            engine_status=0
          else
            echo 'Metal 构建未成功，具体错误见上方。' >&2
            engine_status=1
          fi
        else
          echo '如需构建 Metal 版本，可重新运行 ./install_macos.sh --build-metal。'
        fi
      fi
    fi
  fi
fi
if [[ "$install_sd" == true ]]; then
  "$UV_PROJECT_ENVIRONMENT/bin/python" -m scripts.install_sd_cli ${sd_args[@]+"${sd_args[@]}"}
fi
./doctor.sh
if [[ "$engine_status" != 0 ]]; then
  echo 'Python 核心已安装，llama.cpp 安装或验证失败。' >&2
  exit "$engine_status"
fi
echo 'Python 核心安装成功。请运行 ./run.sh。可选引擎和数据状态见诊断报告。'
