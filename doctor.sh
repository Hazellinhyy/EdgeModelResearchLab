#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
env_dir="${UV_PROJECT_ENVIRONMENT:-.venv-uv}"
if [[ -x "$env_dir/bin/python" ]]; then
  export PATH="$(cd -- "$env_dir/bin" && pwd):$PATH"
  exec "$env_dir/bin/python" -m scripts.runtime_tools doctor "$@"
fi
if command -v python3 >/dev/null; then
  exec python3 -m scripts.runtime_tools doctor "$@"
fi
echo '未安装 Python 或项目虚拟环境。请先运行 ./install.sh。' >&2
exit 1
