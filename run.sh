#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
env_dir="${UV_PROJECT_ENVIRONMENT:-.venv-uv}"
[[ -x "$env_dir/bin/python" ]] || { echo '项目环境未安装，请运行 ./install.sh。' >&2; exit 1; }
export PATH="$(cd -- "$env_dir/bin" && pwd):$PATH"
exec "$env_dir/bin/python" -m streamlit run app.py "$@"
