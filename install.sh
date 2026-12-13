#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ "$(uname -s)" == Darwin ]]; then
  exec ./install_macos.sh "$@"
fi
echo '一键安装当前支持 macOS；其他平台的离线推理尚未验收。' >&2
exit 2
