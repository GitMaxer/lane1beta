#!/usr/bin/env bash
set -euo pipefail
export YELLOW_WAVES=3
exec bash "$(dirname "$0")/../y34/launch.sh" "$@"
