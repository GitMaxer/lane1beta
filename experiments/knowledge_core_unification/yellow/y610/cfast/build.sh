#!/bin/bash
set -eu
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
INC="$($PYTHON -c 'import sysconfig; print(sysconfig.get_path("include"))')"
EXT="$($PYTHON -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
gcc -O3 -shared -fPIC -Wall -Wextra -Wno-deprecated-declarations -I"$INC" canonical.c -lcrypto -o "_canonical$EXT"
