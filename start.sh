#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
if [ "$#" -gt 0 ]; then
    exec python3 -B -X utf8 lab.py "$@"
fi
if ! python3 -B -c 'import sys, tkinter, venv; sys.exit(not (3, 12) <= sys.version_info[:2] <= (3, 14))'; then
    echo "Нужны Python 3.12–3.14 и Tkinter. Запустите sh install.sh" >&2
    exit 1
fi
if [ -z "$DISPLAY" ]; then
    echo "Окну нужен графический сеанс X11 или XWayland. Для командной строки используйте ./start.sh --help" >&2
    exit 1
fi
exec python3 -B -X utf8 launcher.py
