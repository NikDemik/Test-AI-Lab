#!/bin/sh
set -eu
cd -- "$(dirname -- "$0")"
if [ "$(uname -sm)" != "Linux x86_64" ]; then
    echo "Эта сборка рассчитана на Linux x86-64." >&2
    exit 1
fi
if ! python3 -B -c 'import tkinter, ensurepip, venv' 2>/dev/null || ! command -v xdg-open >/dev/null || ! command -v gio >/dev/null; then
    echo "Нужны Python 3.12–3.14 с Tk и venv, xdg-utils и gio."
    if command -v apt-get >/dev/null; then
        echo "Команда для Ubuntu: sudo apt-get install python3 python3-tk python3-venv xdg-utils libglib2.0-bin"
        printf "Установить эти системные пакеты сейчас? [y/N] "
        read -r answer || exit 1
        case "$answer" in
            y|Y|д|Д) sudo apt-get install python3 python3-tk python3-venv xdg-utils libglib2.0-bin ;;
            *) exit 1 ;;
        esac
    else
        exit 1
    fi
fi
chmod +x ./start.sh
python3 -B -c 'import sys; sys.exit(0 if (3, 12) <= sys.version_info[:2] <= (3, 14) else "Нужен Python 3.12–3.14")'
./start.sh --help >/dev/null
python3 -B -X utf8 - <<'PY'
import os
from pathlib import Path
root = Path.cwd()
apps = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local/share") / "applications"
apps.mkdir(parents=True, exist_ok=True)
path = str(root / "start.sh")
if any(c in path for c in '\r\n'):
    raise SystemExit("Перенесите программу в папку без перевода строки в имени.")
for c in ('\\', '"', '$', chr(96)):
    path = path.replace(c, '\\' + c)
path = path.replace('\\', '\\\\').replace('%', '%%')
shortcut = apps / "test-ai-lab.desktop"
shortcut.write_text(f"""[Desktop Entry]
Type=Application
Name=Test AI Lab
Exec="{path}"
Icon=applications-science
Categories=Development;Science;
Terminal=false
""", encoding="utf-8")
print("Ярлык создан", shortcut)
PY
echo "Готово. Запустите ./start.sh или выберите Test AI Lab в меню приложений."
