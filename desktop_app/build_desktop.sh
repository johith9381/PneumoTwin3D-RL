#!/bin/bash
set -e
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

echo "=== Building Standalone Offline PneumoTwin3D Desktop App ==="
# Note: On Windows use --add-data "assets;assets" with the .spec or command below:
# pyinstaller --noconfirm --onefile --windowed --name PneumoTwin3D --add-data "assets:assets" main.py
../venv_mac/bin/pyinstaller --noconfirm PneumoTwin3D.spec
echo "Build complete -> $DIR/dist/"
