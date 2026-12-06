# PneumoTwin 3D — Standalone Offline Desktop Application (Reviewer Edition)

**Zero-server, offline desktop GUI** pairing our calibrated **384x384 Tri-Expert Pneumothorax Ensemble (`MultiTaskUNet + DenseNet-121 + ConvNeXt-Tiny`)**, `DomainGateV2`, and **Active Spatial Localization** (exported cleanly to `ONNX Runtime`) with a hardware-clipped **PyVista / VTK 3D Thoracic Digital Twin**.

## Directory Layout
```text
desktop_app/
├── main.py               # PySide6 dark-mode split-screen reviewer dashboard
├── detector.py           # Offline ONNX inference + DICOM/MONOCHROME1 + OOD safety gate
├── digital_twin_3d.py    # PyVista / VTK procedural thoracic meshes + GPU 3-axis clipping
├── requirements.txt      # Standalone runtime & packaging dependencies
├── PneumoTwin3D.spec     # PyInstaller single-file / .app specification
├── build_desktop.sh      # One-click macOS/Linux build helper
└── assets/
    ├── samples/          # Bundled Normal, Mild PTX, and Tension PTX test CXRs
    └── models/           # Exported ONNX models + model_config_v4.json
```

## Run From Source (Offline)
```bash
cd desktop_app
../venv_mac/bin/python main.py
```

## Build Standalone Executable (`.app` on macOS / `.exe` on Windows)

### Using `.spec` (Recommended)
```bash
cd desktop_app
pyinstaller --noconfirm PneumoTwin3D.spec
```

### Direct One-Line Command
- **macOS / Linux (`--onefile --windowed`)**:
  ```bash
  pyinstaller --noconfirm --onefile --windowed --name PneumoTwin3D --add-data "assets:assets" main.py
  ```
- **Windows (`--onefile --windowed` `.exe`)**:
  ```cmd
  pyinstaller --noconfirm --onefile --windowed --name PneumoTwin3D --add-data "assets;assets" main.py
  ```
