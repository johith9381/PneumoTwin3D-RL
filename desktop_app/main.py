import os
import sys
import cv2
import numpy as np

from PySide6.QtCore import Qt, QTimer, QRect
from PySide6.QtGui import QImage, QPixmap, QPainter, QWheelEvent, QColor, QPalette, QBrush
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QGridLayout,
    QLabel,
    QPushButton,
    QComboBox,
    QSlider,
    QCheckBox,
    QFileDialog,
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QSplitter,
    QFrame,
    QMessageBox,
)
from pyvistaqt import QtInteractor

from detector import OfflinePneumoDetector, resource_path
from digital_twin_3d import ThoracicDigitalTwin3D


APPLE_LIGHT_GLOSSY_QSS = """
QMainWindow, QWidget#RootCanvas {
    background-color: #eef5fc;
    color: #0f2942;
    font-family: "Helvetica Neue", "SF Pro Display", "Segoe UI", sans-serif;
    font-size: 12px;
}
QWidget {
    color: #0f2942;
    font-family: "Helvetica Neue", "SF Pro Display", "Segoe UI", sans-serif;
}
QSplitter::handle {
    background: transparent;
    width: 8px;
}
QFrame#GlassCard {
    background-color: #ffffff;
    border: 1px solid #d5e5f6;
    border-radius: 16px;
}
QFrame#HeaderBar {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #ffffff, stop:0.55 #f0f8ff, stop:1 #ecfdf5);
    border: 1px solid #cde2f7;
    border-radius: 16px;
}
QFrame#SubPanel {
    background-color: #f4f9ff;
    border: 1px solid #dcebfa;
    border-radius: 12px;
}
QLabel#SectionTitle {
    color: #0284c7;
    font-size: 13px;
    font-weight: 700;
    background: transparent;
}
QLabel#FieldKey {
    color: #5b728c;
    font-weight: 600;
    background: transparent;
}
QLabel#FieldVal {
    color: #0f2942;
    font-weight: 700;
    background: transparent;
}
QPushButton {
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #ffffff, stop:1 #f1f6fb);
    border: 1px solid #cbd9ea;
    border-radius: 10px;
    padding: 7px 14px;
    color: #0f2942;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #e0f2fe;
    border-color: #38bdf8;
    color: #0369a1;
}
QPushButton#LoadBtn {
    background-color: #0284c7;
    border: 1px solid #0369a1;
    border-radius: 11px;
    color: #ffffff;
    font-weight: 700;
    padding: 9px 16px;
}
QPushButton#LoadBtn:hover {
    background-color: #0ea5e9;
}
QPushButton#SnapBtn {
    background-color: #e11d48;
    border: 1px solid #be123c;
    border-radius: 11px;
    color: #ffffff;
    font-weight: 700;
    padding: 9px 14px;
}
QPushButton#SnapBtn:hover {
    background-color: #f43f5e;
}
QComboBox {
    background-color: #ffffff;
    border: 1px solid #cbd9ea;
    border-radius: 10px;
    padding: 7px 12px;
    color: #0f2942;
    font-weight: 600;
}
QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #ffffff;
    color: #0f2942;
    selection-background-color: #e0f2fe;
    selection-color: #0369a1;
    border: 1px solid #bae6fd;
    border-radius: 8px;
}
QSlider::groove:horizontal {
    border: 1px solid #dbeafe;
    height: 7px;
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #dbeafe, stop:1 #ccfbf1);
    border-radius: 4px;
}
QSlider::handle:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #38bdf8, stop:1 #0284c7);
    border: 2px solid #ffffff;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 9px;
}
QCheckBox {
    spacing: 6px;
    color: #334e68;
    font-weight: 600;
    background: transparent;
}
QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 4px;
    border: 1px solid #93c5fd;
    background: #ffffff;
}
QCheckBox::indicator:checked {
    background: #0ea5e9;
    border-color: #0284c7;
}
"""


def build_pure_light_palette() -> QPalette:
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor("#f2f7fd"))
    pal.setColor(QPalette.WindowText, QColor("#0f2942"))
    pal.setColor(QPalette.Base, QColor("#ffffff"))
    pal.setColor(QPalette.AlternateBase, QColor("#f4f9ff"))
    pal.setColor(QPalette.ToolTipBase, QColor("#ffffff"))
    pal.setColor(QPalette.ToolTipText, QColor("#0f2942"))
    pal.setColor(QPalette.Text, QColor("#0f2942"))
    pal.setColor(QPalette.Button, QColor("#ffffff"))
    pal.setColor(QPalette.ButtonText, QColor("#0f2942"))
    pal.setColor(QPalette.Highlight, QColor("#0ea5e9"))
    pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    return pal


class ZoomableXrayView(QGraphicsView):
    """2D Radiograph viewport supporting wheel zoom, mouse-drag pan, and pure light clinical frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self.setRenderHint(QPainter.Antialiasing, True)
        self.setRenderHint(QPainter.SmoothPixmapTransform, True)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor("#eef5fc")))
        self.setStyleSheet("background-color: #eef5fc; border: 1px solid #cfe3f7; border-radius: 12px;")

    def set_bgr_image(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._pixmap_item.setPixmap(QPixmap.fromImage(qimg))
        self._scene.setSceneRect(0, 0, w, h)
        self.reset_zoom()

    def reset_zoom(self):
        self.resetTransform()
        if not self._pixmap_item.pixmap().isNull():
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

    def wheelEvent(self, event: QWheelEvent):
        factor = 1.15 if event.angleDelta().y() > 0 else (1.0 / 1.15)
        self.scale(factor, factor)


class _HeadlessTwinProxy:
    """State proxy used only in offscreen headless CI screenshot generation."""
    def __init__(self):
        self.slice_bounds = {"x": 2.8, "y": 1.6, "z": 2.4}
        self.last_state = {
            "pred_positive": False, "affected_side": "None", "collapse_pct": 0.0,
            "defect_zone": "Normal", "bbox_xywh": [0.20, 0.15, 0.40, 0.45],
        }
    def update_from_prediction(self, pred):
        self.last_state = {
            "pred_positive": bool(pred.get("pred_positive", False)),
            "affected_side": str(pred.get("affected_side", "None")),
            "collapse_pct": float(pred.get("collapse_pct", 0.0)),
            "defect_zone": str(pred.get("defect_zone", "Normal")),
            "bbox_xywh": list(pred.get("bbox_xywh", [0.20, 0.15, 0.40, 0.45])),
        }
    def set_slice_planes(self, x, y, z):
        self.slice_bounds = {"x": float(x), "y": float(y), "z": float(z)}
    def set_display_options(self, *args, **kwargs):
        pass
    def reset_camera(self, *args, **kwargs):
        pass
    def get_snap_slice_coords(self):
        bx, by, bw, bh = self.last_state["bbox_xywh"]
        cy_2d = by + 0.5 * bh
        dz = float(np.clip(1.85 - cy_2d * 3.25, -1.35, 1.55))
        return (2.8, 0.30, round(dz + 0.35, 2))


class PneumoDesktopWindow(QMainWindow):
    SAMPLE_MAP = {
        "Sample 1: Normal Chest X-Ray": "assets/samples/sample_normal.png",
        "Sample 2: Mild Pneumothorax": "assets/samples/sample_mild_pneumothorax.png",
        "Sample 3: Tension Pneumothorax": "assets/samples/sample_tension_pneumothorax.png",
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PneumoTwin 3D — Apple Clinical Studio (Offline Pneumothorax AI & 3D Slicing)")
        self.resize(1520, 880)
        self.setStyleSheet(APPLE_LIGHT_GLOSSY_QSS)

        self.detector = OfflinePneumoDetector()
        self.current_result = None
        self.current_image_path = None

        self._build_ui()
        default_sample = resource_path(self.SAMPLE_MAP["Sample 3: Tension Pneumothorax"])
        if os.path.exists(default_sample):
            self.sample_combo.setCurrentIndex(2)
            self.run_analysis(default_sample)

    def _make_card(self, title_text: str):
        card = QFrame()
        card.setObjectName("GlassCard")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)
        title = QLabel(title_text)
        title.setObjectName("SectionTitle")
        lay.addWidget(title)
        return card, lay

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("RootCanvas")
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(12, 10, 12, 12)
        main_layout.setSpacing(10)

        # Glossy Apple-Style Clinical Header
        hdr_frame = QFrame()
        hdr_frame.setObjectName("HeaderBar")
        hdr_lay = QHBoxLayout(hdr_frame)
        hdr_lay.setContentsMargins(16, 10, 16, 10)
        hdr_title = QLabel("PneumoTwin 3D  •  Offline Clinical Radiograph & Thoracic Slicing Studio")
        hdr_title.setStyleSheet("font-size: 15px; font-weight: 800; color: #0c4a6e; background: transparent;")
        hdr_badge = QLabel("Offline ONNX 384px  •  Zero Server")
        hdr_badge.setStyleSheet(
            "font-size: 11px; font-weight: 700; color: #047857; background: #d1fae5; "
            "border: 1px solid #6ee7b7; border-radius: 999px; padding: 4px 12px;"
        )
        hdr_lay.addWidget(hdr_title)
        hdr_lay.addStretch(1)
        hdr_lay.addWidget(hdr_badge)
        main_layout.addWidget(hdr_frame)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter, 1)

        # =====================================================================
        # LEFT PANEL: 2D Chest X-Ray Viewer & Sample Selector
        # =====================================================================
        left_panel = QWidget()
        left_panel.setStyleSheet("background: transparent;")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 2, 0)
        left_layout.setSpacing(10)

        input_card, ig_lay = self._make_card("1. Chest X-Ray Input (.png / .jpg / .dcm)")
        sub_lbl = QLabel("Built-In Validated Cases (1-Click):")
        sub_lbl.setStyleSheet("color: #475569; font-weight: 600; background: transparent;")
        ig_lay.addWidget(sub_lbl)

        self.sample_combo = QComboBox()
        for label in self.SAMPLE_MAP.keys():
            self.sample_combo.addItem(label)
        self.sample_combo.activated.connect(self._on_sample_selected)
        ig_lay.addWidget(self.sample_combo)

        self.btn_load = QPushButton("Load Local Radiograph (.png / .jpg / .dcm)")
        self.btn_load.setObjectName("LoadBtn")
        self.btn_load.setStyleSheet(
            "QPushButton { background-color: #0284c7; color: #ffffff; border: 1px solid #0369a1; border-radius: 10px; font-weight: 700; padding: 9px 14px; }"
            "QPushButton:hover { background-color: #0ea5e9; }"
        )
        self.btn_load.clicked.connect(self._on_load_file)
        ig_lay.addWidget(self.btn_load)
        left_layout.addWidget(input_card)

        viewer_card, vg_lay = self._make_card("2D Radiograph & Localization Overlay")
        self.xray_view = ZoomableXrayView()
        vg_lay.addWidget(self.xray_view, 1)

        v_ctrl = QHBoxLayout()
        self.chk_overlay = QCheckBox("Show BBox && Pleural Map")
        self.chk_overlay.setChecked(True)
        self.chk_overlay.stateChanged.connect(self._refresh_2d_view)
        self.btn_reset_zoom = QPushButton("Reset Zoom")
        self.btn_reset_zoom.clicked.connect(self.xray_view.reset_zoom)
        v_ctrl.addWidget(self.chk_overlay)
        v_ctrl.addStretch(1)
        v_ctrl.addWidget(self.btn_reset_zoom)
        vg_lay.addLayout(v_ctrl)
        left_layout.addWidget(viewer_card, 1)

        splitter.addWidget(left_panel)

        # =====================================================================
        # CENTER PANEL: Light Clinical 3D Thoracic Digital Twin Viewport
        # =====================================================================
        center_panel = QWidget()
        center_panel.setStyleSheet("background: transparent;")
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(2, 0, 2, 0)

        twin_card, tg_lay = self._make_card("2. Interactive 3D Thoracic Digital Twin (Drag=Orbit, Scroll=Zoom)")
        twin_wrap = QFrame()
        self.twin_wrap = twin_wrap
        twin_wrap.setStyleSheet("background-color: #eef6ff; border: 1px solid #cfe3f7; border-radius: 12px;")
        tw_lay = QVBoxLayout(twin_wrap)
        tw_lay.setContentsMargins(2, 2, 2, 2)
        if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
            self.plotter = None
            placeholder = QLabel("3D Thoracic Digital Twin")
            placeholder.setAlignment(Qt.AlignCenter)
            tw_lay.addWidget(placeholder)
            self.twin_3d = _HeadlessTwinProxy()
        else:
            self.plotter = QtInteractor(twin_wrap)
            tw_lay.addWidget(self.plotter.interactor)
            self.twin_3d = ThoracicDigitalTwin3D(self.plotter)
        tg_lay.addWidget(twin_wrap, 1)

        cam_row = QHBoxLayout()
        for v_name, label in [("anterior", "Anterior"), ("lateral", "Lateral"), ("superior", "Superior")]:
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, vn=v_name: self.twin_3d.reset_camera(vn))
            cam_row.addWidget(b)

        self.chk_wire_ribs = QCheckBox("Wireframe Ribs")
        self.chk_wire_ribs.setChecked(True)
        self.chk_wire_ribs.stateChanged.connect(self._on_twin_opts)

        self.chk_ghost = QCheckBox("Healthy Ghost")
        self.chk_ghost.setChecked(True)
        self.chk_ghost.stateChanged.connect(self._on_twin_opts)

        self.chk_labels = QCheckBox("3D Labels")
        self.chk_labels.setChecked(True)
        self.chk_labels.stateChanged.connect(self._on_twin_opts)

        cam_row.addWidget(self.chk_wire_ribs)
        cam_row.addWidget(self.chk_ghost)
        cam_row.addWidget(self.chk_labels)
        tg_lay.addLayout(cam_row)

        op_row = QHBoxLayout()
        op_lbl = QLabel("Lung Mesh Opacity:")
        op_lbl.setStyleSheet("color: #475569; font-weight: 600; background: transparent;")
        op_row.addWidget(op_lbl)
        self.sld_opacity = QSlider(Qt.Horizontal)
        self.sld_opacity.setRange(20, 100)
        self.sld_opacity.setValue(85)
        self.sld_opacity.valueChanged.connect(self._on_twin_opts)
        self.lbl_opacity = QLabel("85%")
        self.lbl_opacity.setStyleSheet("color: #0284c7; font-weight: 700; background: transparent;")
        op_row.addWidget(self.sld_opacity, 1)
        op_row.addWidget(self.lbl_opacity)
        tg_lay.addLayout(op_row)

        center_layout.addWidget(twin_card, 1)
        splitter.addWidget(center_panel)

        # =====================================================================
        # RIGHT PANEL: 3D Cross-Sectional Slicing & Quantitative Metrics
        # =====================================================================
        right_panel = QWidget()
        right_panel.setStyleSheet("background: transparent;")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(2, 0, 0, 0)
        right_layout.setSpacing(10)

        slice_card, sg_lay = self._make_card("3. Interactive Cross-Sectional Slicing")

        self.sld_z, self.lbl_z = self._make_slice_slider(-240, 240, 240)
        self.sld_y, self.lbl_y = self._make_slice_slider(-160, 160, 160)
        self.sld_x, self.lbl_x = self._make_slice_slider(-280, 280, 280)

        for title_txt, sld, val_w in [
            ("Axial (Z — Superior / Inferior):", self.sld_z, self.lbl_z),
            ("Coronal (Y — Anterior / Posterior):", self.sld_y, self.lbl_y),
            ("Sagittal (X — Right / Left):", self.sld_x, self.lbl_x),
        ]:
            box = QFrame()
            box.setObjectName("SubPanel")
            b_lay = QVBoxLayout(box)
            b_lay.setContentsMargins(10, 7, 10, 7)
            b_lay.setSpacing(4)
            row = QHBoxLayout()
            tl = QLabel(title_txt)
            tl.setStyleSheet("color: #334e68; font-weight: 600; background: transparent;")
            row.addWidget(tl)
            row.addStretch(1)
            row.addWidget(val_w)
            b_lay.addLayout(row)
            b_lay.addWidget(sld)
            sg_lay.addWidget(box)

        snap_row = QHBoxLayout()
        self.btn_snap = QPushButton("Snap to Defect Center")
        self.btn_snap.setObjectName("SnapBtn")
        self.btn_snap.setStyleSheet(
            "QPushButton { background-color: #e11d48; color: #ffffff; border: 1px solid #be123c; border-radius: 10px; font-weight: 700; padding: 9px 14px; }"
            "QPushButton:hover { background-color: #f43f5e; }"
        )
        self.btn_snap.clicked.connect(self._on_snap_to_defect)
        self.btn_unclip = QPushButton("Reset Full Chest")
        self.btn_unclip.clicked.connect(self._on_reset_slices)
        snap_row.addWidget(self.btn_snap, 1)
        snap_row.addWidget(self.btn_unclip)
        sg_lay.addLayout(snap_row)
        right_layout.addWidget(slice_card)

        metrics_card, mg_lay = self._make_card("4. Clinical Triage & Spatial Metrics")

        self.lbl_diagnosis = QLabel("Awaiting radiograph...")
        self.lbl_diagnosis.setWordWrap(True)
        self.lbl_diagnosis.setAlignment(Qt.AlignCenter)
        self.lbl_diagnosis.setStyleSheet(
            "font-size: 13px; font-weight: 800; padding: 11px; border-radius: 12px; "
            "background: #e0f2fe; color: #0c4a6e; border: 1px solid #bae6fd;"
        )
        mg_lay.addWidget(self.lbl_diagnosis)

        metrics_box = QFrame()
        metrics_box.setObjectName("SubPanel")
        grid = QGridLayout(metrics_box)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setSpacing(7)
        self.metric_labels = {}
        fields = [
            ("Severity Class:", "severity"),
            ("Calibrated Prob:", "prob"),
            ("Affected Lung:", "side"),
            ("Anatomical Zone:", "zone"),
            ("Est. Collapse Vol:", "collapse"),
            ("2D BBox [x1,y1,x2,y2]:", "bbox"),
            ("Tri-Expert Breakdown:", "experts"),
            ("Gate & Format:", "gate"),
            ("ONNX Latency:", "latency"),
        ]
        for r_idx, (title, key) in enumerate(fields):
            k_lbl = QLabel(title)
            k_lbl.setObjectName("FieldKey")
            v_lbl = QLabel("—")
            v_lbl.setObjectName("FieldVal")
            v_lbl.setWordWrap(True)
            grid.addWidget(k_lbl, r_idx, 0)
            grid.addWidget(v_lbl, r_idx, 1)
            self.metric_labels[key] = v_lbl
        mg_lay.addWidget(metrics_box)
        mg_lay.addStretch(1)

        right_layout.addWidget(metrics_card, 1)
        splitter.addWidget(right_panel)

        splitter.setSizes([450, 620, 420])

    def _make_slice_slider(self, lo: int, hi: int, init: int):
        sld = QSlider(Qt.Horizontal)
        sld.setRange(lo, hi)
        sld.setValue(init)
        lbl = QLabel(f"{init / 100.0:+.2f}")
        lbl.setStyleSheet("color: #0284c7; font-weight: 700; background: transparent;")
        sld.valueChanged.connect(self._on_slice_changed)
        return sld, lbl

    def _on_slice_changed(self):
        zx = self.sld_x.value() / 100.0
        zy = self.sld_y.value() / 100.0
        zz = self.sld_z.value() / 100.0
        self.lbl_x.setText(f"{zx:+.2f}")
        self.lbl_y.setText(f"{zy:+.2f}")
        self.lbl_z.setText(f"{zz:+.2f}")
        self.twin_3d.set_slice_planes(zx, zy, zz)

    def _on_snap_to_defect(self):
        sx, sy, sz = self.twin_3d.get_snap_slice_coords()
        self.sld_x.blockSignals(True)
        self.sld_y.blockSignals(True)
        self.sld_z.blockSignals(True)
        self.sld_x.setValue(int(round(sx * 100)))
        self.sld_y.setValue(int(round(sy * 100)))
        self.sld_z.setValue(int(round(sz * 100)))
        self.sld_x.blockSignals(False)
        self.sld_y.blockSignals(False)
        self.sld_z.blockSignals(False)
        self._on_slice_changed()

    def _on_reset_slices(self):
        self.sld_x.blockSignals(True)
        self.sld_y.blockSignals(True)
        self.sld_z.blockSignals(True)
        self.sld_x.setValue(280)
        self.sld_y.setValue(160)
        self.sld_z.setValue(240)
        self.sld_x.blockSignals(False)
        self.sld_y.blockSignals(False)
        self.sld_z.blockSignals(False)
        self._on_slice_changed()

    def _on_twin_opts(self):
        op = self.sld_opacity.value()
        self.lbl_opacity.setText(f"{op}%")
        self.twin_3d.set_display_options(
            wireframe_ribs=self.chk_wire_ribs.isChecked(),
            show_ghost=self.chk_ghost.isChecked(),
            show_labels=self.chk_labels.isChecked(),
            lung_opacity=op / 100.0,
        )

    def _on_sample_selected(self, idx: int):
        label = self.sample_combo.itemText(idx)
        path = resource_path(self.SAMPLE_MAP[label])
        if os.path.exists(path):
            self.run_analysis(path)
        else:
            QMessageBox.warning(self, "Missing Sample", f"Bundled sample not found:\n{path}")

    def _on_load_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Chest Radiograph",
            "",
            "Medical Images (*.png *.jpg *.jpeg *.dcm *.dicom *.tif *.tiff *.bmp);;All Files (*)",
        )
        if path:
            self.run_analysis(path)

    def _refresh_2d_view(self):
        if not self.current_result:
            return
        if self.chk_overlay.isChecked():
            self.xray_view.set_bgr_image(self.current_result["overlay_bgr"])
        else:
            self.xray_view.set_bgr_image(cv2.cvtColor(self.current_result["gray_384"], cv2.COLOR_GRAY2BGR))

    def run_analysis(self, image_path: str):
        try:
            res = self.detector.analyze(image_path)
        except Exception as exc:
            QMessageBox.critical(self, "Image Processing Error", str(exc))
            return

        self.current_result = res
        self.current_image_path = image_path
        self._refresh_2d_view()

        meta = res["io_meta"]
        gate = res["domain_gate"]
        self.metric_labels["gate"].setText(
            f"{gate['label']} ({meta['source_format']} {meta['bit_depth']}b"
            + (", MONOCHROME1 Inv)" if meta.get("inverted_monochrome") else ")")
        )
        self.metric_labels["latency"].setText(f"{res['latency_ms']} ms (Offline CPU ONNX)")

        if not res["allow_inference"]:
            self.lbl_diagnosis.setText(f"REJECTED BY SAFETY GATE: {gate['label']}")
            self.lbl_diagnosis.setStyleSheet(
                "font-size: 13px; font-weight: 800; padding: 11px; border-radius: 12px; "
                "background: #fef3c7; color: #92400e; border: 1px solid #f59e0b;"
            )
            for k in ("severity", "prob", "side", "zone", "collapse", "bbox", "experts"):
                self.metric_labels[k].setText("N/A (Blocked)")
            return

        if res["pred_positive"]:
            self.lbl_diagnosis.setText(f"PNEUMOTHORAX DETECTED  —  {res['affected_side']} Lung")
            self.lbl_diagnosis.setStyleSheet(
                "font-size: 13px; font-weight: 800; padding: 11px; border-radius: 12px; "
                "background: #ffe4e6; color: #9f1239; border: 1px solid #fda4af;"
            )
        else:
            self.lbl_diagnosis.setText("HEALTHY NORMAL RADIOLOGY  —  No Pneumothorax")
            self.lbl_diagnosis.setStyleSheet(
                "font-size: 13px; font-weight: 800; padding: 11px; border-radius: 12px; "
                "background: #d1fae5; color: #065f46; border: 1px solid #6ee7b7;"
            )

        self.metric_labels["severity"].setText(res["severity"])
        self.metric_labels["prob"].setText(f"{res['ensemble_prob'] * 100:.2f}% (tau={res['decision_threshold']:.3f})")
        self.metric_labels["side"].setText(res["affected_side"])
        self.metric_labels["zone"].setText(res["defect_zone"])
        self.metric_labels["collapse"].setText(f"{res['collapse_pct']:.1f}% hemithorax")
        b = res["bbox_xyxy"]
        self.metric_labels["bbox"].setText(f"[{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}, {b[3]:.3f}]" if res["pred_positive"] else "None (Normal)")
        ep = res["expert_probs"]
        self.metric_labels["experts"].setText(f"UNet:{ep['A_UNet']:.2f} | DN:{ep['B_DenseNet']:.2f} | CNX:{ep['C_ConvNeXt']:.2f}")

        self.twin_3d.update_from_prediction(res)
        self._on_reset_slices()

    def capture_full_window_png(self, out_path: str):
        """Captures full live Qt window + PyVista 3D viewport composited cleanly."""
        QApplication.processEvents()
        win_pix = self.grab()
        try:
            if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
                import pyvista as pv
                pl_tmp = pv.Plotter(off_screen=True, window_size=(640, 620))
                t_tmp = ThoracicDigitalTwin3D(pl_tmp)
                t_tmp.set_display_options(
                    self.chk_wire_ribs.isChecked(),
                    self.chk_ghost.isChecked(),
                    self.chk_labels.isChecked(),
                    self.sld_opacity.value() / 100.0,
                )
                t_tmp.last_state = dict(self.twin_3d.last_state)
                t_tmp.rebuild_scene()
                t_tmp.set_slice_planes(
                    self.twin_3d.slice_bounds["x"],
                    self.twin_3d.slice_bounds["y"],
                    self.twin_3d.slice_bounds["z"],
                )
                vtk_img = pl_tmp.screenshot(return_img=True)
                pl_tmp.close()
            else:
                self.plotter.render()
                vtk_img = self.plotter.screenshot(return_img=True)

            if vtk_img is not None and vtk_img.size > 0:
                vtk_img = np.ascontiguousarray(vtk_img)
                h, w, ch = vtk_img.shape
                fmt = QImage.Format_RGBA8888 if ch == 4 else QImage.Format_RGB888
                qvtk = QImage(vtk_img.data, w, h, ch * w, fmt).copy()
                target_widget = self.twin_wrap if os.environ.get("QT_QPA_PLATFORM") == "offscreen" else self.plotter.interactor
                top_left = target_widget.mapTo(self, target_widget.rect().topLeft())
                target_rect = QRect(top_left, target_widget.size()).adjusted(2, 2, -2, -2)
                painter = QPainter(win_pix)
                painter.drawImage(target_rect, qvtk)
                painter.end()
        except Exception as e:
            print("Vtk composite note:", e)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        win_pix.save(out_path)

    def closeEvent(self, event):
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    # Force Fusion + explicit pure-light palette so macOS Dark Appearance never turns UI dark
    app.setStyle("Fusion")
    app.setPalette(build_pure_light_palette())
    win = PneumoDesktopWindow()

    if "--capture-showcase" in sys.argv:
        out_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "results"))
        win.show()
        QApplication.processEvents()

        win.sample_combo.setCurrentIndex(0)
        win._on_sample_selected(0)
        win.capture_full_window_png(os.path.join(out_dir, "app_sample1_normal.png"))

        win.sample_combo.setCurrentIndex(1)
        win._on_sample_selected(1)
        win.capture_full_window_png(os.path.join(out_dir, "app_sample2_mild.png"))

        win.sample_combo.setCurrentIndex(2)
        win._on_sample_selected(2)
        win.capture_full_window_png(os.path.join(out_dir, "app_sample3_tension_full.png"))

        win._on_snap_to_defect()
        win.capture_full_window_png(os.path.join(out_dir, "app_sample4_snap_sliced.png"))

        print("Captured all 4 full-app screenshots in", out_dir, flush=True)
        os._exit(0)

    win.show()
    win.raise_()
    win.activateWindow()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
