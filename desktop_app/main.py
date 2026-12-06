import os
import sys
import cv2
import numpy as np

from PySide6.QtCore import Qt, QPointF
from PySide6.QtGui import QImage, QPixmap, QPainter, QWheelEvent, QColor, QFont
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
    QGroupBox,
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


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #f0f7ff;
    color: #0f2942;
    font-family: "Helvetica Neue", "Segoe UI", Roboto, sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #bae6fd;
    border-radius: 12px;
    margin-top: 12px;
    padding: 12px 10px 10px 10px;
    font-weight: 700;
    color: #0284c7;
    background-color: rgba(255, 255, 255, 228);
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #bae6fd;
    border-radius: 8px;
    padding: 7px 12px;
    color: #0f2942;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #e0f2fe;
    border-color: #0284c7;
}
QPushButton#SnapBtn {
    background-color: #e11d48;
    border-color: #f43f5e;
    color: #ffffff;
    padding: 9px 14px;
    font-weight: 700;
}
QPushButton#SnapBtn:hover {
    background-color: #be123c;
}
QPushButton#LoadBtn {
    background-color: #0284c7;
    border-color: #0ea5e9;
    color: #ffffff;
}
QPushButton#LoadBtn:hover {
    background-color: #0369a1;
}
QComboBox {
    background-color: #ffffff;
    border: 1px solid #bae6fd;
    border-radius: 8px;
    padding: 6px 10px;
    color: #0f2942;
}
QSlider::groove:horizontal {
    border: 1px solid #cbd5e1;
    height: 6px;
    background: #e0f2fe;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #0284c7;
    border: 2px solid #ffffff;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}
QCheckBox {
    spacing: 6px;
    color: #334155;
    font-weight: 600;
}
QFrame#MetricCard {
    background-color: #f8fbff;
    border: 1px solid #bae6fd;
    border-radius: 8px;
    padding: 6px;
}
"""


class ZoomableXrayView(QGraphicsView):
    """2D Radiograph viewport supporting wheel zoom, mouse-drag pan, and crisp scaling."""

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
        self.setStyleSheet("background-color: #f8fbff; border: 1px solid #bae6fd; border-radius: 8px;")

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


class PneumoDesktopWindow(QMainWindow):
    SAMPLE_MAP = {
        "Sample 1: Normal Chest X-Ray": "assets/samples/sample_normal.png",
        "Sample 2: Mild Pneumothorax": "assets/samples/sample_mild_pneumothorax.png",
        "Sample 3: Tension Pneumothorax": "assets/samples/sample_tension_pneumothorax.png",
    }

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PneumoTwin 3D — Offline Pneumothorax Localization & Cross-Sectional 3D Thoracic Digital Twin")
        self.resize(1520, 880)
        self.setStyleSheet(DARK_STYLESHEET)

        self.detector = OfflinePneumoDetector()
        self.current_result = None
        self.current_image_path = None

        self._build_ui()
        # Automatically load Tension/Positive sample on startup so reviewers immediately see 2D-to-3D mapping
        default_sample = resource_path(self.SAMPLE_MAP["Sample 3: Tension Pneumothorax"])
        if os.path.exists(default_sample):
            self.sample_combo.setCurrentIndex(2)
            self.run_analysis(default_sample)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(10, 8, 10, 8)
        main_layout.setSpacing(8)

        # Header banner
        hdr = QLabel(
            "PneumoTwin 3D (Offline Reviewer Edition)  |  Tri-Expert 384px ONNX + RL Refiner + Interactive Multi-Planar Thoracic Digital Twin"
        )
        hdr.setStyleSheet("font-size: 14px; font-weight: 800; color: #0c4a6e; padding: 8px 14px; background: rgba(255,255,255,235); border: 1px solid #bae6fd; border-radius: 10px;")
        main_layout.addWidget(hdr)

        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter, 1)

        # =====================================================================
        # LEFT PANEL: 2D Chest X-Ray Viewer & Sample/File Controls
        # =====================================================================
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 4, 4, 4)

        input_grp = QGroupBox("1. 2D Chest X-Ray Input (.png / .jpg / .dcm)")
        ig_lay = QVBoxLayout(input_grp)

        self.sample_combo = QComboBox()
        for label in self.SAMPLE_MAP.keys():
            self.sample_combo.addItem(label)
        self.sample_combo.activated.connect(self._on_sample_selected)
        ig_lay.addWidget(QLabel("Built-in Reviewer Test Samples (1-Click):"))
        ig_lay.addWidget(self.sample_combo)

        btn_row = QHBoxLayout()
        self.btn_load = QPushButton("Load Local X-Ray (.png/.jpg/.dcm)")
        self.btn_load.setObjectName("LoadBtn")
        self.btn_load.clicked.connect(self._on_load_file)
        btn_row.addWidget(self.btn_load)
        ig_lay.addLayout(btn_row)

        left_layout.addWidget(input_grp)

        viewer_grp = QGroupBox("2D Radiograph & Localization Overlay (Scroll=Zoom, Drag=Pan)")
        vg_lay = QVBoxLayout(viewer_grp)
        self.xray_view = ZoomableXrayView()
        vg_lay.addWidget(self.xray_view, 1)

        v_ctrl = QHBoxLayout()
        self.chk_overlay = QCheckBox("Show BBox & Heatmap Overlay")
        self.chk_overlay.setChecked(True)
        self.chk_overlay.stateChanged.connect(self._refresh_2d_view)
        self.btn_reset_zoom = QPushButton("Reset Zoom")
        self.btn_reset_zoom.clicked.connect(self.xray_view.reset_zoom)
        v_ctrl.addWidget(self.chk_overlay)
        v_ctrl.addStretch(1)
        v_ctrl.addWidget(self.btn_reset_zoom)
        vg_lay.addLayout(v_ctrl)
        left_layout.addWidget(viewer_grp, 1)

        splitter.addWidget(left_panel)

        # =====================================================================
        # CENTER PANEL: Interactive 3D Thoracic Digital Twin Viewport
        # =====================================================================
        center_panel = QWidget()
        center_layout = QVBoxLayout(center_panel)
        center_layout.setContentsMargins(4, 4, 4, 4)

        twin_grp = QGroupBox("2. Interactive 3D Thoracic Digital Twin (Drag=Rotate, Scroll=Zoom)")
        tg_lay = QVBoxLayout(twin_grp)

        self.plotter = QtInteractor(twin_grp)
        tg_lay.addWidget(self.plotter.interactor, 1)
        self.twin_3d = ThoracicDigitalTwin3D(self.plotter)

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
        op_row.addWidget(QLabel("Lung Mesh Opacity:"))
        self.sld_opacity = QSlider(Qt.Horizontal)
        self.sld_opacity.setRange(20, 100)
        self.sld_opacity.setValue(85)
        self.sld_opacity.valueChanged.connect(self._on_twin_opts)
        self.lbl_opacity = QLabel("85%")
        op_row.addWidget(self.sld_opacity, 1)
        op_row.addWidget(self.lbl_opacity)
        tg_lay.addLayout(op_row)

        center_layout.addWidget(twin_grp, 1)
        splitter.addWidget(center_panel)

        # =====================================================================
        # RIGHT PANEL: 3D Cross-Sectional Slicing & Quantitative Metrics
        # =====================================================================
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(4, 4, 4, 4)

        slice_grp = QGroupBox("3. Interactive Anatomical Slicing (Cross-Sections)")
        sg_lay = QVBoxLayout(slice_grp)

        # Sliders in integers scaled by 100 for smooth step control
        self.sld_z, self.lbl_z = self._make_slice_slider("Axial (Z — Sup/Inf):", -240, 240, 240)
        self.sld_y, self.lbl_y = self._make_slice_slider("Coronal (Y — Ant/Post):", -160, 160, 160)
        self.sld_x, self.lbl_x = self._make_slice_slider("Sagittal (X — R/L):", -280, 280, 280)

        for lbl_w, sld, val_w in [
            (QLabel("Axial (Z — Superior to Inferior Cut):"), self.sld_z, self.lbl_z),
            (QLabel("Coronal (Y — Anterior to Posterior Cut):"), self.sld_y, self.lbl_y),
            (QLabel("Sagittal (X — Left to Right Cut):"), self.sld_x, self.lbl_x),
        ]:
            row = QHBoxLayout()
            row.addWidget(lbl_w)
            row.addStretch(1)
            row.addWidget(val_w)
            sg_lay.addLayout(row)
            sg_lay.addWidget(sld)

        snap_row = QHBoxLayout()
        self.btn_snap = QPushButton("Snap to Defect Center")
        self.btn_snap.setObjectName("SnapBtn")
        self.btn_snap.clicked.connect(self._on_snap_to_defect)
        self.btn_unclip = QPushButton("Reset Full Chest")
        self.btn_unclip.clicked.connect(self._on_reset_slices)
        snap_row.addWidget(self.btn_snap, 1)
        snap_row.addWidget(self.btn_unclip)
        sg_lay.addLayout(snap_row)
        right_layout.addWidget(slice_grp)

        metrics_grp = QGroupBox("4. Quantitative Clinical & Localization Metrics")
        mg_lay = QVBoxLayout(metrics_grp)

        self.lbl_diagnosis = QLabel("Awaiting radiograph...")
        self.lbl_diagnosis.setWordWrap(True)
        self.lbl_diagnosis.setAlignment(Qt.AlignCenter)
        self.lbl_diagnosis.setStyleSheet("font-size: 14px; font-weight: 700; padding: 10px; border-radius: 8px; background: #e0f2fe; color: #0c4a6e;")
        mg_lay.addWidget(self.lbl_diagnosis)

        grid = QGridLayout()
        grid.setSpacing(6)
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
            k_lbl.setStyleSheet("color: #475569; font-weight: 600;")
            v_lbl = QLabel("—")
            v_lbl.setWordWrap(True)
            v_lbl.setStyleSheet("color: #0f2942; font-weight: 700;")
            grid.addWidget(k_lbl, r_idx, 0)
            grid.addWidget(v_lbl, r_idx, 1)
            self.metric_labels[key] = v_lbl
        mg_lay.addLayout(grid)
        mg_lay.addStretch(1)

        right_layout.addWidget(metrics_grp, 1)
        splitter.addWidget(right_panel)

        splitter.setSizes([450, 620, 420])

    def _make_slice_slider(self, _name: str, lo: int, hi: int, init: int):
        sld = QSlider(Qt.Horizontal)
        sld.setRange(lo, hi)
        sld.setValue(init)
        lbl = QLabel(f"{init / 100.0:+.2f}")
        lbl.setStyleSheet("color: #38bdf8; font-weight: 700;")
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
            self.lbl_diagnosis.setStyleSheet("font-size: 13px; font-weight: 700; padding: 10px; border-radius: 8px; background: #fef3c7; color: #92400e; border: 1px solid #f59e0b;")
            for k in ("severity", "prob", "side", "zone", "collapse", "bbox", "experts"):
                self.metric_labels[k].setText("N/A (Blocked)")
            return

        if res["pred_positive"]:
            self.lbl_diagnosis.setText(f"PNEUMOTHORAX DETECTED  —  {res['affected_side']} Lung")
            self.lbl_diagnosis.setStyleSheet("font-size: 14px; font-weight: 700; padding: 10px; border-radius: 8px; background: #ffe4e6; color: #9f1239; border: 1px solid #fb7185;")
        else:
            self.lbl_diagnosis.setText("NORMAL RADIOLOGY  —  No Pneumothorax")
            self.lbl_diagnosis.setStyleSheet("font-size: 14px; font-weight: 700; padding: 10px; border-radius: 8px; background: #d1fae5; color: #065f46; border: 1px solid #34d399;")

        self.metric_labels["severity"].setText(res["severity"])
        self.metric_labels["prob"].setText(f"{res['ensemble_prob'] * 100:.2f}% (tau={res['decision_threshold']:.3f})")
        self.metric_labels["side"].setText(res["affected_side"])
        self.metric_labels["zone"].setText(res["defect_zone"])
        self.metric_labels["collapse"].setText(f"{res['collapse_pct']:.1f}% hemithorax")
        b = res["bbox_xyxy"]
        self.metric_labels["bbox"].setText(f"[{b[0]:.3f}, {b[1]:.3f}, {b[2]:.3f}, {b[3]:.3f}]")
        ep = res["expert_probs"]
        self.metric_labels["experts"].setText(f"UNet:{ep['A_UNet']:.2f} | DN:{ep['B_DenseNet']:.2f} | CNX:{ep['C_ConvNeXt']:.2f}")

        # Update 3D Digital Twin & reset clipping or keep live state
        self.twin_3d.update_from_prediction(res)
        self._on_reset_slices()

    def closeEvent(self, event):
        try:
            self.plotter.close()
        except Exception:
            pass
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    win = PneumoDesktopWindow()
    win.show()
    win.raise_()
    win.activateWindow()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
