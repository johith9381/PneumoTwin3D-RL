from typing import List, Tuple, Dict, Any, Optional
import numpy as np
import pyvista as pv
import vtk


def _deform_lung_mesh(side: str, collapse_frac: float = 0.0, is_ghost: bool = False) -> pv.PolyData:
    """
    Constructs a smooth, anatomically tapered thoracic lung mesh (Right or Left),
    narrowing at the apex, flared at the diaphragmatic base, and indented medially
    at the left cardiac notch. Supports dynamic inward collapse toward the hilum.
    Coordinates: X = Sagittal (-Right/+Left), Y = Coronal (-Post/+Ant), Z = Axial (-Inf/+Sup).
    """
    sphere = pv.Sphere(radius=1.0, theta_resolution=40, phi_resolution=32)
    pts = sphere.points.copy()

    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    # Vertical taper: narrower apical dome (z > 0), broader diaphragmatic base (z < 0)
    taper = 1.0 - 0.34 * z - 0.10 * (z ** 2)
    taper = np.clip(taper, 0.48, 1.32)

    rx = 1.02 * taper
    ry = 0.92 * taper
    rz = 1.82

    # Base concavity (diaphragmatic dome indentation underneath lung)
    base_concave = 0.28 * (np.maximum(-z - 0.45, 0.0) ** 1.4)

    px = x * rx
    py = y * ry
    pz = z * rz + base_concave

    # Compress toward medial hilum on pneumothorax collapse
    scale = 1.0 if is_ghost else max(0.32, 1.0 - 0.62 * collapse_frac)
    if not is_ghost and collapse_frac > 0.02:
        # Collapse pulls lateral/apical pleura inward toward medial hilum
        px = px * scale
        py = py * (0.5 + 0.5 * scale)
        pz = pz * (0.45 + 0.55 * scale)

    # Shift to anatomical hemithorax (Anterior camera +Y looking at origin: +X = Screen Left = Patient Right, -X = Screen Right = Patient Left)
    x_offset = 1.25 if side == "Right" else -1.25
    if not is_ghost and collapse_frac > 0.02:
        # Lateral chest wall collapses medially toward hilum
        cx = x_offset * (1.0 - 0.22 * collapse_frac)
    else:
        cx = x_offset

    # Left cardiac notch indentation (medial-anterior lower half of left lung, at -X side toward midline x=0)
    if side == "Left":
        notch = np.exp(-(((z + 0.38) / 0.55) ** 2)) * np.clip(px + 0.45, 0.0, 0.8) * 0.55
        px = px - notch

    pts[:, 0] = px + cx
    pts[:, 1] = py
    pts[:, 2] = pz
    mesh = sphere.copy()
    mesh.points = pts
    return mesh.compute_normals(consistent_normals=True, inplace=False)


def _build_airway_mesh() -> pv.PolyData:
    """Procedural trachea, cartilage rings, carina, and mainstem/lobar bronchi."""
    parts = [
        pv.Cylinder(center=(0.0, -0.05, 1.85), direction=(0, 0, 1), radius=0.14, height=1.25, resolution=24),
        # Right mainstem & lobar bronchi (+X = Viewer Left = Anatomical Right)
        pv.Cylinder(center=(0.45, -0.04, 1.02), direction=(0.78, 0, -0.58), radius=0.10, height=1.10, resolution=18),
        pv.Cylinder(center=(1.05, 0.02, 1.15), direction=(0.75, 0.1, 0.45), radius=0.06, height=0.72, resolution=14),
        pv.Cylinder(center=(1.10, -0.08, 0.20), direction=(0.55, -0.1, -0.82), radius=0.06, height=1.05, resolution=14),
        # Left mainstem & lobar bronchi (-X = Viewer Right = Anatomical Left)
        pv.Cylinder(center=(-0.48, -0.04, 0.96), direction=(-0.80, 0, -0.55), radius=0.095, height=1.15, resolution=18),
        pv.Cylinder(center=(-1.08, 0.02, 1.08), direction=(-0.75, 0.1, 0.45), radius=0.055, height=0.72, resolution=14),
        pv.Cylinder(center=(-1.12, -0.08, 0.12), direction=(-0.55, -0.1, -0.82), radius=0.055, height=1.05, resolution=14),
    ]
    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p)
    return merged


def _build_ribcage_mesh() -> pv.PolyData:
    """Procedural thoracic spine, sternum, and 10 paired curved rib hoops."""
    parts = [
        pv.Cylinder(center=(0.0, -1.08, 0.0), direction=(0, 0, 1), radius=0.22, height=4.1, resolution=18),
        pv.Box(bounds=(-0.16, 0.16, 0.96, 1.12, -0.65, 1.45)),
    ]
    for i in range(10):
        z_lvl = 1.55 - i * 0.34
        rx = 1.58 + np.sin((i / 9.0) * np.pi) * 0.92
        ry = 0.88 + np.sin((i / 9.0) * np.pi) * 0.30
        t = np.linspace(0, 2 * np.pi, 48)
        curve_pts = np.column_stack([rx * np.cos(t), ry * np.sin(t), np.full_like(t, z_lvl - 0.14 * np.sin(t))])
        spline = pv.Spline(curve_pts, n_points=52)
        parts.append(spline.tube(radius=0.045, n_sides=8))

    merged = parts[0]
    for p in parts[1:]:
        merged = merged.merge(p)
    return merged


class ThoracicDigitalTwin3D:
    """
    Real-time GPU-Clipped 3D Thoracic Digital Twin powered by PyVista / VTK.
    Maps 2D CXR Pneumothorax bounding boxes & severity into 3D anatomical coordinates
    with Axial (Z), Coronal (Y), and Sagittal (X) real-time slicing planes.
    """

    def __init__(self, plotter):
        self.plotter = plotter
        self.plotter.set_background("#eef6ff", top="#f8fbff")

        # 3 hardware VTK clipping planes: Sagittal (X), Coronal (Y), Axial (Z)
        self.plane_x = vtk.vtkPlane()
        self.plane_y = vtk.vtkPlane()
        self.plane_z = vtk.vtkPlane()
        self.clip_planes = vtk.vtkPlaneCollection()
        self.clip_planes.AddItem(self.plane_x)
        self.clip_planes.AddItem(self.plane_y)
        self.clip_planes.AddItem(self.plane_z)

        # Default fully unclipped bounds
        self.slice_bounds = {"x": 2.8, "y": 1.6, "z": 2.4}
        self._update_vtk_planes()

        self.show_ribcage_wireframe = True
        self.show_healthy_ghost = True
        self.show_labels = True
        self.lung_opacity = 0.85

        self.defect_center = (-1.45, 0.10, 0.95)
        self.last_state: Dict[str, Any] = {
            "pred_positive": False,
            "affected_side": "None",
            "collapse_pct": 0.0,
            "defect_zone": "Normal",
            "bbox_xywh": [0.20, 0.15, 0.40, 0.45],
        }

        self.static_rib_mesh = _build_ribcage_mesh()
        self.static_airway_mesh = _build_airway_mesh()
        self._actors: List[Any] = []
        self._label_actor = None
        self.rebuild_scene()
        self.reset_camera("anterior")

    def _update_vtk_planes(self):
        # Normals point inward (-axis) so values <= slider stay visible and > slider are sliced off cleanly
        self.plane_x.SetNormal(-1, 0, 0)
        self.plane_x.SetOrigin(self.slice_bounds["x"], 0, 0)

        self.plane_y.SetNormal(0, -1, 0)
        self.plane_y.SetOrigin(0, self.slice_bounds["y"], 0)

        self.plane_z.SetNormal(0, 0, -1)
        self.plane_z.SetOrigin(0, 0, self.slice_bounds["z"])

    def set_slice_planes(self, sag_x: float, cor_y: float, ax_z: float):
        self.slice_bounds["x"] = float(sag_x)
        self.slice_bounds["y"] = float(cor_y)
        self.slice_bounds["z"] = float(ax_z)
        self._update_vtk_planes()
        self.plotter.render()

    def set_display_options(self, wireframe_ribs: bool, show_ghost: bool, show_labels: bool, lung_opacity: float):
        self.show_ribcage_wireframe = bool(wireframe_ribs)
        self.show_healthy_ghost = bool(show_ghost)
        self.show_labels = bool(show_labels)
        self.lung_opacity = float(lung_opacity)
        self.rebuild_scene()

    def update_from_prediction(self, pred: Dict[str, Any]):
        self.last_state = {
            "pred_positive": bool(pred.get("pred_positive", False)),
            "affected_side": str(pred.get("affected_side", "None")),
            "collapse_pct": float(pred.get("collapse_pct", 0.0)),
            "defect_zone": str(pred.get("defect_zone", "Normal")),
            "bbox_xywh": list(pred.get("bbox_xywh", [0.20, 0.15, 0.40, 0.45])),
        }
        self.rebuild_scene()

    def compute_defect_center(self) -> Tuple[float, float, float]:
        bx, by, bw, bh = self.last_state["bbox_xywh"]
        side = self.last_state["affected_side"]
        cx_2d = bx + 0.5 * bw
        cy_2d = by + 0.5 * bh

        if side == "Right":
            dx = float(np.clip(2.15 - cx_2d * 1.6, 0.75, 2.1))
        elif side == "Left":
            dx = float(np.clip(-0.75 - (cx_2d - 0.5) * 2.2, -2.1, -0.75))
        else:
            dx = 1.35 if cx_2d < 0.5 else -1.35
        dz = float(np.clip(1.85 - cy_2d * 3.25, -1.35, 1.55))
        dy = 0.12
        return (dx, dy, dz)

    def get_snap_slice_coords(self) -> Tuple[float, float, float]:
        """Returns slider coordinates right across the 3D lesion center so cross-section reveals defect."""
        dx, dy, dz = self.compute_defect_center()
        # Slightly forward of center in Y, slightly above center in Z, full X (or offset)
        return (2.8, round(dy + 0.18, 2), round(dz + 0.35, 2))

    def _add_clipped_mesh(self, mesh: pv.DataSet, **kwargs):
        actor = self.plotter.add_mesh(mesh, **kwargs)
        mapper = actor.GetMapper()
        mapper.SetClippingPlanes(self.clip_planes)
        actor.GetProperty().BackfaceCullingOff()
        self._actors.append(actor)
        return actor

    def rebuild_scene(self):
        self.plotter.clear_actors()
        self._actors.clear()

        pred_pos = self.last_state["pred_positive"]
        side = self.last_state["affected_side"]
        pct = self.last_state["collapse_pct"] / 100.0
        bx, by, bw, bh = self.last_state["bbox_xywh"]

        r_col = pct if (pred_pos and side in ("Right", "Bilateral")) else 0.0
        l_col = pct if (pred_pos and side in ("Left", "Bilateral")) else 0.0

        # 1. Healthy Pleural Ghost Envelopes
        if self.show_healthy_ghost:
            self._add_clipped_mesh(_deform_lung_mesh("Right", 0.0, True), color="#60a5fa", opacity=0.14, smooth_shading=True)
            self._add_clipped_mesh(_deform_lung_mesh("Left", 0.0, True), color="#60a5fa", opacity=0.14, smooth_shading=True)

        # 2. Parenchymal Lungs (healthy rosy coral vs collapsed compressed dusky crimson)
        r_mesh = _deform_lung_mesh("Right", r_col, False)
        l_mesh = _deform_lung_mesh("Left", l_col, False)
        self._add_clipped_mesh(
            r_mesh,
            color="#e11d48" if r_col > 0.08 else "#fb7185",
            opacity=self.lung_opacity,
            smooth_shading=True,
            specular=0.25,
        )
        self._add_clipped_mesh(
            l_mesh,
            color="#e11d48" if l_col > 0.08 else "#fb7185",
            opacity=self.lung_opacity,
            smooth_shading=True,
            specular=0.25,
        )

        # 3. Trachea & Bronchial Tree
        self._add_clipped_mesh(self.static_airway_mesh, color="#93c5fd", opacity=0.92, smooth_shading=True)

        # 4. Heart / Mediastinum (sits slightly toward Patient Left = -X; shifts contralaterally on tension)
        shift_x = 0.0
        if pred_pos and pct > 0.30:
            shift_x = (-0.36 * (pct - 0.25)) if side == "Right" else (0.36 * (pct - 0.25) if side == "Left" else 0.0)
        heart = pv.Sphere(radius=0.62, center=(-0.24 + shift_x, 0.16, -0.32), theta_resolution=24, phi_resolution=20)
        heart.scale([0.85, 0.78, 1.15], inplace=True)
        self._add_clipped_mesh(heart, color="#991b1b", opacity=0.88, smooth_shading=True)

        # 5. Ribcage / Spine / Sternum
        self._add_clipped_mesh(
            self.static_rib_mesh,
            color="#64748b",
            style="wireframe" if self.show_ribcage_wireframe else "surface",
            opacity=0.34 if self.show_ribcage_wireframe else 0.36,
            line_width=1.05,
        )

        # 6. Diaphragm Dome
        dia = pv.Sphere(radius=2.3, center=(0, 0, -2.35), theta_resolution=28, phi_resolution=16)
        dia.scale([1.05, 0.56, 0.34], inplace=True)
        self._add_clipped_mesh(dia, color="#be185d", opacity=0.32, smooth_shading=True)

        # 7. 2D-to-3D Pneumothorax Defect Pocket + 3D RL Attention ROI Box
        dx, dy, dz = self.compute_defect_center()
        self.defect_center = (dx, dy, dz)

        if pred_pos:
            rx = max(0.32, min(0.95, bw * 1.35))
            rz = max(0.38, min(1.35, bh * 1.95))
            ry = 0.62
            defect = pv.ParametricEllipsoid(rx, ry, rz)
            defect.translate((dx, dy, dz), inplace=True)
            self._add_clipped_mesh(defect, color="#ff2e43", opacity=0.48, smooth_shading=True)

            roi_box = pv.Box(bounds=(dx - rx * 1.12, dx + rx * 1.12, dy - ry * 1.12, dy + ry * 1.12, dz - rz * 1.12, dz + rz * 1.12))
            self._add_clipped_mesh(roi_box, color="#22d3ee", style="wireframe", line_width=2.2, opacity=0.95)

        # 8. Anatomical Labels
        if self.show_labels:
            pts = np.array([
                [0.0, 0.0, 2.42],
                [0.0, 0.0, 1.30],
                [1.35, 0.25, 0.60],
                [-1.35, 0.25, 0.60],
                [-0.32 + shift_x, 0.35, -0.35],
                [2.25, 0.0, 0.25],
            ])
            lbls = ["Trachea", "Carina", "Right Lung", "Left Lung", "Heart/Mediastinum", "Parietal Pleura"]
            if pred_pos:
                pts = np.vstack([pts, np.array([[dx, dy + 0.2, dz + 0.15]])])
                lbls.append(f"Pneumothorax ({self.last_state['collapse_pct']:.0f}%)")
            self._label_actor = self.plotter.add_point_labels(
                pts,
                lbls,
                font_size=11,
                text_color="#0f2942",
                point_color="#0284c7",
                point_size=7,
                shape_opacity=0.82,
                shape_color="#ffffff",
                always_visible=True,
            )

        self.plotter.render()

    def reset_camera(self, view: str = "anterior"):
        self.plotter.camera_position = {
            "anterior": [(0.0, 9.2, 0.25), (0.0, 0.0, 0.15), (0.0, 0.0, 1.0)],
            "lateral": [(8.8, 1.2, 0.25), (0.0, 0.0, 0.15), (0.0, 0.0, 1.0)],
            "superior": [(0.0, 0.2, 9.5), (0.0, 0.0, 0.15), (0.0, -1.0, 0.0)],
        }.get(view, [(0.0, 9.2, 0.25), (0.0, 0.0, 0.15), (0.0, 0.0, 1.0)])
        self.plotter.render()
