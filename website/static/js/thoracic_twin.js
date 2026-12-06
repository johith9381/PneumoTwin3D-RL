/**
 * thoracic_twin.js
 * Patient-Specific 3D Thoracic Digital Twin with Multi-Planar Physical Slicing,
 * Healthy vs. Pneumothorax Defect Modeling, Anatomical Labels, and AR Mode.
 */
class ThoracicDigitalTwin {
    constructor(containerId, labelOverlayId, videoElementId) {
        this.container = document.getElementById(containerId);
        this.labelOverlay = document.getElementById(labelOverlayId);
        this.videoEl = document.getElementById(videoElementId);

        this.scene = new THREE.Scene();
        // Transparent scene over light-hearted glassy studio CSS gradient
        this.scene.background = null;

        const w = this.container.clientWidth || 720;
        const h = this.container.clientHeight || 560;
        this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 100);
        this.camera.position.set(0.2, 0.6, 8.8);

        this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
        this.renderer.setSize(w, h);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
        this.renderer.localClippingEnabled = true;
        this.renderer.xr.enabled = true;
        this.container.appendChild(this.renderer.domElement);

        this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
        this.controls.enableDamping = true;
        this.controls.dampingFactor = 0.07;
        this.controls.minDistance = 3.2;
        this.controls.maxDistance = 18.0;
        this.controls.target.set(0, 0.2, 0);

        // Multi-planar physical slicing planes (Coronal Z, Axial Y, Sagittal X)
        this.clipCoronal = new THREE.Plane(new THREE.Vector3(0, 0, -1), 2.5);
        this.clipAxial = new THREE.Plane(new THREE.Vector3(0, -1, 0), 3.0);
        this.clipSagittal = new THREE.Plane(new THREE.Vector3(-1, 0, 0), 3.2);
        this.activeClipPlanes = [this.clipCoronal, this.clipAxial, this.clipSagittal];

        // Clinical state
        this.state = {
            affectedSide: "right",      // "right" | "left" | "bilateral" | "none"
            collapsePct: 28.0,          // 0 - 100%
            defectZone: "Apical",
            predPositive: true,
            rlBbox: [0.15, 0.12, 0.35, 0.35], // [x, y, w, h] normalized
            explodeFactor: 0.0,         // 0 - 1.0
            showRibs: true,
            showLabels: true,
            showAirway: true,
            showHealthyGhost: true,
            showCxrPlane: true,
            arActive: false,
            arScale: 1.0
        };

        this.rootGroup = new THREE.Group();
        this.scene.add(this.rootGroup);

        this.anatomicalPins = [];
        this.rightLobeMeshes = [];
        this.leftLobeMeshes = [];
        this.cxrTexture = null;
        this.arStream = null;

        this._setupLighting();
        this._buildThoracicEnvironment();
        this._setupResize();
        this._animate();
    }

    _setupLighting() {
        const amb = new THREE.AmbientLight(0xdbeafe, 0.75);
        this.scene.add(amb);

        const key = new THREE.DirectionalLight(0xffffff, 1.15);
        key.position.set(5, 8, 7);
        this.scene.add(key);

        const fill = new THREE.DirectionalLight(0x60a5fa, 0.55);
        fill.position.set(-6, 3, 4);
        this.scene.add(fill);

        const rim = new THREE.DirectionalLight(0xf472b6, 0.35);
        rim.position.set(0, -4, -6);
        this.scene.add(rim);
    }

    _makeSlicedMaterial(color, opacity = 0.86, doubleInteriorColor = null) {
        const front = new THREE.MeshPhysicalMaterial({
            color: color,
            roughness: 0.38,
            metalness: 0.05,
            transparent: opacity < 1.0,
            opacity: opacity,
            side: THREE.FrontSide,
            clippingPlanes: this.activeClipPlanes,
            clipShadows: true,
            depthWrite: opacity >= 0.85
        });
        const back = new THREE.MeshStandardMaterial({
            color: doubleInteriorColor !== null ? doubleInteriorColor : color,
            roughness: 0.72,
            metalness: 0.02,
            transparent: opacity < 1.0,
            opacity: Math.min(0.96, opacity + 0.1),
            side: THREE.BackSide,
            clippingPlanes: this.activeClipPlanes
        });
        return { front, back };
    }

    _createDeformedLobe(sx, sy, sz, pos, matPair, shapeFn = null) {
        const geom = new THREE.SphereGeometry(1.0, 44, 34);
        const pAttr = geom.attributes.position;
        for (let i = 0; i < pAttr.count; i++) {
            let x = pAttr.getX(i) * sx;
            let y = pAttr.getY(i) * sy;
            let z = pAttr.getZ(i) * sz;

            // Natural lung taper toward apex (+y) and flatter diaphragmatic base (-y)
            const yn = (y / sy + 1.0) * 0.5; // 0 bottom .. 1 top
            const taper = 1.12 - 0.38 * Math.pow(yn, 1.35);
            x *= taper;
            z *= (1.05 - 0.25 * Math.pow(yn, 1.4));
            if (y < -0.35 * sy) {
                y = -0.35 * sy + (y + 0.35 * sy) * 0.45;
            }
            if (shapeFn) {
                const out = shapeFn(x, y, z, sx, sy, sz);
                x = out[0]; y = out[1]; z = out[2];
            }
            pAttr.setXYZ(i, x, y, z);
        }
        geom.computeVertexNormals();

        const group = new THREE.Group();
        group.position.set(pos.x, pos.y, pos.z);
        const outerMesh = new THREE.Mesh(geom, matPair.front);
        const innerMesh = new THREE.Mesh(geom, matPair.back);
        group.add(outerMesh);
        group.add(innerMesh);
        return { group, outerMat: matPair.front, innerMat: matPair.back };
    }

    _buildThoracicEnvironment() {
        // Group containers
        this.rightLungGroup = new THREE.Group();
        this.leftLungGroup = new THREE.Group();
        this.airwayGroup = new THREE.Group();
        this.ribGroup = new THREE.Group();
        this.pleuraGroup = new THREE.Group();
        this.defectGroup = new THREE.Group();
        this.heartGroup = new THREE.Group();
        this.cxrGroup = new THREE.Group();

        this.rootGroup.add(
            this.rightLungGroup,
            this.leftLungGroup,
            this.airwayGroup,
            this.ribGroup,
            this.pleuraGroup,
            this.defectGroup,
            this.heartGroup,
            this.cxrGroup
        );

        // 1. RIGHT LUNG (Anatomical Right = Negative X in Anterior-Posterior viewer!)
        // Three distinct lobes: RUL, RML, RLL
        const rulMat = this._makeSlicedMaterial(0xfb7185, 0.88, 0x9f1239);
        const rmlMat = this._makeSlicedMaterial(0xf43f5e, 0.88, 0x881337);
        const rllMat = this._makeSlicedMaterial(0xe11d48, 0.88, 0x70102d);

        const rul = this._createDeformedLobe(0.86, 0.86, 0.82, { x: -1.18, y: 0.92, z: 0.05 }, rulMat);
        const rml = this._createDeformedLobe(0.88, 0.56, 0.84, { x: -1.24, y: 0.02, z: 0.22 }, rmlMat);
        const rll = this._createDeformedLobe(0.98, 0.84, 0.88, { x: -1.26, y: -0.58, z: -0.18 }, rllMat);

        this.rightLobeMeshes = [rul, rml, rll];
        this.rightLungGroup.add(rul.group, rml.group, rll.group);

        // Internal spongy alveolar core (revealed clearly on physical slice!)
        const rightCoreMat = this._makeSlicedMaterial(0xfda4af, 0.95, 0xbe123c);
        const rightCore = this._createDeformedLobe(0.68, 1.32, 0.62, { x: -1.20, y: 0.15, z: 0.0 }, rightCoreMat);
        this.rightLungGroup.add(rightCore.group);

        // 2. LEFT LUNG (Anatomical Left = Positive X in Anterior-Posterior viewer!)
        // Two lobes: LUL (+ cardiac notch indentation) and LLL
        const lulMat = this._makeSlicedMaterial(0xfb7185, 0.88, 0x9f1239);
        const lllMat = this._makeSlicedMaterial(0xe11d48, 0.88, 0x70102d);

        const lul = this._createDeformedLobe(0.82, 0.98, 0.82, { x: 1.18, y: 0.68, z: 0.10 }, lulMat, (x, y, z) => {
            // Carve medial-inferior Cardiac Notch
            if (x < -0.18 && y < 0.05 && z > -0.25) {
                x += 0.26 * Math.min(1.0, (0.05 - y) * 1.4);
            }
            return [x, y, z];
        });
        const lll = this._createDeformedLobe(0.92, 0.90, 0.86, { x: 1.24, y: -0.48, z: -0.16 }, lllMat);

        this.leftLobeMeshes = [lul, lll];
        this.leftLungGroup.add(lul.group, lll.group);

        const leftCoreMat = this._makeSlicedMaterial(0xfda4af, 0.95, 0xbe123c);
        const leftCore = this._createDeformedLobe(0.62, 1.28, 0.58, { x: 1.20, y: 0.12, z: 0.0 }, leftCoreMat);
        this.leftLungGroup.add(leftCore.group);

        // 3. PARIETAL PLEURA SHELLS (Outer thoracic cavity lining — stays expanded!)
        const parietalRightMat = new THREE.MeshPhysicalMaterial({
            color: 0x38bdf8,
            transparent: true,
            opacity: 0.14,
            roughness: 0.2,
            side: THREE.DoubleSide,
            clippingPlanes: this.activeClipPlanes,
            depthWrite: false
        });
        const parietalLeftMat = parietalRightMat.clone();

        const pRightGeom = new THREE.SphereGeometry(1.0, 36, 28);
        pRightGeom.scale(1.12, 1.82, 1.05);
        this.parietalRight = new THREE.Mesh(pRightGeom, parietalRightMat);
        this.parietalRight.position.set(-1.25, 0.18, 0.0);

        const pLeftGeom = new THREE.SphereGeometry(1.0, 36, 28);
        pLeftGeom.scale(1.08, 1.78, 1.02);
        this.parietalLeft = new THREE.Mesh(pLeftGeom, parietalLeftMat);
        this.parietalLeft.position.set(1.25, 0.18, 0.0);
        this.pleuraGroup.add(this.parietalRight, this.parietalLeft);

        // Healthy Reference Ghost Wireframe (shows normal full inflation boundary)
        const healthyWireMat = new THREE.MeshBasicMaterial({
            color: 0x10b981,
            wireframe: true,
            transparent: true,
            opacity: 0.18,
            clippingPlanes: this.activeClipPlanes
        });
        this.healthyRightGhost = new THREE.Mesh(pRightGeom.clone(), healthyWireMat);
        this.healthyRightGhost.position.copy(this.parietalRight.position);
        this.healthyLeftGhost = new THREE.Mesh(pLeftGeom.clone(), healthyWireMat);
        this.healthyLeftGhost.position.copy(this.parietalLeft.position);
        this.pleuraGroup.add(this.healthyRightGhost, this.healthyLeftGhost);

        // 4. PNEUMOTHORAX AIR POCKET (Defect Volume between Parietal & Collapsed Visceral Pleura)
        this.airPocketMat = new THREE.MeshPhysicalMaterial({
            color: 0xf59e0b,
            emissive: 0xb45309,
            emissiveIntensity: 0.45,
            transparent: true,
            opacity: 0.42,
            roughness: 0.15,
            side: THREE.DoubleSide,
            clippingPlanes: this.activeClipPlanes,
            depthWrite: false
        });
        this.airPocketMesh = new THREE.Mesh(new THREE.SphereGeometry(0.95, 32, 24), this.airPocketMat);
        this.airPocketWire = new THREE.Mesh(
            new THREE.SphereGeometry(0.96, 18, 14),
            new THREE.MeshBasicMaterial({ color: 0xfbbf24, wireframe: true, transparent: true, opacity: 0.35, clippingPlanes: this.activeClipPlanes })
        );
        this.defectGroup.add(this.airPocketMesh, this.airPocketWire);

        // RL Attention Localization 3D Box
        const boxGeom = new THREE.BoxGeometry(1.0, 1.0, 0.35);
        const edges = new THREE.EdgesGeometry(boxGeom);
        this.rlBoxLines = new THREE.LineSegments(
            edges,
            new THREE.LineBasicMaterial({ color: 0x22d3ee, linewidth: 2 })
        );
        this.defectGroup.add(this.rlBoxLines);

        // 5. TRACHEA, CARINA & BRONCHIAL TREE (Visible inside lungs when sliced!)
        const airwayMat = new THREE.MeshStandardMaterial({
            color: 0xe2e8f0,
            roughness: 0.35,
            clippingPlanes: this.activeClipPlanes
        });
        const trachea = new THREE.Mesh(new THREE.CylinderGeometry(0.16, 0.16, 1.95, 20), airwayMat);
        trachea.position.set(0, 2.25, 0.05);
        this.airwayGroup.add(trachea);

        // Cartilage rings
        for (let r = 0; r < 9; r++) {
            const ring = new THREE.Mesh(new THREE.TorusGeometry(0.172, 0.022, 8, 20), airwayMat);
            ring.rotation.x = Math.PI / 2;
            ring.position.set(0, 1.48 + r * 0.19, 0.05);
            this.airwayGroup.add(ring);
        }

        // Mainstem & secondary segmental bronchi branches
        const addBranch = (p1, p2, r1, r2) => {
            const v1 = new THREE.Vector3(...p1);
            const v2 = new THREE.Vector3(...p2);
            const dir = new THREE.Vector3().subVectors(v2, v1);
            const len = dir.length();
            const cyl = new THREE.Mesh(new THREE.CylinderGeometry(r2, r1, len, 12), airwayMat);
            cyl.position.copy(v1).addScaledVector(dir, 0.5);
            cyl.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), dir.normalize());
            this.airwayGroup.add(cyl);
        };
        // Right main bronchus & lobar branches (inside Right Lung x < 0)
        addBranch([0, 1.32, 0.05], [-0.85, 0.72, 0.04], 0.13, 0.09);
        addBranch([-0.85, 0.72, 0.04], [-1.35, 1.25, 0.08], 0.08, 0.04);
        addBranch([-0.85, 0.72, 0.04], [-1.42, 0.12, 0.22], 0.08, 0.04);
        addBranch([-0.85, 0.72, 0.04], [-1.35, -0.68, -0.12], 0.08, 0.04);
        // Left main bronchus & lobar branches (inside Left Lung x > 0)
        addBranch([0, 1.32, 0.05], [0.95, 0.62, 0.04], 0.12, 0.085);
        addBranch([0.95, 0.62, 0.04], [1.38, 1.18, 0.06], 0.075, 0.04);
        addBranch([0.95, 0.62, 0.04], [1.40, -0.58, -0.14], 0.075, 0.04);

        // 6. HEART & MEDIASTINUM (sits behind cardiac notch, shifts on tension pneumo)
        const heartMat = new THREE.MeshPhysicalMaterial({
            color: 0x991b1b,
            roughness: 0.45,
            transparent: true,
            opacity: 0.82,
            clippingPlanes: this.activeClipPlanes
        });
        this.heartMesh = new THREE.Mesh(new THREE.SphereGeometry(0.68, 24, 20), heartMat);
        this.heartMesh.scale.set(0.88, 1.15, 0.82);
        this.heartMesh.rotation.z = -0.25;
        this.heartMesh.position.set(0.28, -0.35, 0.22);
        this.heartGroup.add(this.heartMesh);

        // 7. THORACIC RIBCAGE, STERNUM, SPINE & DIAPHRAGM
        const boneMat = new THREE.MeshStandardMaterial({
            color: 0x64748b,
            roughness: 0.48,
            transparent: true,
            opacity: 0.40,
            clippingPlanes: this.activeClipPlanes
        });
        // Thoracic spine column
        const spine = new THREE.Mesh(new THREE.CylinderGeometry(0.22, 0.26, 4.3, 14), boneMat);
        spine.position.set(0, 0.15, -1.12);
        this.ribGroup.add(spine);
        // Sternum
        const sternum = new THREE.Mesh(new THREE.BoxGeometry(0.28, 2.35, 0.12), boneMat);
        sternum.position.set(0, 0.42, 1.16);
        this.ribGroup.add(sternum);

        // 9 curved thoracic rib pairs
        for (let i = 0; i < 9; i++) {
            const yPos = 1.62 - i * 0.36;
            const rx = 1.55 + Math.sin((i / 8.0) * Math.PI) * 0.92;
            const rz = 0.88 + Math.sin((i / 8.0) * Math.PI) * 0.34;
            const curve = new THREE.EllipseCurve(0, 0, rx, rz, 0, Math.PI * 2, false, 0);
            const pts = curve.getPoints(42).map(p => new THREE.Vector3(p.x, yPos, p.y));
            const path = new THREE.CatmullRomCurve3(pts, true);
            const ribGeo = new THREE.TubeGeometry(path, 48, 0.045, 8, true);
            const rib = new THREE.Mesh(ribGeo, boneMat);
            rib.rotation.x = 0.14;
            this.ribGroup.add(rib);
        }

        // Diaphragm Dome
        const diaMat = new THREE.MeshPhysicalMaterial({
            color: 0xbe185d,
            transparent: true,
            opacity: 0.35,
            side: THREE.DoubleSide,
            clippingPlanes: this.activeClipPlanes
        });
        const diaGeo = new THREE.SphereGeometry(2.35, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.38);
        const diaphragm = new THREE.Mesh(diaGeo, diaMat);
        diaphragm.scale.set(1.06, 0.38, 0.56);
        diaphragm.position.set(0, -1.78, 0);
        this.ribGroup.add(diaphragm);

        // 8. CORONAL CXR DIAGNOSTIC SLICE PLANE (displays uploaded X-ray inside 3D chest)
        const cxrGeo = new THREE.PlaneGeometry(5.2, 4.8);
        this.cxrMat = new THREE.MeshBasicMaterial({
            color: 0xffffff,
            transparent: true,
            opacity: 0.38,
            side: THREE.DoubleSide,
            depthWrite: false
        });
        this.cxrPlane = new THREE.Mesh(cxrGeo, this.cxrMat);
        this.cxrPlane.position.set(0, 0.20, -0.35);
        this.cxrGroup.add(this.cxrPlane);

        // 9. ANATOMICAL LANDMARK PINS
        this._registerAnatomicalLabels();
        this.applyClinicalState();
    }

    _registerAnatomicalLabels() {
        this.landmarks = [
            { id: "trachea", text: "Trachea", pos: new THREE.Vector3(0, 2.55, 0.15), color: "#93c5fd", type: "airway" },
            { id: "carina", text: "Carina", pos: new THREE.Vector3(0, 1.32, 0.15), color: "#93c5fd", type: "airway" },
            { id: "rmb", text: "R. Main Bronchus", pos: new THREE.Vector3(-0.62, 0.88, 0.10), color: "#93c5fd", type: "airway" },
            { id: "lmb", text: "L. Main Bronchus", pos: new THREE.Vector3(0.68, 0.78, 0.10), color: "#93c5fd", type: "airway" },
            { id: "rul", text: "Right Upper Lobe (RUL)", pos: new THREE.Vector3(-1.45, 1.15, 0.45), color: "#fda4af", type: "right" },
            { id: "rml", text: "Right Middle Lobe (RML)", pos: new THREE.Vector3(-1.55, 0.05, 0.65), color: "#fda4af", type: "right" },
            { id: "rll", text: "Right Lower Lobe (RLL)", pos: new THREE.Vector3(-1.55, -0.82, -0.35), color: "#fda4af", type: "right" },
            { id: "lul", text: "Left Upper Lobe (LUL)", pos: new THREE.Vector3(1.42, 0.92, 0.45), color: "#fda4af", type: "left" },
            { id: "lll", text: "Left Lower Lobe (LLL)", pos: new THREE.Vector3(1.52, -0.78, -0.35), color: "#fda4af", type: "left" },
            { id: "notch", text: "Cardiac Notch & Heart", pos: new THREE.Vector3(0.45, -0.25, 0.65), color: "#fca5a5", type: "heart" },
            { id: "parietal", text: "Parietal Pleura (Chest Wall)", pos: new THREE.Vector3(-2.32, 0.65, 0.15), color: "#38bdf8", type: "pleura" },
            { id: "visceral", text: "Visceral Pleura (Lung Surface)", pos: new THREE.Vector3(-1.75, 0.42, 0.45), color: "#f9a8d4", type: "pleura" },
            { id: "costor", text: "R. Costophrenic Angle", pos: new THREE.Vector3(-2.15, -1.45, 0.05), color: "#cbd5e1", type: "diaphragm" },
            { id: "costol", text: "L. Costophrenic Angle", pos: new THREE.Vector3(2.15, -1.45, 0.05), color: "#cbd5e1", type: "diaphragm" },
            { id: "defect", text: "Pneumothorax Air Pocket", pos: new THREE.Vector3(-1.85, 1.35, 0.30), color: "#fbbf24", type: "defect" },
            { id: "rlbox", text: "RL Attention ROI", pos: new THREE.Vector3(-1.15, 1.55, -0.15), color: "#22d3ee", type: "defect" }
        ];

        this.labelOverlay.innerHTML = "";
        this.pinElements = {};
        for (const lm of this.landmarks) {
            const el = document.createElement("div");
            el.className = "twin-pin";
            el.style.borderColor = lm.color;
            el.innerHTML = `<span class="pin-dot" style="background:${lm.color}"></span><span class="pin-text">${lm.text}</span>`;
            this.labelOverlay.appendChild(el);
            this.pinElements[lm.id] = el;
        }
    }

    updateFromPrediction(predData) {
        const dt = predData.digital_twin || {};
        this.state.predPositive = Boolean(predData.prediction_code === 1);
        this.state.affectedSide = dt.affected_side || (this.state.predPositive ? "right" : "none");
        this.state.collapsePct = typeof dt.collapse_pct === "number" ? dt.collapse_pct : (this.state.predPositive ? 25.0 : 0.0);
        this.state.defectZone = dt.defect_zone || "Apical";
        if (predData.rl_proposed_roi && predData.rl_proposed_roi.bbox_normalized) {
            this.state.rlBbox = predData.rl_proposed_roi.bbox_normalized;
        }

        // Load uploaded enhanced CXR texture onto coronal diagnostic slice
        const imgSrc = predData.overlay_image || (predData.mip_steps && predData.mip_steps.enhanced);
        if (imgSrc) {
            const img = new Image();
            img.onload = () => {
                const tex = new THREE.Texture(img);
                tex.needsUpdate = true;
                this.cxrMat.map = tex;
                this.cxrMat.needsUpdate = true;
            };
            img.src = imgSrc;
        }
        this.applyClinicalState();
    }

    setSlicing(coronalVal, axialVal, sagittalVal) {
        this.clipCoronal.constant = coronalVal;
        this.clipAxial.constant = axialVal;
        this.clipSagittal.constant = sagittalVal;
    }

    setCollapseSimulation(pct) {
        this.state.collapsePct = pct;
        if (pct > 0 && this.state.affectedSide === "none") {
            this.state.affectedSide = "right";
        }
        this.applyClinicalState();
    }

    setExplode(factor) {
        this.state.explodeFactor = factor;
        this.applyClinicalState();
    }

    setVisibilityFlags(flags) {
        Object.assign(this.state, flags);
        this.ribGroup.visible = this.state.showRibs;
        this.airwayGroup.visible = this.state.showAirway;
        this.healthyRightGhost.visible = this.state.showHealthyGhost;
        this.healthyLeftGhost.visible = this.state.showHealthyGhost;
        this.cxrGroup.visible = this.state.showCxrPlane;
        this.labelOverlay.style.display = this.state.showLabels ? "block" : "none";
    }

    applyClinicalState() {
        const c = Math.max(0.0, Math.min(0.88, this.state.collapsePct / 100.0));
        const rightCollapsed = this.state.affectedSide === "right" || this.state.affectedSide === "bilateral";
        const leftCollapsed = this.state.affectedSide === "left" || this.state.affectedSide === "bilateral";

        // Scale down affected lung toward hilum (simulating visceral pleura retraction)
        const rScale = rightCollapsed ? (1.0 - c * 0.58) : 1.0;
        const lScale = leftCollapsed ? (1.0 - c * 0.58) : 1.0;

        const exp = this.state.explodeFactor;
        this.rightLungGroup.scale.set(rScale, 1.0 - (1.0 - rScale) * 0.65, rScale);
        this.rightLungGroup.position.set(-exp * 1.1 + (rightCollapsed ? (1.0 - rScale) * 0.45 : 0), 0, 0);

        this.leftLungGroup.scale.set(lScale, 1.0 - (1.0 - lScale) * 0.65, lScale);
        this.leftLungGroup.position.set(exp * 1.1 - (leftCollapsed ? (1.0 - lScale) * 0.45 : 0), 0, 0);

        // Color shift on collapsed lung (atelectatic deeper plum vs healthy oxygenated rose-pink)
        for (const m of this.rightLobeMeshes) {
            m.outerMat.color.setHex(rightCollapsed && c > 0.08 ? 0x9333ea : 0xfb7185);
        }
        for (const m of this.leftLobeMeshes) {
            m.outerMat.color.setHex(leftCollapsed && c > 0.08 ? 0x9333ea : 0xfb7185);
        }

        // Tension mediastinal shift if collapse > 45%
        const shiftDir = rightCollapsed && !leftCollapsed ? 1 : (leftCollapsed && !rightCollapsed ? -1 : 0);
        const medShift = c > 0.40 ? shiftDir * (c - 0.40) * 0.75 : 0;
        this.heartMesh.position.x = 0.28 + medShift;

        // Air pocket positioning & size
        const hasDefect = c > 0.02 && this.state.affectedSide !== "none";
        this.airPocketMesh.visible = hasDefect;
        this.airPocketWire.visible = hasDefect;
        if (hasDefect) {
            const sideSign = leftCollapsed && !rightCollapsed ? 1 : -1;
            const zoneY = this.state.defectZone === "Basilar" ? -0.85 : (this.state.defectZone === "Lateral" ? 0.15 : 1.05);
            const pocketScale = 0.42 + c * 0.95;
            this.airPocketMesh.position.set(sideSign * (1.65 + exp * 0.5), zoneY, 0.12);
            this.airPocketMesh.scale.set(pocketScale * 0.75, pocketScale * 1.05, pocketScale * 0.72);
            this.airPocketWire.position.copy(this.airPocketMesh.position);
            this.airPocketWire.scale.copy(this.airPocketMesh.scale);

            const defectLm = this.landmarks.find(l => l.id === "defect");
            if (defectLm) {
                defectLm.pos.copy(this.airPocketMesh.position).add(new THREE.Vector3(sideSign * 0.2, 0.25, 0.2));
                const pinText = this.pinElements["defect"]?.querySelector(".pin-text");
                if (pinText) {
                    pinText.textContent = `Pneumothorax Defect (${this.state.defectZone}, ${this.state.collapsePct.toFixed(1)}%)`;
                }
            }
        }

        // RL Attention Bounding Box mapped onto 3D Coronal Plane (5.2 x 4.8 centered at (0, 0.20, -0.35))
        const [bx, by, bw, bh] = this.state.rlBbox;
        const planeW = 5.2, planeH = 4.8;
        const worldX = (bx + bw * 0.5 - 0.5) * planeW;
        const worldY = (0.5 - (by + bh * 0.5)) * planeH + 0.20;
        this.rlBoxLines.position.set(worldX, worldY, -0.20);
        this.rlBoxLines.scale.set(Math.max(0.2, bw * planeW), Math.max(0.2, bh * planeH), 1.0);
        const rlLm = this.landmarks.find(l => l.id === "rlbox");
        if (rlLm) {
            rlLm.pos.set(worldX, worldY + (bh * planeH) * 0.5 + 0.15, -0.10);
        }
    }

    getSnapDefectCoords() {
        const lm = this.landmarks.find(l => l.id === "defect");
        const p = lm ? lm.pos : new THREE.Vector3(-1.4, 0.8, 0.2);
        return {
            coronal: Math.max(-1.4, Math.min(2.4, Number((p.z + 0.25).toFixed(2)))),
            axial: Math.max(-1.8, Math.min(2.8, Number((p.y + 0.35).toFixed(2)))),
            sagittal: 3.2
        };
    }

    async toggleARMode() {
        if (this.state.arActive) {
            // Stop AR camera passthrough
            if (this.arStream) {
                this.arStream.getTracks().forEach(t => t.stop());
                this.arStream = null;
            }
            this.videoEl.classList.add("d-none");
            this.scene.background = null;
            this.state.arActive = false;
            return false;
        }

        // Try WebXR immersive-ar first on capable headsets/mobile, else universal Camera Passthrough AR
        if (navigator.xr) {
            try {
                const supported = await navigator.xr.isSessionSupported("immersive-ar");
                if (supported) {
                    const session = await navigator.xr.requestSession("immersive-ar", { optionalFeatures: ["local-floor", "hit-test"] });
                    this.scene.background = null;
                    this.renderer.xr.setSession(session);
                    this.state.arActive = true;
                    return true;
                }
            } catch (e) {
                console.log("WebXR fallback to camera passthrough:", e);
            }
        }

        // Camera Passthrough AR (works on MacBook, desktop webcam, iOS/Android browser)
        try {
            this.arStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment" },
                audio: false
            });
            this.videoEl.srcObject = this.arStream;
            this.videoEl.classList.remove("d-none");
            this.scene.background = null; // transparent canvas over live camera!
            this.state.arActive = true;
            return true;
        } catch (err) {
            alert("Camera access was denied or unavailable. Continuing in interactive 3D Digital Twin mode.");
            return false;
        }
    }

    _updateLabels() {
        if (!this.state.showLabels) return;
        const w = this.container.clientWidth;
        const h = this.container.clientHeight;

        for (const lm of this.landmarks) {
            const el = this.pinElements[lm.id];
            if (!el) continue;

            if (lm.id === "defect" && (this.state.collapsePct <= 2.0 || this.state.affectedSide === "none")) {
                el.style.display = "none";
                continue;
            }

            // Hide label if sliced off by any active clipping plane
            const worldPos = lm.pos.clone().applyMatrix4(this.rootGroup.matrixWorld);
            const isClipped =
                this.clipCoronal.distanceToPoint(worldPos) < -0.05 ||
                this.clipAxial.distanceToPoint(worldPos) < -0.05 ||
                this.clipSagittal.distanceToPoint(worldPos) < -0.05;

            if (isClipped) {
                el.style.display = "none";
                continue;
            }

            const proj = worldPos.project(this.camera);
            if (proj.z > 1.0 || proj.z < -1.0) {
                el.style.display = "none";
                continue;
            }
            const x = (proj.x * 0.5 + 0.5) * w;
            const y = (-proj.y * 0.5 + 0.5) * h;
            if (x < 10 || x > w - 10 || y < 10 || y > h - 10) {
                el.style.display = "none";
                continue;
            }
            el.style.display = "flex";
            el.style.transform = `translate(-50%, -50%) translate(${x}px, ${y}px)`;
        }
    }

    _setupResize() {
        window.addEventListener("resize", () => {
            const w = this.container.clientWidth;
            const h = this.container.clientHeight;
            if (w > 0 && h > 0) {
                this.camera.aspect = w / h;
                this.camera.updateProjectionMatrix();
                this.renderer.setSize(w, h);
            }
        });
    }

    _animate() {
        this.renderer.setAnimationLoop(() => {
            this.controls.update();
            this._updateLabels();
            this.renderer.render(this.scene, this.camera);
        });
    }
}
window.ThoracicDigitalTwin = ThoracicDigitalTwin;
