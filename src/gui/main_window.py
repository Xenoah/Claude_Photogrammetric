from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QSplitter, QMenuBar, QMenu, QToolBar, QStatusBar,
    QFileDialog, QMessageBox, QApplication
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QAction, QKeySequence
import numpy as np
from pathlib import Path
from typing import Optional
import json

from .image_panel import ImagePanel
from .viewer_3d import Viewer3D
from .progress_panel import ProgressPanel
from .settings_dialog import SettingsDialog

from ..core.feature_extraction import FeatureExtractor, FeatureType
from ..core.feature_matching import FeatureMatcher
from ..core.sfm import SfMPipeline
from ..core.dense_reconstruction import DenseReconstructor
from ..core.meshing import MeshGenerator
from ..core.texturing import TextureMapper
from ..io.image_loader import ImageLoader
from ..io.exporter import Exporter
from ..utils.camera import CameraIntrinsics
from ..utils.project import Project


class ReconstructionWorker(QThread):
    progress = pyqtSignal(int, str)
    sub_progress = pyqtSignal(int)
    log = pyqtSignal(str)
    finished = pyqtSignal(bool, object)

    def __init__(self, image_paths: list, settings: dict):
        super().__init__()
        self.image_paths = image_paths
        self.settings = settings
        self._cancelled = False

    def cancel(self):
        self._cancelled = True

    def run(self):
        try:
            loader = ImageLoader()

            self.progress.emit(5, "Loading images...")
            self.log.emit(f"Loading {len(self.image_paths)} images...")

            images = []
            intrinsics = None

            for i, path in enumerate(self.image_paths):
                if self._cancelled:
                    self.finished.emit(False, None)
                    return

                img = loader.load_image(path)
                images.append(img)

                if intrinsics is None:
                    intrinsics = loader.get_camera_intrinsics(path)

                self.sub_progress.emit(int((i + 1) / len(self.image_paths) * 100))

            self.progress.emit(15, "Extracting features...")
            self.log.emit("Extracting features...")

            feature_type = FeatureType[self.settings.get('feature_type', 'SIFT')]
            extractor = FeatureExtractor(
                feature_type=feature_type,
                max_features=self.settings.get('max_features', 16000)
            )

            keypoints_list = []
            descriptors_list = []

            for i, img in enumerate(images):
                if self._cancelled:
                    self.finished.emit(False, None)
                    return

                kp, desc = extractor.extract(img)
                keypoints_list.append(kp)
                descriptors_list.append(desc)
                self.log.emit(f"  Image {i+1}: {len(kp)} features")
                self.sub_progress.emit(int((i + 1) / len(images) * 100))

            self.progress.emit(30, "Matching features...")
            self.log.emit("Matching features...")

            matcher = FeatureMatcher(
                ratio_threshold=self.settings.get('match_ratio', 0.75),
                min_matches=self.settings.get('min_matches', 20)
            )

            def match_progress(p):
                self.sub_progress.emit(int(p * 100))

            matches = matcher.match_all_pairs(
                keypoints_list, descriptors_list,
                progress_callback=match_progress
            )

            self.log.emit(f"Found {len(matches)} valid image pairs")

            if len(matches) == 0:
                self.log.emit("ERROR: No valid matches found!")
                self.finished.emit(False, None)
                return

            self.progress.emit(45, "Running SfM...")
            self.log.emit("Running Structure from Motion...")

            sfm = SfMPipeline(intrinsics)
            sfm.set_data(keypoints_list, images)

            # Find best initial pair
            best_match = sfm.find_best_initial_pair(matches)
            self.log.emit(f"Initializing with images {best_match.idx1} and {best_match.idx2} ({len(best_match.matches)} matches)")

            success = sfm.initialize(
                best_match,
                keypoints_list[best_match.idx1],
                keypoints_list[best_match.idx2]
            )

            if not success:
                self.log.emit("ERROR: Failed to initialize SfM")
                self.finished.emit(False, None)
                return

            self.log.emit(f"Initial reconstruction: {len(sfm.tracks)} points")

            # Register remaining images
            for iteration in range(3):  # Multiple passes
                for i in range(len(images)):
                    if self._cancelled:
                        self.finished.emit(False, None)
                        return

                    if i in sfm.registered_images:
                        continue

                    relevant_matches = [
                        m for m in matches
                        if (m.idx1 == i and m.idx2 in sfm.registered_images) or
                           (m.idx2 == i and m.idx1 in sfm.registered_images)
                    ]

                    if relevant_matches:
                        if sfm.register_image(i, keypoints_list[i], relevant_matches):
                            self.log.emit(f"Registered image {i}")
                            new_pts = sfm.triangulate_new_points(matches, keypoints_list)
                            self.log.emit(f"  Added {new_pts} new points")

                    self.sub_progress.emit(int((i + 1) / len(images) * 100))

                # Bundle adjustment after each pass
                self.log.emit(f"Bundle adjustment (pass {iteration + 1})...")
                sfm.bundle_adjustment(n_iterations=20)
                self.log.emit(f"  Total points: {len(sfm.tracks)}")

            self.progress.emit(55, "Final bundle adjustment...")
            self.log.emit("Running final bundle adjustment...")
            sfm.bundle_adjustment(n_iterations=50)

            sparse_points, sparse_colors = sfm.get_point_cloud()
            self.log.emit(f"Sparse reconstruction: {len(sparse_points)} points")

            cameras = sfm.get_cameras()

            # Dense reconstruction
            self.progress.emit(70, "Dense reconstruction...")
            self.log.emit("Computing dense point cloud...")

            dense = DenseReconstructor()

            def dense_progress(p):
                self.sub_progress.emit(int(p * 100))

            dense_pcd = dense.multi_view_stereo(
                images[:len(cameras)],
                cameras,
                sparse_points,
                sparse_colors,
                progress_callback=dense_progress
            )

            self.log.emit(f"Dense reconstruction: {dense_pcd.n_points} points")

            # Mesh generation
            self.progress.emit(85, "Generating mesh...")
            self.log.emit("Generating mesh from point cloud...")

            mesher = MeshGenerator()
            mesh = mesher.create_mesh_from_points(dense_pcd.points, dense_pcd.colors)
            self.log.emit(f"Mesh: {mesh.n_vertices} vertices, {mesh.n_faces} faces")

            if mesh.n_faces > 0:
                # Smooth mesh
                mesh = mesher.smooth_mesh(mesh, iterations=2)

                # Texture mapping
                self.progress.emit(92, "Applying texture...")
                self.log.emit("Applying texture from images...")

                texturer = TextureMapper(texture_size=2048)
                mesh = texturer.apply_texture(mesh, images[:len(cameras)], cameras)
                self.log.emit("Texture mapping complete")

            self.progress.emit(100, "Complete!")
            self.log.emit("Reconstruction complete!")

            result = {
                'sparse_points': sparse_points,
                'sparse_colors': sparse_colors,
                'dense_points': dense_pcd.points,
                'dense_colors': dense_pcd.colors,
                'mesh': mesh,
                'cameras': cameras,
                'images': images[:len(cameras)]
            }

            self.finished.emit(True, result)

        except Exception as e:
            self.log.emit(f"ERROR: {str(e)}")
            import traceback
            self.log.emit(traceback.format_exc())
            self.finished.emit(False, None)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Photogrammetry Studio")
        self.setMinimumSize(1200, 800)

        self.project: Optional[Project] = None
        self.worker: Optional[ReconstructionWorker] = None
        self.current_result = None
        self.settings = {}

        self._setup_ui()
        self._setup_menu()
        self._setup_toolbar()
        self._setup_statusbar()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)

        layout = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.image_panel = ImagePanel()
        self.image_panel.images_added.connect(self._on_images_added)
        left_layout.addWidget(self.image_panel, 2)

        self.progress_panel = ProgressPanel()
        self.progress_panel.cancel_requested.connect(self._on_cancel_requested)
        left_layout.addWidget(self.progress_panel, 1)

        splitter.addWidget(left_panel)

        self.viewer_3d = Viewer3D()
        splitter.addWidget(self.viewer_3d)

        splitter.setSizes([350, 850])

        layout.addWidget(splitter)

    def _setup_menu(self):
        menubar = self.menuBar()

        # File Menu
        file_menu = menubar.addMenu("File")

        new_action = QAction("New Project", self)
        new_action.setShortcut(QKeySequence.StandardKey.New)
        new_action.triggered.connect(self._new_project)
        file_menu.addAction(new_action)

        open_action = QAction("Open Project", self)
        open_action.setShortcut(QKeySequence.StandardKey.Open)
        open_action.triggered.connect(self._open_project)
        file_menu.addAction(open_action)

        save_action = QAction("Save Project", self)
        save_action.setShortcut(QKeySequence.StandardKey.Save)
        save_action.triggered.connect(self._save_project)
        file_menu.addAction(save_action)

        file_menu.addSeparator()

        export_menu = file_menu.addMenu("Export")

        export_ply = QAction("Point Cloud (PLY)", self)
        export_ply.triggered.connect(lambda: self._export('ply'))
        export_menu.addAction(export_ply)

        export_obj = QAction("Mesh (OBJ)", self)
        export_obj.triggered.connect(lambda: self._export('obj'))
        export_menu.addAction(export_obj)

        file_menu.addSeparator()

        exit_action = QAction("Exit", self)
        exit_action.setShortcut(QKeySequence.StandardKey.Quit)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        # Edit Menu
        edit_menu = menubar.addMenu("Edit")

        settings_action = QAction("Settings...", self)
        settings_action.triggered.connect(self._show_settings)
        edit_menu.addAction(settings_action)

        # Process Menu
        process_menu = menubar.addMenu("Process")

        reconstruct_action = QAction("Start Reconstruction", self)
        reconstruct_action.setShortcut("F5")
        reconstruct_action.triggered.connect(self._start_reconstruction)
        process_menu.addAction(reconstruct_action)

        # View Menu
        view_menu = menubar.addMenu("View")

        show_dense_action = QAction("Show Dense Points", self)
        show_dense_action.triggered.connect(self._show_dense)
        view_menu.addAction(show_dense_action)

        show_sparse_action = QAction("Show Sparse Points", self)
        show_sparse_action.triggered.connect(self._show_sparse)
        view_menu.addAction(show_sparse_action)

        # Help Menu
        help_menu = menubar.addMenu("Help")

        about_action = QAction("About", self)
        about_action.triggered.connect(self._show_about)
        help_menu.addAction(about_action)

    def _setup_toolbar(self):
        toolbar = QToolBar("Main Toolbar")
        self.addToolBar(toolbar)

        add_images_action = QAction("Add Images", self)
        add_images_action.triggered.connect(self.image_panel._add_images)
        toolbar.addAction(add_images_action)

        toolbar.addSeparator()

        self.start_action = QAction("Start", self)
        self.start_action.triggered.connect(self._start_reconstruction)
        toolbar.addAction(self.start_action)

        toolbar.addSeparator()

        settings_action = QAction("Settings", self)
        settings_action.triggered.connect(self._show_settings)
        toolbar.addAction(settings_action)

    def _setup_statusbar(self):
        self.statusbar = QStatusBar()
        self.setStatusBar(self.statusbar)
        self.statusbar.showMessage("Ready")

    def _on_images_added(self, paths):
        self.statusbar.showMessage(f"Added {len(paths)} images")

    def _on_cancel_requested(self):
        if self.worker:
            self.worker.cancel()
            self.statusbar.showMessage("Cancelling...")

    def _new_project(self):
        self.image_panel._clear_images()
        self.viewer_3d.clear()
        self.progress_panel.clear_log()
        self.current_result = None
        self.project = None
        self.statusbar.showMessage("New project created")

    def _open_project(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open Project", "",
            "Photogrammetry Project (*.photoproj)"
        )
        if path:
            try:
                self.project = Project.load(path)
                self.image_panel._clear_images()
                for img in self.project.images:
                    self.image_panel._add_image_files([img.path])
                self.statusbar.showMessage(f"Opened: {path}")
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to open project: {e}")

    def _save_project(self):
        if not self.project:
            path, _ = QFileDialog.getSaveFileName(
                self, "Save Project", "",
                "Photogrammetry Project (*.photoproj)"
            )
            if not path:
                return

            name = Path(path).stem
            output_dir = str(Path(path).parent)
            self.project = Project(name=name, output_dir=output_dir)

        for img_path in self.image_panel.get_image_paths():
            if not any(img.path == img_path for img in self.project.images):
                self.project.add_image(img_path)

        self.project.save()
        self.statusbar.showMessage(f"Saved: {self.project.project_file}")

    def _export(self, format: str):
        if not self.current_result:
            QMessageBox.warning(self, "Warning", "No reconstruction to export")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, f"Export as {format.upper()}", "",
            f"{format.upper()} Files (*.{format})"
        )

        if not path:
            return

        try:
            if 'sparse_points' in self.current_result:
                if format == 'ply':
                    self._export_ply(path)
                elif format == 'obj':
                    self._export_obj(path)
            self.statusbar.showMessage(f"Exported to: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Export failed: {e}")

    def _export_ply(self, path: str):
        # Use dense points if available, otherwise sparse
        if 'dense_points' in self.current_result and len(self.current_result['dense_points']) > 0:
            points = self.current_result['dense_points']
            colors = self.current_result.get('dense_colors')
        else:
            points = self.current_result['sparse_points']
            colors = self.current_result.get('sparse_colors')

        with open(path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            if colors is not None:
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
            f.write("end_header\n")

            for i, pt in enumerate(points):
                line = f"{pt[0]} {pt[1]} {pt[2]}"
                if colors is not None:
                    c = colors[i]
                    if c.max() <= 1.0:
                        c = (c * 255).astype(int)
                    line += f" {int(c[0])} {int(c[1])} {int(c[2])}"
                f.write(line + "\n")

    def _export_obj(self, path: str):
        """Export mesh or point cloud as OBJ file."""
        mesh = self.current_result.get('mesh')

        if mesh is not None and mesh.n_faces > 0:
            # We have a proper mesh with faces
            if mesh.texture is not None and mesh.uvs is not None:
                # Export textured mesh using TextureMapper
                base_path = path.rsplit('.', 1)[0] if path.endswith('.obj') else path
                texturer = TextureMapper()
                texturer.export_textured_obj(mesh, base_path)
            else:
                # Export mesh without texture
                self._export_mesh_obj(path, mesh)
        else:
            # Fallback: export point cloud as OBJ vertices
            self._export_point_cloud_obj(path)

    def _export_mesh_obj(self, path: str, mesh):
        """Export mesh with faces as OBJ file (without texture)."""
        with open(path, 'w') as f:
            f.write("# Photogrammetry Studio - Mesh Export\n")
            f.write(f"# Vertices: {mesh.n_vertices}\n")
            f.write(f"# Faces: {mesh.n_faces}\n\n")

            # Write vertices with optional colors
            for i, v in enumerate(mesh.vertices):
                if mesh.colors is not None:
                    c = mesh.colors[i]
                    if c.max() > 1.0:
                        c = c / 255.0
                    f.write(f"v {v[0]} {v[1]} {v[2]} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
                else:
                    f.write(f"v {v[0]} {v[1]} {v[2]}\n")

            f.write("\n")

            # Write normals if available
            if mesh.normals is not None:
                for n in mesh.normals:
                    f.write(f"vn {n[0]} {n[1]} {n[2]}\n")
                f.write("\n")

            # Write faces (OBJ uses 1-based indexing)
            for face in mesh.faces:
                if mesh.normals is not None:
                    f.write(f"f {face[0]+1}//{face[0]+1} {face[1]+1}//{face[1]+1} {face[2]+1}//{face[2]+1}\n")
                else:
                    f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

    def _export_point_cloud_obj(self, path: str):
        """Export point cloud as OBJ vertices (no faces)."""
        if 'dense_points' in self.current_result and len(self.current_result['dense_points']) > 0:
            points = self.current_result['dense_points']
            colors = self.current_result.get('dense_colors')
        else:
            points = self.current_result['sparse_points']
            colors = self.current_result.get('sparse_colors')

        with open(path, 'w') as f:
            f.write("# Photogrammetry Studio - Point Cloud Export\n")
            f.write(f"# Vertices: {len(points)}\n")
            f.write("# Note: Point cloud only, no mesh faces\n\n")

            for i, pt in enumerate(points):
                if colors is not None:
                    c = colors[i]
                    if c.max() <= 1.0:
                        pass  # Already normalized
                    else:
                        c = c / 255.0
                    f.write(f"v {pt[0]} {pt[1]} {pt[2]} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
                else:
                    f.write(f"v {pt[0]} {pt[1]} {pt[2]}\n")

    def _show_settings(self):
        dialog = SettingsDialog(self)
        dialog.set_settings(self.settings)
        if dialog.exec():
            self.settings = dialog.get_settings()

    def _start_reconstruction(self):
        paths = self.image_panel.get_image_paths()
        if len(paths) < 2:
            QMessageBox.warning(self, "Warning", "Need at least 2 images")
            return

        if self.progress_panel.is_processing():
            QMessageBox.warning(self, "Warning", "Reconstruction already in progress")
            return

        self.progress_panel.start_processing("3D Reconstruction")
        self.start_action.setEnabled(False)

        self.worker = ReconstructionWorker(paths, self.settings)
        self.worker.progress.connect(self._on_worker_progress)
        self.worker.sub_progress.connect(self._on_worker_sub_progress)
        self.worker.log.connect(self._on_worker_log)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()

    def _on_worker_progress(self, value, message):
        self.progress_panel.update_progress(value, message)

    def _on_worker_sub_progress(self, value):
        self.progress_panel.update_sub_progress(value)

    def _on_worker_log(self, message):
        self.progress_panel.log(message)

    def _on_worker_finished(self, success, result):
        self.progress_panel.finish_processing(success)
        self.start_action.setEnabled(True)
        self.worker = None

        if success and result:
            self.current_result = result
            self._show_dense()  # Show dense by default
            self.statusbar.showMessage("Reconstruction complete!")
        else:
            self.statusbar.showMessage("Reconstruction failed")

    def _show_sparse(self):
        if self.current_result and 'sparse_points' in self.current_result:
            self.viewer_3d.set_point_cloud(
                self.current_result['sparse_points'],
                self.current_result.get('sparse_colors')
            )
            self.statusbar.showMessage(f"Showing sparse: {len(self.current_result['sparse_points'])} points")

    def _show_dense(self):
        if self.current_result and 'dense_points' in self.current_result:
            pts = self.current_result['dense_points']
            if len(pts) > 0:
                self.viewer_3d.set_point_cloud(
                    pts,
                    self.current_result.get('dense_colors')
                )
                self.statusbar.showMessage(f"Showing dense: {len(pts)} points")
            else:
                self._show_sparse()

    def _show_about(self):
        QMessageBox.about(
            self,
            "About Photogrammetry Studio",
            "Photogrammetry Studio\n\n"
            "A lightweight photogrammetry application.\n\n"
            "Features:\n"
            "- Structure from Motion (SfM)\n"
            "- Sparse reconstruction\n"
            "- PLY export\n\n"
            "Built with Python, OpenCV, and PyQt6.\n\n"
            "Note: Dense reconstruction requires Python 3.9-3.12."
        )

    def closeEvent(self, event):
        if self.worker and self.worker.isRunning():
            reply = QMessageBox.question(
                self, "Confirm Exit",
                "Reconstruction in progress. Are you sure you want to exit?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            if reply == QMessageBox.StandardButton.No:
                event.ignore()
                return

            self.worker.cancel()
            self.worker.wait()

        event.accept()
