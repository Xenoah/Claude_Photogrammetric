from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel
from PyQt6.QtCore import Qt
import numpy as np

import matplotlib
matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D


class Viewer3D(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.points = None
        self.colors = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        header = QHBoxLayout()
        self.title_label = QLabel("3D Viewer")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        header.addWidget(self.title_label)
        header.addStretch()
        layout.addLayout(header)

        # Matplotlib 3D canvas
        self.figure = Figure(figsize=(8, 6), facecolor='white')
        self.canvas = FigureCanvas(self.figure)
        self.ax = self.figure.add_subplot(111, projection='3d')
        self.ax.set_facecolor('white')
        layout.addWidget(self.canvas)

        # Controls
        controls = QHBoxLayout()

        self.reset_view_btn = QPushButton("Reset View")
        self.reset_view_btn.clicked.connect(self.reset_view)
        controls.addWidget(self.reset_view_btn)

        self.point_size_up = QPushButton("Point +")
        self.point_size_up.clicked.connect(self._increase_point_size)
        controls.addWidget(self.point_size_up)

        self.point_size_down = QPushButton("Point -")
        self.point_size_down.clicked.connect(self._decrease_point_size)
        controls.addWidget(self.point_size_down)

        controls.addStretch()
        layout.addLayout(controls)

        self.point_size = 1
        self._update_labels()

    def _update_labels(self):
        count = len(self.points) if self.points is not None else 0
        self.title_label.setText(f"3D Viewer ({count} points)")

    def set_point_cloud(self, points: np.ndarray, colors: np.ndarray = None):
        self.points = points
        self.colors = colors
        self._render()
        self._update_labels()

    def set_mesh(self, mesh):
        # For mesh, just show vertices as points
        if hasattr(mesh, 'vertices'):
            self.points = mesh.vertices
            self.colors = mesh.colors if hasattr(mesh, 'colors') else None
        elif hasattr(mesh, 'points'):
            self.points = np.array(mesh.points)
            self.colors = None
        self._render()
        self._update_labels()

    def _render(self):
        self.ax.clear()

        if self.points is None or len(self.points) == 0:
            self.canvas.draw()
            return

        points = self.points

        # Subsample if too many points
        max_points = 50000
        if len(points) > max_points:
            indices = np.random.choice(len(points), max_points, replace=False)
            points = points[indices]
            colors = self.colors[indices] if self.colors is not None else None
        else:
            colors = self.colors

        x, y, z = points[:, 0], points[:, 1], points[:, 2]

        if colors is not None:
            if colors.max() > 1.0:
                colors = colors.astype(np.float32) / 255.0
            # Ensure colors have correct shape
            if len(colors.shape) == 2 and colors.shape[1] >= 3:
                c = colors[:, :3]
            else:
                c = 'blue'
        else:
            c = 'blue'

        self.ax.scatter(x, y, z, c=c, s=self.point_size, marker='.')

        # Set equal aspect ratio
        max_range = np.array([x.max()-x.min(), y.max()-y.min(), z.max()-z.min()]).max() / 2.0
        mid_x = (x.max()+x.min()) * 0.5
        mid_y = (y.max()+y.min()) * 0.5
        mid_z = (z.max()+z.min()) * 0.5
        self.ax.set_xlim(mid_x - max_range, mid_x + max_range)
        self.ax.set_ylim(mid_y - max_range, mid_y + max_range)
        self.ax.set_zlim(mid_z - max_range, mid_z + max_range)

        self.ax.set_xlabel('X')
        self.ax.set_ylabel('Y')
        self.ax.set_zlabel('Z')

        self.canvas.draw()

    def reset_view(self):
        self.ax.view_init(elev=30, azim=45)
        self.canvas.draw()

    def _increase_point_size(self):
        self.point_size = min(20, self.point_size + 1)
        self._render()

    def _decrease_point_size(self):
        self.point_size = max(1, self.point_size - 1)
        self._render()

    def set_cameras(self, cameras, scale: float = 0.1):
        # Draw camera positions
        if cameras and self.ax:
            for cam in cameras:
                center = cam.center
                self.ax.scatter([center[0]], [center[1]], [center[2]],
                              c='red', s=50, marker='^')
            self.canvas.draw()

    def clear(self):
        self.points = None
        self.colors = None
        self.ax.clear()
        self.canvas.draw()
        self._update_labels()
