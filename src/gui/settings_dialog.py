from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QComboBox, QSpinBox, QDoubleSpinBox,
    QPushButton, QTabWidget, QWidget, QGroupBox,
    QCheckBox, QLineEdit, QFileDialog
)
from PyQt6.QtCore import Qt


class SettingsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(450)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        tabs = QTabWidget()

        # Feature Extraction Tab
        feature_tab = QWidget()
        feature_layout = QVBoxLayout(feature_tab)

        feature_group = QGroupBox("Feature Detection")
        feature_form = QFormLayout(feature_group)

        self.feature_type = QComboBox()
        self.feature_type.addItems(["SIFT", "ORB", "AKAZE"])
        feature_form.addRow("Feature Type:", self.feature_type)

        self.max_features = QSpinBox()
        self.max_features.setRange(1000, 100000)
        self.max_features.setValue(16000)
        self.max_features.setSingleStep(2000)
        feature_form.addRow("Max Features:", self.max_features)

        feature_layout.addWidget(feature_group)

        match_group = QGroupBox("Feature Matching")
        match_form = QFormLayout(match_group)

        self.match_ratio = QDoubleSpinBox()
        self.match_ratio.setRange(0.5, 0.95)
        self.match_ratio.setValue(0.75)
        self.match_ratio.setSingleStep(0.05)
        match_form.addRow("Ratio Threshold:", self.match_ratio)

        self.min_matches = QSpinBox()
        self.min_matches.setRange(10, 200)
        self.min_matches.setValue(20)
        match_form.addRow("Min Matches:", self.min_matches)

        feature_layout.addWidget(match_group)
        feature_layout.addStretch()

        tabs.addTab(feature_tab, "Features")

        # Reconstruction Tab
        recon_tab = QWidget()
        recon_layout = QVBoxLayout(recon_tab)

        dense_group = QGroupBox("Dense Reconstruction")
        dense_form = QFormLayout(dense_group)

        self.num_disparities = QSpinBox()
        self.num_disparities.setRange(16, 256)
        self.num_disparities.setValue(128)
        self.num_disparities.setSingleStep(16)
        dense_form.addRow("Num Disparities:", self.num_disparities)

        self.block_size = QSpinBox()
        self.block_size.setRange(3, 21)
        self.block_size.setValue(5)
        self.block_size.setSingleStep(2)
        dense_form.addRow("Block Size:", self.block_size)

        recon_layout.addWidget(dense_group)

        mesh_group = QGroupBox("Mesh Generation")
        mesh_form = QFormLayout(mesh_group)

        self.mesh_method = QComboBox()
        self.mesh_method.addItems(["Poisson", "Ball Pivoting", "Alpha Shape"])
        mesh_form.addRow("Method:", self.mesh_method)

        self.mesh_depth = QSpinBox()
        self.mesh_depth.setRange(6, 12)
        self.mesh_depth.setValue(9)
        mesh_form.addRow("Poisson Depth:", self.mesh_depth)

        self.target_triangles = QSpinBox()
        self.target_triangles.setRange(10000, 1000000)
        self.target_triangles.setValue(100000)
        self.target_triangles.setSingleStep(10000)
        mesh_form.addRow("Target Triangles:", self.target_triangles)

        recon_layout.addWidget(mesh_group)
        recon_layout.addStretch()

        tabs.addTab(recon_tab, "Reconstruction")

        # Output Tab
        output_tab = QWidget()
        output_layout = QVBoxLayout(output_tab)

        output_group = QGroupBox("Output Settings")
        output_form = QFormLayout(output_group)

        output_dir_layout = QHBoxLayout()
        self.output_dir = QLineEdit()
        self.output_dir.setPlaceholderText("Select output directory...")
        output_dir_layout.addWidget(self.output_dir)

        browse_btn = QPushButton("Browse...")
        browse_btn.clicked.connect(self._browse_output_dir)
        output_dir_layout.addWidget(browse_btn)

        output_form.addRow("Output Directory:", output_dir_layout)

        self.export_format = QComboBox()
        self.export_format.addItems(["PLY", "OBJ", "glTF", "GLB", "STL"])
        output_form.addRow("Export Format:", self.export_format)

        self.texture_size = QComboBox()
        self.texture_size.addItems(["1024", "2048", "4096", "8192"])
        self.texture_size.setCurrentText("4096")
        output_form.addRow("Texture Size:", self.texture_size)

        output_layout.addWidget(output_group)
        output_layout.addStretch()

        tabs.addTab(output_tab, "Output")

        layout.addWidget(tabs)

        button_layout = QHBoxLayout()
        button_layout.addStretch()

        reset_btn = QPushButton("Reset to Defaults")
        reset_btn.clicked.connect(self._reset_defaults)
        button_layout.addWidget(reset_btn)

        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(self.reject)
        button_layout.addWidget(cancel_btn)

        ok_btn = QPushButton("OK")
        ok_btn.clicked.connect(self.accept)
        ok_btn.setDefault(True)
        button_layout.addWidget(ok_btn)

        layout.addLayout(button_layout)

    def _browse_output_dir(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if dir_path:
            self.output_dir.setText(dir_path)

    def _reset_defaults(self):
        self.feature_type.setCurrentText("SIFT")
        self.max_features.setValue(8000)
        self.match_ratio.setValue(0.75)
        self.min_matches.setValue(20)
        self.num_disparities.setValue(128)
        self.block_size.setValue(5)
        self.mesh_method.setCurrentText("Poisson")
        self.mesh_depth.setValue(9)
        self.target_triangles.setValue(100000)
        self.export_format.setCurrentText("PLY")
        self.texture_size.setCurrentText("4096")

    def get_settings(self) -> dict:
        return {
            'feature_type': self.feature_type.currentText(),
            'max_features': self.max_features.value(),
            'match_ratio': self.match_ratio.value(),
            'min_matches': self.min_matches.value(),
            'num_disparities': self.num_disparities.value(),
            'block_size': self.block_size.value(),
            'mesh_method': self.mesh_method.currentText(),
            'mesh_depth': self.mesh_depth.value(),
            'target_triangles': self.target_triangles.value(),
            'output_dir': self.output_dir.text(),
            'export_format': self.export_format.currentText().lower(),
            'texture_size': int(self.texture_size.currentText())
        }

    def set_settings(self, settings: dict):
        if 'feature_type' in settings:
            self.feature_type.setCurrentText(settings['feature_type'])
        if 'max_features' in settings:
            self.max_features.setValue(settings['max_features'])
        if 'match_ratio' in settings:
            self.match_ratio.setValue(settings['match_ratio'])
        if 'min_matches' in settings:
            self.min_matches.setValue(settings['min_matches'])
        if 'num_disparities' in settings:
            self.num_disparities.setValue(settings['num_disparities'])
        if 'block_size' in settings:
            self.block_size.setValue(settings['block_size'])
        if 'mesh_method' in settings:
            self.mesh_method.setCurrentText(settings['mesh_method'])
        if 'mesh_depth' in settings:
            self.mesh_depth.setValue(settings['mesh_depth'])
        if 'target_triangles' in settings:
            self.target_triangles.setValue(settings['target_triangles'])
        if 'output_dir' in settings:
            self.output_dir.setText(settings['output_dir'])
        if 'export_format' in settings:
            self.export_format.setCurrentText(settings['export_format'].upper())
        if 'texture_size' in settings:
            self.texture_size.setCurrentText(str(settings['texture_size']))
