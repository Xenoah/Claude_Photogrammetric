from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QListWidget, QListWidgetItem,
    QPushButton, QLabel, QFileDialog, QProgressBar
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap, QImage
import cv2
import numpy as np
from pathlib import Path
from typing import List


class ImageThumbnail(QListWidgetItem):
    def __init__(self, image_path: str, thumbnail_size: int = 100):
        super().__init__()
        self.image_path = image_path
        self.thumbnail_size = thumbnail_size

        self._create_thumbnail()

    def _create_thumbnail(self):
        img = cv2.imread(self.image_path)
        if img is None:
            self.setText(Path(self.image_path).name)
            return

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        scale = self.thumbnail_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

        qimg = QImage(img.data, new_w, new_h, new_w * 3, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        self.setIcon(QIcon(pixmap))

        self.setText(Path(self.image_path).name)
        self.setToolTip(self.image_path)


class ImagePanel(QWidget):
    images_added = pyqtSignal(list)
    image_selected = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_paths: List[str] = []
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        header = QHBoxLayout()
        self.title_label = QLabel("Images (0)")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        header.addWidget(self.title_label)
        header.addStretch()
        layout.addLayout(header)

        self.image_list = QListWidget()
        self.image_list.setViewMode(QListWidget.ViewMode.IconMode)
        self.image_list.setIconSize(self.image_list.iconSize())
        self.image_list.setSpacing(5)
        self.image_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.image_list.setDragDropMode(QListWidget.DragDropMode.NoDragDrop)
        self.image_list.itemClicked.connect(self._on_item_clicked)
        layout.addWidget(self.image_list)

        button_layout = QHBoxLayout()

        self.add_button = QPushButton("Add Images")
        self.add_button.clicked.connect(self._add_images)
        button_layout.addWidget(self.add_button)

        self.add_folder_button = QPushButton("Add Folder")
        self.add_folder_button.clicked.connect(self._add_folder)
        button_layout.addWidget(self.add_folder_button)

        self.clear_button = QPushButton("Clear")
        self.clear_button.clicked.connect(self._clear_images)
        button_layout.addWidget(self.clear_button)

        layout.addLayout(button_layout)

        self.setAcceptDrops(True)

    def _add_images(self):
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Images", "",
            "Images (*.jpg *.jpeg *.png *.tif *.tiff *.bmp)"
        )
        if files:
            self._add_image_files(files)

    def _add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            from ..io.image_loader import ImageLoader
            files = ImageLoader.find_images(folder)
            if files:
                self._add_image_files(files)

    def _add_image_files(self, files: List[str]):
        new_files = []
        for f in files:
            if f not in self.image_paths:
                self.image_paths.append(f)
                new_files.append(f)
                item = ImageThumbnail(f)
                self.image_list.addItem(item)

        self._update_title()
        if new_files:
            self.images_added.emit(new_files)

    def _clear_images(self):
        self.image_list.clear()
        self.image_paths.clear()
        self._update_title()

    def _update_title(self):
        self.title_label.setText(f"Images ({len(self.image_paths)})")

    def _on_item_clicked(self, item: ImageThumbnail):
        if isinstance(item, ImageThumbnail):
            self.image_selected.emit(item.image_path)

    def get_image_paths(self) -> List[str]:
        return self.image_paths.copy()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        files = []
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if Path(path).suffix.lower() in {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}:
                files.append(path)
            elif Path(path).is_dir():
                from ..io.image_loader import ImageLoader
                files.extend(ImageLoader.find_images(path))

        if files:
            self._add_image_files(files)
