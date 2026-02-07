from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QTextEdit
)
from PyQt6.QtCore import Qt, pyqtSignal


class ProgressPanel(QWidget):
    cancel_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._setup_ui()
        self._is_processing = False

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        header = QHBoxLayout()
        self.title_label = QLabel("Progress")
        self.title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        header.addWidget(self.title_label)
        header.addStretch()
        layout.addLayout(header)

        self.status_label = QLabel("Ready")
        layout.addWidget(self.status_label)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)

        self.sub_progress_bar = QProgressBar()
        self.sub_progress_bar.setRange(0, 100)
        self.sub_progress_bar.setValue(0)
        self.sub_progress_bar.setVisible(False)
        layout.addWidget(self.sub_progress_bar)

        self.log_output = QTextEdit()
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumHeight(150)
        self.log_output.setStyleSheet("""
            QTextEdit {
                background-color: #1e1e1e;
                color: #d4d4d4;
                font-family: monospace;
                font-size: 11px;
            }
        """)
        layout.addWidget(self.log_output)

        button_layout = QHBoxLayout()
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setEnabled(False)
        self.cancel_button.clicked.connect(self._on_cancel)
        button_layout.addStretch()
        button_layout.addWidget(self.cancel_button)
        layout.addLayout(button_layout)

    def start_processing(self, task_name: str):
        self._is_processing = True
        self.status_label.setText(f"Processing: {task_name}")
        self.progress_bar.setValue(0)
        self.cancel_button.setEnabled(True)
        self.log(f"Started: {task_name}")

    def finish_processing(self, success: bool = True):
        self._is_processing = False
        status = "Completed" if success else "Failed"
        self.status_label.setText(status)
        self.progress_bar.setValue(100 if success else 0)
        self.sub_progress_bar.setVisible(False)
        self.cancel_button.setEnabled(False)
        self.log(f"Finished: {status}")

    def update_progress(self, value: int, message: str = None):
        self.progress_bar.setValue(value)
        if message:
            self.status_label.setText(message)

    def update_sub_progress(self, value: int, visible: bool = True):
        self.sub_progress_bar.setVisible(visible)
        self.sub_progress_bar.setValue(value)

    def log(self, message: str):
        self.log_output.append(message)
        scrollbar = self.log_output.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def clear_log(self):
        self.log_output.clear()

    def _on_cancel(self):
        if self._is_processing:
            self.log("Cancellation requested...")
            self.cancel_requested.emit()

    def is_processing(self) -> bool:
        return self._is_processing
