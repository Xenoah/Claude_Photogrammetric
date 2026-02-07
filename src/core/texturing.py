import cv2
import numpy as np
from typing import List, Tuple
from .meshing import Mesh
from ..utils.camera import Camera


class TextureMapper:
    def __init__(self, texture_size: int = 4096):
        self.texture_size = texture_size

    def project_texture(self, mesh: Mesh,
                       images: List[np.ndarray],
                       cameras: List[Camera]) -> Tuple[Mesh, np.ndarray]:
        texture = np.zeros((self.texture_size, self.texture_size, 3), dtype=np.uint8)
        return mesh, texture

    def export_textured_mesh(self, mesh: Mesh,
                            texture: np.ndarray,
                            output_path: str):
        pass  # Placeholder
