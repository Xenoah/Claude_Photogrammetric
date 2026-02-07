import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from PIL import Image
from PIL.ExifTags import TAGS

from ..utils.camera import CameraIntrinsics


class ImageLoader:
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.tif', '.tiff', '.bmp'}

    def __init__(self):
        self.cache = {}

    def load_image(self, path: str, max_size: Optional[int] = None) -> np.ndarray:
        if path in self.cache:
            return self.cache[path]

        # Use PIL to handle Unicode paths on Windows
        try:
            pil_img = Image.open(path)
            img = np.array(pil_img)

            # Convert RGB to BGR for OpenCV compatibility
            if len(img.shape) == 3:
                if img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)

            pil_img.close()
        except Exception as e:
            raise ValueError(f"Could not load image: {path} - {e}")

        if max_size:
            h, w = img.shape[:2]
            if max(h, w) > max_size:
                scale = max_size / max(h, w)
                img = cv2.resize(img, None, fx=scale, fy=scale,
                               interpolation=cv2.INTER_AREA)

        return img

    def load_image_rgb(self, path: str, max_size: Optional[int] = None) -> np.ndarray:
        img = self.load_image(path, max_size)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def load_image_gray(self, path: str, max_size: Optional[int] = None) -> np.ndarray:
        img = self.load_image(path, max_size)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    def get_image_size(self, path: str) -> Tuple[int, int]:
        try:
            with Image.open(path) as img:
                return img.size  # (width, height)
        except Exception as e:
            raise ValueError(f"Could not load image: {path} - {e}")

    def extract_exif(self, path: str) -> Dict:
        try:
            with Image.open(path) as img:
                exif_data = img._getexif()
                if exif_data is None:
                    return {}

                result = {}
                for tag_id, value in exif_data.items():
                    tag = TAGS.get(tag_id, tag_id)
                    if tag in ['FocalLength', 'FocalLengthIn35mmFilm',
                              'Make', 'Model', 'ExifImageWidth', 'ExifImageHeight']:
                        if hasattr(value, 'numerator'):
                            value = float(value.numerator) / float(value.denominator)
                        result[tag] = value
                return result
        except Exception:
            return {}

    def get_camera_intrinsics(self, path: str) -> CameraIntrinsics:
        width, height = self.get_image_size(path)
        exif = self.extract_exif(path)

        if exif:
            return CameraIntrinsics.from_exif(exif, width, height)

        # Default: assume 35mm equivalent with standard lens
        return CameraIntrinsics.from_focal_length(
            focal_length_mm=35.0,
            sensor_width_mm=36.0,
            width=width,
            height=height
        )

    @staticmethod
    def find_images(directory: str) -> List[str]:
        path = Path(directory)
        images = []
        for ext in ImageLoader.SUPPORTED_FORMATS:
            images.extend(path.glob(f"*{ext}"))
            images.extend(path.glob(f"*{ext.upper()}"))
        return sorted([str(p) for p in images])

    def clear_cache(self):
        self.cache.clear()
