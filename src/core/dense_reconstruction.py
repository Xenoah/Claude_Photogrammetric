import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

from ..utils.camera import Camera


@dataclass
class PointCloud:
    points: np.ndarray
    colors: Optional[np.ndarray] = None

    @property
    def n_points(self):
        return len(self.points) if self.points is not None else 0


class DenseReconstructor:
    def __init__(self, num_disparities: int = 128,
                 block_size: int = 5,
                 min_disparity: int = 0):
        self.num_disparities = num_disparities
        self.block_size = block_size
        self.min_disparity = min_disparity

    def compute_depth_map(self, img1: np.ndarray, img2: np.ndarray,
                         cam1: Camera, cam2: Camera) -> Tuple[np.ndarray, np.ndarray]:
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY) if len(img1.shape) == 3 else img1
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY) if len(img2.shape) == 3 else img2

        stereo = cv2.StereoSGBM_create(
            minDisparity=self.min_disparity,
            numDisparities=self.num_disparities,
            blockSize=self.block_size,
            P1=8 * self.block_size ** 2,
            P2=32 * self.block_size ** 2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

        disparity = stereo.compute(gray1, gray2).astype(np.float32) / 16.0
        return disparity, np.array([])

    def multi_view_stereo(self, images: List[np.ndarray],
                         cameras: List[Camera],
                         sparse_points: Optional[np.ndarray] = None,
                         progress_callback=None) -> PointCloud:
        # For now, return sparse points as the "dense" result
        if sparse_points is not None:
            return PointCloud(points=sparse_points)
        return PointCloud(points=np.array([]))
