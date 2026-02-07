import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class CameraIntrinsics:
    fx: float  # focal length x
    fy: float  # focal length y
    cx: float  # principal point x
    cy: float  # principal point y
    width: int
    height: int
    k1: float = 0.0  # radial distortion
    k2: float = 0.0
    p1: float = 0.0  # tangential distortion
    p2: float = 0.0

    @property
    def K(self) -> np.ndarray:
        return np.array([
            [self.fx, 0, self.cx],
            [0, self.fy, self.cy],
            [0, 0, 1]
        ], dtype=np.float64)

    @property
    def dist_coeffs(self) -> np.ndarray:
        return np.array([self.k1, self.k2, self.p1, self.p2], dtype=np.float64)

    @classmethod
    def from_focal_length(cls, focal_length_mm: float, sensor_width_mm: float,
                          width: int, height: int) -> 'CameraIntrinsics':
        fx = fy = focal_length_mm * width / sensor_width_mm
        cx = width / 2.0
        cy = height / 2.0
        return cls(fx=fx, fy=fy, cx=cx, cy=cy, width=width, height=height)

    @classmethod
    def from_exif(cls, exif_data: dict, width: int, height: int) -> 'CameraIntrinsics':
        focal_length = exif_data.get('FocalLength', 35.0)
        focal_length_35mm = exif_data.get('FocalLengthIn35mmFilm')

        if focal_length_35mm:
            crop_factor = focal_length_35mm / focal_length
            sensor_width = 36.0 / crop_factor
        else:
            sensor_width = 36.0  # assume full frame

        return cls.from_focal_length(focal_length, sensor_width, width, height)


class Camera:
    def __init__(self, intrinsics: CameraIntrinsics,
                 R: Optional[np.ndarray] = None,
                 t: Optional[np.ndarray] = None):
        self.intrinsics = intrinsics
        self.R = R if R is not None else np.eye(3, dtype=np.float64)
        self.t = t if t is not None else np.zeros(3, dtype=np.float64)

    @property
    def P(self) -> np.ndarray:
        Rt = np.hstack([self.R, self.t.reshape(3, 1)])
        return self.intrinsics.K @ Rt

    @property
    def center(self) -> np.ndarray:
        return -self.R.T @ self.t

    def project(self, points_3d: np.ndarray) -> np.ndarray:
        if points_3d.ndim == 1:
            points_3d = points_3d.reshape(1, 3)

        points_cam = (self.R @ points_3d.T).T + self.t
        points_2d = points_cam[:, :2] / points_cam[:, 2:3]

        K = self.intrinsics.K
        points_2d = points_2d @ K[:2, :2].T + K[:2, 2]

        return points_2d

    def to_dict(self) -> dict:
        return {
            'intrinsics': {
                'fx': self.intrinsics.fx,
                'fy': self.intrinsics.fy,
                'cx': self.intrinsics.cx,
                'cy': self.intrinsics.cy,
                'width': self.intrinsics.width,
                'height': self.intrinsics.height,
                'k1': self.intrinsics.k1,
                'k2': self.intrinsics.k2,
                'p1': self.intrinsics.p1,
                'p2': self.intrinsics.p2,
            },
            'R': self.R.tolist(),
            't': self.t.tolist()
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'Camera':
        intr = data['intrinsics']
        intrinsics = CameraIntrinsics(
            fx=intr['fx'], fy=intr['fy'],
            cx=intr['cx'], cy=intr['cy'],
            width=intr['width'], height=intr['height'],
            k1=intr.get('k1', 0), k2=intr.get('k2', 0),
            p1=intr.get('p1', 0), p2=intr.get('p2', 0)
        )
        R = np.array(data['R'], dtype=np.float64)
        t = np.array(data['t'], dtype=np.float64)
        return cls(intrinsics, R, t)
