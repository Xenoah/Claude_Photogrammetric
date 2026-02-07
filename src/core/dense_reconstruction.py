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
                 patch_size: int = 7,
                 max_depth: float = 100.0):
        self.num_disparities = num_disparities
        self.block_size = block_size
        self.patch_size = patch_size
        self.max_depth = max_depth

    def compute_dense_points(self, img1: np.ndarray, img2: np.ndarray,
                            cam1: Camera, cam2: Camera,
                            downsample: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """Compute dense points using patch matching between two views."""

        h, w = img1.shape[:2]

        # Downsample for speed
        if downsample > 1:
            img1_small = cv2.resize(img1, (w // downsample, h // downsample))
            img2_small = cv2.resize(img2, (w // downsample, h // downsample))
            scale = downsample
        else:
            img1_small = img1
            img2_small = img2
            scale = 1

        h_s, w_s = img1_small.shape[:2]

        # Convert to grayscale
        gray1 = cv2.cvtColor(img1_small, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2_small, cv2.COLOR_BGR2GRAY)

        # Compute fundamental matrix
        F = self._compute_fundamental(cam1, cam2)

        points_3d = []
        colors = []

        # Sample grid points
        step = max(4, self.patch_size // 2)
        half_patch = self.patch_size // 2

        for y in range(half_patch, h_s - half_patch, step):
            for x in range(half_patch, w_s - half_patch, step):
                # Get patch from image 1
                patch1 = gray1[y - half_patch:y + half_patch + 1,
                              x - half_patch:x + half_patch + 1]

                # Compute epipolar line in image 2
                pt1 = np.array([x * scale, y * scale, 1.0])
                epiline = F @ pt1

                # Search along epipolar line
                best_match = self._search_epipolar(
                    gray2, patch1, epiline, x, y, w_s, h_s, half_patch
                )

                if best_match is not None:
                    x2, y2, score = best_match

                    if score < 0.1:  # Good match threshold
                        # Triangulate
                        pt1_full = np.array([[x * scale, y * scale]], dtype=np.float64)
                        pt2_full = np.array([[x2 * scale, y2 * scale]], dtype=np.float64)

                        pt3d = self._triangulate_point(pt1_full, pt2_full, cam1, cam2)

                        if pt3d is not None:
                            points_3d.append(pt3d)
                            # Get color
                            color = img1_small[y, x]
                            colors.append(color[:3] if len(color) >= 3 else [color]*3)

        if not points_3d:
            return np.array([]), np.array([])

        return np.array(points_3d), np.array(colors)

    def _compute_fundamental(self, cam1: Camera, cam2: Camera) -> np.ndarray:
        """Compute fundamental matrix from two cameras."""
        P1 = cam1.P
        P2 = cam2.P

        # F = e2_x @ P2 @ pinv(P1)
        # Simplified: use essential matrix approach
        R = cam2.R @ cam1.R.T
        t = cam2.t - cam2.R @ cam1.R.T @ cam1.t

        # Essential matrix
        tx = np.array([
            [0, -t[2], t[1]],
            [t[2], 0, -t[0]],
            [-t[1], t[0], 0]
        ])
        E = tx @ R

        # Fundamental matrix
        K1_inv = np.linalg.inv(cam1.intrinsics.K)
        K2_inv = np.linalg.inv(cam2.intrinsics.K)
        F = K2_inv.T @ E @ K1_inv

        return F

    def _search_epipolar(self, img2: np.ndarray, patch1: np.ndarray,
                        epiline: np.ndarray, x1: int, y1: int,
                        w: int, h: int, half_patch: int) -> Optional[Tuple[int, int, float]]:
        """Search for matching patch along epipolar line."""
        a, b, c = epiline

        best_x, best_y = None, None
        best_score = float('inf')

        # Search range
        search_range = min(w // 2, 200)

        for dx in range(-search_range, search_range, 2):
            x2 = x1 + dx
            if x2 < half_patch or x2 >= w - half_patch:
                continue

            # Find y on epipolar line
            if abs(b) > 1e-6:
                y2 = int(-(a * x2 + c) / b)
            else:
                y2 = y1

            if y2 < half_patch or y2 >= h - half_patch:
                continue

            # Get patch from image 2
            patch2 = img2[y2 - half_patch:y2 + half_patch + 1,
                         x2 - half_patch:x2 + half_patch + 1]

            if patch2.shape != patch1.shape:
                continue

            # Normalized cross-correlation
            score = self._ncc(patch1, patch2)

            if score < best_score:
                best_score = score
                best_x, best_y = x2, y2

        if best_x is not None:
            return (best_x, best_y, best_score)
        return None

    def _ncc(self, patch1: np.ndarray, patch2: np.ndarray) -> float:
        """Normalized cross-correlation (returns 1 - NCC, so lower is better)."""
        p1 = patch1.astype(np.float64).ravel()
        p2 = patch2.astype(np.float64).ravel()

        p1 = p1 - p1.mean()
        p2 = p2 - p2.mean()

        norm1 = np.linalg.norm(p1)
        norm2 = np.linalg.norm(p2)

        if norm1 < 1e-6 or norm2 < 1e-6:
            return 1.0

        ncc = np.dot(p1, p2) / (norm1 * norm2)
        return 1.0 - ncc

    def _triangulate_point(self, pt1: np.ndarray, pt2: np.ndarray,
                          cam1: Camera, cam2: Camera) -> Optional[np.ndarray]:
        """Triangulate a single point from two views."""
        P1 = cam1.P
        P2 = cam2.P

        pts_4d = cv2.triangulatePoints(P1, P2, pt1.T, pt2.T)
        pt3d = (pts_4d[:3] / pts_4d[3]).ravel()

        # Validate: point should be in front of both cameras
        pt_cam1 = cam1.R @ pt3d + cam1.t
        pt_cam2 = cam2.R @ pt3d + cam2.t

        if pt_cam1[2] < 0.1 or pt_cam2[2] < 0.1:
            return None

        if pt_cam1[2] > self.max_depth or pt_cam2[2] > self.max_depth:
            return None

        # Check reprojection error
        proj1 = cam1.project(pt3d.reshape(1, 3))[0]
        proj2 = cam2.project(pt3d.reshape(1, 3))[0]

        err1 = np.linalg.norm(proj1 - pt1[0])
        err2 = np.linalg.norm(proj2 - pt2[0])

        if err1 > 5.0 or err2 > 5.0:
            return None

        return pt3d

    def multi_view_stereo(self, images: List[np.ndarray],
                         cameras: List[Camera],
                         sparse_points: Optional[np.ndarray] = None,
                         sparse_colors: Optional[np.ndarray] = None,
                         progress_callback=None) -> PointCloud:
        """Compute dense reconstruction from multiple views."""

        if len(cameras) < 2:
            if sparse_points is not None:
                return PointCloud(points=sparse_points, colors=sparse_colors)
            return PointCloud(points=np.array([]))

        all_points = []
        all_colors = []

        # Add sparse points first
        if sparse_points is not None and len(sparse_points) > 0:
            all_points.append(sparse_points)
            if sparse_colors is not None:
                all_colors.append(sparse_colors)
            else:
                all_colors.append(np.full((len(sparse_points), 3), 128, dtype=np.uint8))

        n_pairs = len(cameras) - 1

        # Process consecutive pairs
        for i in range(n_pairs):
            if progress_callback:
                progress_callback((i + 1) / n_pairs)

            pts, cols = self.compute_dense_points(
                images[i], images[i + 1],
                cameras[i], cameras[i + 1],
                downsample=2
            )

            if len(pts) > 0:
                all_points.append(pts)
                all_colors.append(cols)

        # Also process some skip pairs for more coverage
        if len(cameras) >= 3:
            for i in range(0, len(cameras) - 2, 2):
                pts, cols = self.compute_dense_points(
                    images[i], images[i + 2],
                    cameras[i], cameras[i + 2],
                    downsample=3
                )
                if len(pts) > 0:
                    all_points.append(pts)
                    all_colors.append(cols)

        if not all_points:
            return PointCloud(points=np.array([]))

        points = np.vstack(all_points)
        colors = np.vstack(all_colors)

        # Remove outliers
        points, colors = self._filter_outliers(points, colors)

        return PointCloud(points=points, colors=colors)

    def _filter_outliers(self, points: np.ndarray, colors: np.ndarray,
                        k: int = 10, std_mult: float = 2.0) -> Tuple[np.ndarray, np.ndarray]:
        """Remove statistical outliers."""
        if len(points) < k + 1:
            return points, colors

        from scipy.spatial import KDTree

        tree = KDTree(points)
        distances, _ = tree.query(points, k=k + 1)
        mean_dist = distances[:, 1:].mean(axis=1)

        threshold = np.mean(mean_dist) + std_mult * np.std(mean_dist)
        mask = mean_dist < threshold

        return points[mask], colors[mask]
