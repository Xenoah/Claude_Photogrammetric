import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from dataclasses import dataclass

from .feature_matching import MatchResult
from ..utils.camera import Camera, CameraIntrinsics


@dataclass
class Track:
    point_3d: np.ndarray
    observations: Dict[int, int]  # image_idx -> keypoint_idx
    color: Optional[np.ndarray] = None


class SfMPipeline:
    def __init__(self, intrinsics: CameraIntrinsics):
        self.intrinsics = intrinsics
        self.cameras: Dict[int, Camera] = {}
        self.tracks: List[Track] = []
        self.registered_images: set = set()

    def initialize(self, match: MatchResult,
                   kp1: List[cv2.KeyPoint],
                   kp2: List[cv2.KeyPoint]) -> bool:
        K = self.intrinsics.K
        pts1 = match.pts1
        pts2 = match.pts2

        E, mask = cv2.findEssentialMat(
            pts1, pts2, K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=1.0
        )

        if E is None:
            return False

        mask = mask.ravel().astype(bool)
        pts1_inlier = pts1[mask]
        pts2_inlier = pts2[mask]

        _, R, t, pose_mask = cv2.recoverPose(E, pts1_inlier, pts2_inlier, K)
        pose_mask = pose_mask.ravel() > 0

        self.cameras[match.idx1] = Camera(self.intrinsics)
        self.cameras[match.idx2] = Camera(self.intrinsics, R, t.ravel())
        self.registered_images.add(match.idx1)
        self.registered_images.add(match.idx2)

        P1 = self.cameras[match.idx1].P
        P2 = self.cameras[match.idx2].P

        pts1_filtered = pts1_inlier[pose_mask]
        pts2_filtered = pts2_inlier[pose_mask]

        points_4d = cv2.triangulatePoints(P1, P2, pts1_filtered.T, pts2_filtered.T)
        points_3d = (points_4d[:3] / points_4d[3]).T

        valid = self._check_triangulation(points_3d,
                                          self.cameras[match.idx1],
                                          self.cameras[match.idx2])

        for i, (pt3d, v) in enumerate(zip(points_3d, valid)):
            if v:
                track = Track(
                    point_3d=pt3d,
                    observations={match.idx1: i, match.idx2: i}
                )
                self.tracks.append(track)

        return len(self.tracks) > 10

    def _check_triangulation(self, points_3d: np.ndarray,
                            cam1: Camera, cam2: Camera) -> np.ndarray:
        c1 = cam1.center
        c2 = cam2.center

        valid = np.ones(len(points_3d), dtype=bool)

        for i, pt in enumerate(points_3d):
            d1 = pt - c1
            d2 = pt - c2

            z1 = cam1.R[2] @ (pt - cam1.center)
            z2 = cam2.R[2] @ (pt - cam2.center)

            if z1 < 0.1 or z2 < 0.1:
                valid[i] = False
                continue

            cos_angle = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2))
            angle = np.arccos(np.clip(cos_angle, -1, 1))

            if angle < np.deg2rad(2):
                valid[i] = False

        return valid

    def register_image(self, image_idx: int,
                      keypoints: List[cv2.KeyPoint],
                      matches_with_registered: List[MatchResult]) -> bool:
        points_3d = []
        points_2d = []

        for match in matches_with_registered:
            if match.idx1 == image_idx:
                other_idx = match.idx2
                pts_this = match.pts1
                pts_other = match.pts2
            else:
                other_idx = match.idx1
                pts_this = match.pts2
                pts_other = match.pts1

            if other_idx not in self.registered_images:
                continue

            for track in self.tracks:
                if other_idx in track.observations:
                    kp_idx_other = track.observations[other_idx]
                    for i, (pt_this, pt_other) in enumerate(zip(pts_this, pts_other)):
                        kp_other = keypoints[kp_idx_other] if kp_idx_other < len(keypoints) else None
                        if kp_other and np.allclose(pt_other, kp_other.pt, atol=2.0):
                            points_3d.append(track.point_3d)
                            points_2d.append(pt_this)
                            break

        if len(points_3d) < 6:
            return False

        points_3d = np.array(points_3d, dtype=np.float64)
        points_2d = np.array(points_2d, dtype=np.float64)

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            points_3d, points_2d,
            self.intrinsics.K,
            self.intrinsics.dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success or inliers is None or len(inliers) < 6:
            return False

        R, _ = cv2.Rodrigues(rvec)

        self.cameras[image_idx] = Camera(self.intrinsics, R, tvec.ravel())
        self.registered_images.add(image_idx)

        return True

    def triangulate_new_points(self, matches: List[MatchResult],
                               keypoints_list: List[List[cv2.KeyPoint]]) -> int:
        new_tracks = 0

        for match in matches:
            if match.idx1 not in self.registered_images:
                continue
            if match.idx2 not in self.registered_images:
                continue

            cam1 = self.cameras[match.idx1]
            cam2 = self.cameras[match.idx2]

            P1 = cam1.P
            P2 = cam2.P

            for i, (pt1, pt2) in enumerate(zip(match.pts1, match.pts2)):
                already_tracked = False
                for track in self.tracks:
                    if match.idx1 in track.observations or match.idx2 in track.observations:
                        already_tracked = True
                        break

                if already_tracked:
                    continue

                points_4d = cv2.triangulatePoints(
                    P1, P2,
                    pt1.reshape(2, 1),
                    pt2.reshape(2, 1)
                )
                pt3d = (points_4d[:3] / points_4d[3]).ravel()

                z1 = cam1.R[2] @ (pt3d - cam1.center)
                z2 = cam2.R[2] @ (pt3d - cam2.center)

                if z1 > 0.1 and z2 > 0.1:
                    track = Track(
                        point_3d=pt3d,
                        observations={match.idx1: i, match.idx2: i}
                    )
                    self.tracks.append(track)
                    new_tracks += 1

        return new_tracks

    def bundle_adjustment(self, n_iterations: int = 10):
        if len(self.cameras) < 2 or len(self.tracks) < 10:
            return

        camera_indices = sorted(self.cameras.keys())
        cam_idx_map = {idx: i for i, idx in enumerate(camera_indices)}

        n_cameras = len(camera_indices)
        n_points = len(self.tracks)

        camera_params = np.zeros(n_cameras * 6)
        for i, cam_idx in enumerate(camera_indices):
            cam = self.cameras[cam_idx]
            rvec, _ = cv2.Rodrigues(cam.R)
            camera_params[i*6:i*6+3] = rvec.ravel()
            camera_params[i*6+3:i*6+6] = cam.t

        points_3d = np.array([t.point_3d for t in self.tracks])

        observations = []
        camera_indices_obs = []
        point_indices = []

        for pt_idx, track in enumerate(self.tracks):
            for img_idx, kp_idx in track.observations.items():
                if img_idx in cam_idx_map:
                    observations.append([0, 0])  # placeholder
                    camera_indices_obs.append(cam_idx_map[img_idx])
                    point_indices.append(pt_idx)

        if len(observations) < 10:
            return

        observations = np.array(observations)
        camera_indices_obs = np.array(camera_indices_obs)
        point_indices = np.array(point_indices)

        K = self.intrinsics.K

        def project(points, camera_params, K):
            rvec = camera_params[:3]
            tvec = camera_params[3:6]
            R, _ = cv2.Rodrigues(rvec)
            projected = (R @ points.T).T + tvec
            projected = projected[:, :2] / projected[:, 2:3]
            projected = projected @ K[:2, :2].T + K[:2, 2]
            return projected

        def residuals(params, n_cameras, n_points, camera_indices, point_indices,
                     observations, K):
            camera_params = params[:n_cameras * 6].reshape(n_cameras, 6)
            points_3d = params[n_cameras * 6:].reshape(n_points, 3)

            residual = []
            for obs, cam_idx, pt_idx in zip(observations, camera_indices, point_indices):
                projected = project(
                    points_3d[pt_idx:pt_idx+1],
                    camera_params[cam_idx],
                    K
                )
                residual.extend((projected[0] - obs).tolist())

            return np.array(residual)

        x0 = np.hstack([camera_params, points_3d.ravel()])

        result = least_squares(
            residuals, x0,
            args=(n_cameras, n_points, camera_indices_obs, point_indices,
                  observations, K),
            max_nfev=n_iterations,
            verbose=0
        )

        optimized = result.x
        optimized_cameras = optimized[:n_cameras * 6].reshape(n_cameras, 6)
        optimized_points = optimized[n_cameras * 6:].reshape(n_points, 3)

        for i, cam_idx in enumerate(camera_indices):
            rvec = optimized_cameras[i, :3]
            tvec = optimized_cameras[i, 3:6]
            R, _ = cv2.Rodrigues(rvec)
            self.cameras[cam_idx] = Camera(self.intrinsics, R, tvec)

        for i, track in enumerate(self.tracks):
            track.point_3d = optimized_points[i]

    def get_point_cloud(self) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        points = np.array([t.point_3d for t in self.tracks])
        colors = None
        if self.tracks and self.tracks[0].color is not None:
            colors = np.array([t.color for t in self.tracks])
        return points, colors

    def get_cameras(self) -> List[Camera]:
        return [self.cameras[i] for i in sorted(self.cameras.keys())]
