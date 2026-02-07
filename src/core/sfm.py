import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
from scipy.optimize import least_squares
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
        self.keypoints_list: List[List[cv2.KeyPoint]] = []
        self.images: List[np.ndarray] = []

    def set_data(self, keypoints_list: List[List[cv2.KeyPoint]], images: List[np.ndarray]):
        self.keypoints_list = keypoints_list
        self.images = images

    def find_best_initial_pair(self, matches: List[MatchResult]) -> Optional[MatchResult]:
        best_match = None
        best_score = 0

        for match in matches:
            num_matches = len(match.matches)
            if num_matches < 50:
                continue

            # Compute homography to check if points are coplanar
            H, mask_h = cv2.findHomography(match.pts1, match.pts2, cv2.RANSAC, 3.0)
            if mask_h is None:
                continue

            inliers_h = np.sum(mask_h)

            # Compute fundamental matrix
            F, mask_f = cv2.findFundamentalMat(match.pts1, match.pts2, cv2.FM_RANSAC, 3.0)
            if mask_f is None:
                continue

            inliers_f = np.sum(mask_f)

            # Good initial pair: many fundamental inliers, but not too many homography inliers
            # (indicates 3D structure, not planar scene)
            ratio = inliers_h / (inliers_f + 1e-6)
            score = inliers_f * (1.0 - min(ratio, 1.0) * 0.5)

            if score > best_score:
                best_score = score
                best_match = match

        return best_match if best_match else max(matches, key=lambda m: len(m.matches))

    def initialize(self, match: MatchResult,
                   kp1: List[cv2.KeyPoint],
                   kp2: List[cv2.KeyPoint]) -> bool:
        K = self.intrinsics.K
        pts1 = match.pts1
        pts2 = match.pts2

        # Find essential matrix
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

        # Recover pose
        _, R, t, pose_mask = cv2.recoverPose(E, pts1_inlier, pts2_inlier, K)
        pose_mask = pose_mask.ravel() > 0

        # Set up cameras
        self.cameras[match.idx1] = Camera(self.intrinsics)
        self.cameras[match.idx2] = Camera(self.intrinsics, R, t.ravel())
        self.registered_images.add(match.idx1)
        self.registered_images.add(match.idx2)

        # Triangulate points
        P1 = self.cameras[match.idx1].P
        P2 = self.cameras[match.idx2].P

        pts1_filtered = pts1_inlier[pose_mask]
        pts2_filtered = pts2_inlier[pose_mask]

        # Get original match indices for color lookup
        inlier_indices = np.where(mask)[0][pose_mask]

        points_4d = cv2.triangulatePoints(P1, P2, pts1_filtered.T, pts2_filtered.T)
        points_3d = (points_4d[:3] / points_4d[3]).T

        # Validate and add tracks
        for i, (pt3d, pt1, pt2) in enumerate(zip(points_3d, pts1_filtered, pts2_filtered)):
            if not self._is_valid_point(pt3d, self.cameras[match.idx1], self.cameras[match.idx2]):
                continue

            # Get color from first image
            color = self._get_point_color(match.idx1, pt1)

            # Find keypoint indices
            kp_idx1 = self._find_keypoint_index(kp1, pt1)
            kp_idx2 = self._find_keypoint_index(kp2, pt2)

            track = Track(
                point_3d=pt3d,
                observations={match.idx1: kp_idx1, match.idx2: kp_idx2},
                color=color
            )
            self.tracks.append(track)

        return len(self.tracks) > 20

    def _is_valid_point(self, pt3d: np.ndarray, cam1: Camera, cam2: Camera) -> bool:
        # Check if point is in front of both cameras
        pt_cam1 = cam1.R @ pt3d + cam1.t
        pt_cam2 = cam2.R @ pt3d + cam2.t

        if pt_cam1[2] < 0.1 or pt_cam2[2] < 0.1:
            return False

        # Check reprojection error
        proj1 = cam1.project(pt3d.reshape(1, 3))[0]
        proj2 = cam2.project(pt3d.reshape(1, 3))[0]

        # Check triangulation angle
        d1 = pt3d - cam1.center
        d2 = pt3d - cam2.center
        cos_angle = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2) + 1e-10)
        angle = np.arccos(np.clip(cos_angle, -1, 1))

        if angle < np.deg2rad(1):  # Too small angle
            return False

        return True

    def _get_point_color(self, img_idx: int, pt: np.ndarray) -> np.ndarray:
        if img_idx >= len(self.images) or self.images[img_idx] is None:
            return np.array([128, 128, 128], dtype=np.uint8)

        img = self.images[img_idx]
        x, y = int(pt[0]), int(pt[1])
        h, w = img.shape[:2]

        if 0 <= x < w and 0 <= y < h:
            color = img[y, x]
            if len(color) >= 3:
                return color[:3]
        return np.array([128, 128, 128], dtype=np.uint8)

    def _find_keypoint_index(self, keypoints: List[cv2.KeyPoint], pt: np.ndarray) -> int:
        min_dist = float('inf')
        min_idx = 0
        for i, kp in enumerate(keypoints):
            dist = np.linalg.norm(np.array(kp.pt) - pt)
            if dist < min_dist:
                min_dist = dist
                min_idx = i
        return min_idx

    def register_image(self, image_idx: int,
                      keypoints: List[cv2.KeyPoint],
                      matches_with_registered: List[MatchResult]) -> bool:
        # Collect 2D-3D correspondences
        points_3d = []
        points_2d = []

        for track in self.tracks:
            for other_idx, kp_idx in track.observations.items():
                if other_idx not in self.registered_images:
                    continue

                # Find matches with this track
                for match in matches_with_registered:
                    if match.idx1 == image_idx:
                        pts_this, pts_other = match.pts1, match.pts2
                        other = match.idx2
                    elif match.idx2 == image_idx:
                        pts_this, pts_other = match.pts2, match.pts1
                        other = match.idx1
                    else:
                        continue

                    if other != other_idx:
                        continue

                    # Check if any match corresponds to this track
                    other_kp = self.keypoints_list[other_idx][kp_idx] if other_idx < len(self.keypoints_list) else None
                    if other_kp is None:
                        continue

                    for pt_this, pt_other in zip(pts_this, pts_other):
                        if np.linalg.norm(pt_other - np.array(other_kp.pt)) < 3.0:
                            points_3d.append(track.point_3d)
                            points_2d.append(pt_this)
                            break

        if len(points_3d) < 10:
            return False

        points_3d = np.array(points_3d, dtype=np.float64)
        points_2d = np.array(points_2d, dtype=np.float64)

        # Solve PnP
        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            points_3d, points_2d,
            self.intrinsics.K,
            self.intrinsics.dist_coeffs,
            iterationsCount=1000,
            reprojectionError=4.0,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success or inliers is None or len(inliers) < 10:
            return False

        # Refine with all inliers
        cv2.solvePnPRefineLM(
            points_3d[inliers.ravel()],
            points_2d[inliers.ravel()],
            self.intrinsics.K,
            self.intrinsics.dist_coeffs,
            rvec, tvec
        )

        R, _ = cv2.Rodrigues(rvec)
        self.cameras[image_idx] = Camera(self.intrinsics, R, tvec.ravel())
        self.registered_images.add(image_idx)

        return True

    def triangulate_new_points(self, matches: List[MatchResult],
                               keypoints_list: List[List[cv2.KeyPoint]]) -> int:
        new_tracks = 0

        # Build existing observations map
        existing_obs = {}
        for track_idx, track in enumerate(self.tracks):
            for img_idx, kp_idx in track.observations.items():
                existing_obs[(img_idx, kp_idx)] = track_idx

        for match in matches:
            if match.idx1 not in self.registered_images:
                continue
            if match.idx2 not in self.registered_images:
                continue

            cam1 = self.cameras[match.idx1]
            cam2 = self.cameras[match.idx2]
            P1, P2 = cam1.P, cam2.P
            kp1 = keypoints_list[match.idx1]
            kp2 = keypoints_list[match.idx2]

            for pt1, pt2 in zip(match.pts1, match.pts2):
                kp_idx1 = self._find_keypoint_index(kp1, pt1)
                kp_idx2 = self._find_keypoint_index(kp2, pt2)

                # Skip if already tracked
                if (match.idx1, kp_idx1) in existing_obs or (match.idx2, kp_idx2) in existing_obs:
                    continue

                # Triangulate
                points_4d = cv2.triangulatePoints(
                    P1, P2,
                    pt1.reshape(2, 1),
                    pt2.reshape(2, 1)
                )
                pt3d = (points_4d[:3] / points_4d[3]).ravel()

                if not self._is_valid_point(pt3d, cam1, cam2):
                    continue

                # Check reprojection error
                proj1 = cam1.project(pt3d.reshape(1, 3))[0]
                proj2 = cam2.project(pt3d.reshape(1, 3))[0]
                err1 = np.linalg.norm(proj1 - pt1)
                err2 = np.linalg.norm(proj2 - pt2)

                if err1 > 4.0 or err2 > 4.0:
                    continue

                color = self._get_point_color(match.idx1, pt1)

                track = Track(
                    point_3d=pt3d,
                    observations={match.idx1: kp_idx1, match.idx2: kp_idx2},
                    color=color
                )
                self.tracks.append(track)
                existing_obs[(match.idx1, kp_idx1)] = len(self.tracks) - 1
                existing_obs[(match.idx2, kp_idx2)] = len(self.tracks) - 1
                new_tracks += 1

        return new_tracks

    def bundle_adjustment(self, n_iterations: int = 50):
        if len(self.cameras) < 2 or len(self.tracks) < 20:
            return

        camera_indices = sorted(self.cameras.keys())
        cam_idx_map = {idx: i for i, idx in enumerate(camera_indices)}

        n_cameras = len(camera_indices)
        n_points = len(self.tracks)

        # Initialize parameters
        camera_params = np.zeros(n_cameras * 6)
        for i, cam_idx in enumerate(camera_indices):
            cam = self.cameras[cam_idx]
            rvec, _ = cv2.Rodrigues(cam.R)
            camera_params[i*6:i*6+3] = rvec.ravel()
            camera_params[i*6+3:i*6+6] = cam.t

        points_3d = np.array([t.point_3d for t in self.tracks])

        # Build observation arrays
        observations = []
        camera_indices_obs = []
        point_indices = []

        for pt_idx, track in enumerate(self.tracks):
            for img_idx, kp_idx in track.observations.items():
                if img_idx in cam_idx_map and img_idx < len(self.keypoints_list):
                    kps = self.keypoints_list[img_idx]
                    if kp_idx < len(kps):
                        observations.append(kps[kp_idx].pt)
                        camera_indices_obs.append(cam_idx_map[img_idx])
                        point_indices.append(pt_idx)

        if len(observations) < 20:
            return

        observations = np.array(observations)
        camera_indices_obs = np.array(camera_indices_obs)
        point_indices = np.array(point_indices)

        K = self.intrinsics.K

        def residuals(params):
            cam_params = params[:n_cameras * 6].reshape(n_cameras, 6)
            pts_3d = params[n_cameras * 6:].reshape(n_points, 3)

            residual = np.zeros(len(observations) * 2)

            for i, (obs, cam_idx, pt_idx) in enumerate(zip(observations, camera_indices_obs, point_indices)):
                rvec = cam_params[cam_idx, :3]
                tvec = cam_params[cam_idx, 3:6]
                R, _ = cv2.Rodrigues(rvec)

                pt = pts_3d[pt_idx]
                pt_cam = R @ pt + tvec

                if pt_cam[2] > 0:
                    proj = K @ pt_cam
                    proj = proj[:2] / proj[2]
                    residual[i*2:i*2+2] = proj - obs
                else:
                    residual[i*2:i*2+2] = [1000, 1000]

            return residual

        x0 = np.hstack([camera_params, points_3d.ravel()])

        result = least_squares(
            residuals, x0,
            method='lm',
            max_nfev=n_iterations * len(x0)
        )

        # Update cameras and points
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
        if not self.tracks:
            return np.array([]), None

        points = np.array([t.point_3d for t in self.tracks])
        colors = np.array([t.color if t.color is not None else [128, 128, 128] for t in self.tracks])

        return points, colors

    def get_cameras(self) -> List[Camera]:
        return [self.cameras[i] for i in sorted(self.cameras.keys())]
