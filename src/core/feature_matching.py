import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class MatchResult:
    idx1: int  # image index 1
    idx2: int  # image index 2
    matches: List[cv2.DMatch]
    pts1: np.ndarray  # matched points in image 1
    pts2: np.ndarray  # matched points in image 2
    inlier_mask: Optional[np.ndarray] = None


class FeatureMatcher:
    def __init__(self, ratio_threshold: float = 0.75,
                 min_matches: int = 20,
                 use_flann: bool = True):
        self.ratio_threshold = ratio_threshold
        self.min_matches = min_matches
        self.use_flann = use_flann

    def _create_matcher(self, descriptor_type: str):
        if descriptor_type == 'float' and self.use_flann:
            index_params = dict(algorithm=1, trees=5)
            search_params = dict(checks=50)
            return cv2.FlannBasedMatcher(index_params, search_params)
        elif descriptor_type == 'binary':
            return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            return cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

    def match(self, desc1: np.ndarray, desc2: np.ndarray,
              kp1: List[cv2.KeyPoint], kp2: List[cv2.KeyPoint],
              idx1: int = 0, idx2: int = 1) -> Optional[MatchResult]:
        if desc1 is None or desc2 is None:
            return None
        if len(desc1) < 2 or len(desc2) < 2:
            return None

        desc_type = 'binary' if desc1.dtype == np.uint8 else 'float'
        matcher = self._create_matcher(desc_type)

        try:
            matches = matcher.knnMatch(desc1, desc2, k=2)
        except cv2.error:
            return None

        good_matches = []
        for m_n in matches:
            if len(m_n) == 2:
                m, n = m_n
                if m.distance < self.ratio_threshold * n.distance:
                    good_matches.append(m)

        if len(good_matches) < self.min_matches:
            return None

        pts1 = np.array([kp1[m.queryIdx].pt for m in good_matches], dtype=np.float32)
        pts2 = np.array([kp2[m.trainIdx].pt for m in good_matches], dtype=np.float32)

        return MatchResult(
            idx1=idx1,
            idx2=idx2,
            matches=good_matches,
            pts1=pts1,
            pts2=pts2
        )

    def geometric_verification(self, match_result: MatchResult,
                               method: str = 'fundamental') -> Optional[MatchResult]:
        if match_result is None:
            return None

        pts1 = match_result.pts1
        pts2 = match_result.pts2

        if len(pts1) < 8:
            return None

        if method == 'fundamental':
            F, mask = cv2.findFundamentalMat(
                pts1, pts2,
                cv2.FM_RANSAC,
                ransacReprojThreshold=3.0,
                confidence=0.99
            )
        else:  # homography
            H, mask = cv2.findHomography(
                pts1, pts2,
                cv2.RANSAC,
                ransacReprojThreshold=3.0
            )

        if mask is None:
            return None

        mask = mask.ravel().astype(bool)
        inlier_count = np.sum(mask)

        if inlier_count < self.min_matches:
            return None

        match_result.inlier_mask = mask
        match_result.pts1 = pts1[mask]
        match_result.pts2 = pts2[mask]

        inlier_matches = [m for m, is_inlier in
                         zip(match_result.matches, mask) if is_inlier]
        match_result.matches = inlier_matches

        return match_result

    def match_all_pairs(self, keypoints_list: List[List[cv2.KeyPoint]],
                       descriptors_list: List[np.ndarray],
                       progress_callback=None) -> List[MatchResult]:
        n = len(keypoints_list)
        matches = []
        total_pairs = n * (n - 1) // 2
        current = 0

        for i in range(n):
            for j in range(i + 1, n):
                result = self.match(
                    descriptors_list[i], descriptors_list[j],
                    keypoints_list[i], keypoints_list[j],
                    i, j
                )

                if result:
                    result = self.geometric_verification(result)
                    if result:
                        matches.append(result)

                current += 1
                if progress_callback:
                    progress_callback(current / total_pairs)

        return matches
