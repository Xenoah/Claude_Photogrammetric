import cv2
import numpy as np
from typing import Tuple, List, Optional
from enum import Enum


class FeatureType(Enum):
    SIFT = "SIFT"
    ORB = "ORB"
    AKAZE = "AKAZE"


class FeatureExtractor:
    def __init__(self, feature_type: FeatureType = FeatureType.SIFT,
                 max_features: int = 8000):
        self.feature_type = feature_type
        self.max_features = max_features
        self.detector = self._create_detector()

    def _create_detector(self):
        if self.feature_type == FeatureType.SIFT:
            return cv2.SIFT_create(nfeatures=self.max_features)
        elif self.feature_type == FeatureType.ORB:
            return cv2.ORB_create(nfeatures=self.max_features)
        elif self.feature_type == FeatureType.AKAZE:
            return cv2.AKAZE_create()
        else:
            raise ValueError(f"Unknown feature type: {self.feature_type}")

    def extract(self, image: np.ndarray) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image

        keypoints, descriptors = self.detector.detectAndCompute(gray, None)

        if descriptors is None:
            return [], np.array([])

        return keypoints, descriptors

    def extract_from_file(self, image_path: str) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        return self.extract(image)

    @staticmethod
    def keypoints_to_array(keypoints: List[cv2.KeyPoint]) -> np.ndarray:
        return np.array([kp.pt for kp in keypoints], dtype=np.float32)

    @staticmethod
    def serialize_keypoints(keypoints: List[cv2.KeyPoint]) -> List[dict]:
        return [
            {
                'pt': kp.pt,
                'size': kp.size,
                'angle': kp.angle,
                'response': kp.response,
                'octave': kp.octave,
                'class_id': kp.class_id
            }
            for kp in keypoints
        ]

    @staticmethod
    def deserialize_keypoints(data: List[dict]) -> List[cv2.KeyPoint]:
        return [
            cv2.KeyPoint(
                x=d['pt'][0], y=d['pt'][1],
                size=d['size'], angle=d['angle'],
                response=d['response'], octave=d['octave'],
                class_id=d['class_id']
            )
            for d in data
        ]
