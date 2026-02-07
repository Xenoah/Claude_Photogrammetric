import json
import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from pathlib import Path

from .camera import Camera


@dataclass
class ImageData:
    path: str
    width: int = 0
    height: int = 0
    camera: Optional[Camera] = None
    keypoints: Optional[list] = None
    descriptors: Optional[object] = None


@dataclass
class Project:
    name: str
    output_dir: str
    images: List[ImageData] = field(default_factory=list)
    point_cloud: Optional[object] = None
    mesh: Optional[object] = None

    # Settings
    feature_type: str = "SIFT"
    max_features: int = 8000
    match_ratio: float = 0.75

    @property
    def project_file(self) -> str:
        return os.path.join(self.output_dir, f"{self.name}.photoproj")

    def add_image(self, path: str) -> ImageData:
        img_data = ImageData(path=path)
        self.images.append(img_data)
        return img_data

    def save(self):
        os.makedirs(self.output_dir, exist_ok=True)

        data = {
            'name': self.name,
            'output_dir': self.output_dir,
            'feature_type': self.feature_type,
            'max_features': self.max_features,
            'match_ratio': self.match_ratio,
            'images': []
        }

        for img in self.images:
            img_dict = {
                'path': img.path,
                'width': img.width,
                'height': img.height,
            }
            if img.camera:
                img_dict['camera'] = img.camera.to_dict()
            data['images'].append(img_dict)

        with open(self.project_file, 'w') as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, project_file: str) -> 'Project':
        with open(project_file, 'r') as f:
            data = json.load(f)

        project = cls(
            name=data['name'],
            output_dir=data['output_dir'],
            feature_type=data.get('feature_type', 'SIFT'),
            max_features=data.get('max_features', 8000),
            match_ratio=data.get('match_ratio', 0.75)
        )

        for img_dict in data.get('images', []):
            img_data = ImageData(
                path=img_dict['path'],
                width=img_dict.get('width', 0),
                height=img_dict.get('height', 0)
            )
            if 'camera' in img_dict:
                img_data.camera = Camera.from_dict(img_dict['camera'])
            project.images.append(img_data)

        return project
