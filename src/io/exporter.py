import numpy as np
from pathlib import Path
from typing import Optional


class Exporter:
    def __init__(self):
        pass

    def export_point_cloud(self, points: np.ndarray, colors: Optional[np.ndarray],
                          output_path: str, format: str = 'ply'):
        output_path = Path(output_path).with_suffix('.ply')

        with open(output_path, 'w') as f:
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            if colors is not None:
                f.write("property uchar red\n")
                f.write("property uchar green\n")
                f.write("property uchar blue\n")
            f.write("end_header\n")

            for i, pt in enumerate(points):
                line = f"{pt[0]} {pt[1]} {pt[2]}"
                if colors is not None:
                    c = colors[i]
                    if c.max() <= 1.0:
                        c = (c * 255).astype(int)
                    line += f" {int(c[0])} {int(c[1])} {int(c[2])}"
                f.write(line + "\n")

    def export_cameras(self, cameras: list, output_path: str):
        import json
        data = {'cameras': [cam.to_dict() for cam in cameras]}
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2)
