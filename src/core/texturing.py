import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

from .meshing import Mesh
from ..utils.camera import Camera


class TextureMapper:
    def __init__(self, texture_size: int = 4096):
        self.texture_size = texture_size

    def apply_texture(self, mesh: Mesh,
                     images: List[np.ndarray],
                     cameras: List[Camera]) -> Mesh:
        """Apply texture to mesh by projecting images."""

        if mesh.n_faces == 0:
            return mesh

        # Generate UV coordinates
        uvs, face_camera_assignments = self._generate_uvs(mesh, cameras)

        # Create texture atlas
        texture = self._create_texture_atlas(
            mesh, images, cameras, uvs, face_camera_assignments
        )

        mesh.uvs = uvs
        mesh.texture = texture

        return mesh

    def _generate_uvs(self, mesh: Mesh,
                     cameras: List[Camera]) -> Tuple[np.ndarray, np.ndarray]:
        """Generate UV coordinates using simple atlas packing."""

        n_faces = mesh.n_faces
        uvs = np.zeros((mesh.n_vertices, 2))
        face_camera_assignments = np.zeros(n_faces, dtype=int)

        # Assign each face to best camera
        for face_idx, face in enumerate(mesh.faces):
            best_cam = self._find_best_camera(mesh.vertices[face], cameras)
            face_camera_assignments[face_idx] = best_cam

        # Pack faces into texture atlas
        # Simple grid packing
        grid_size = int(np.ceil(np.sqrt(n_faces)))
        cell_size = self.texture_size // grid_size

        for face_idx, face in enumerate(mesh.faces):
            row = face_idx // grid_size
            col = face_idx % grid_size

            # UV for each vertex of the face
            u0 = (col * cell_size + cell_size * 0.1) / self.texture_size
            v0 = (row * cell_size + cell_size * 0.1) / self.texture_size
            u1 = (col * cell_size + cell_size * 0.9) / self.texture_size
            v1 = (row * cell_size + cell_size * 0.9) / self.texture_size

            # Assign UVs to vertices (triangle corners)
            uvs[face[0]] = [u0, v0]
            uvs[face[1]] = [u1, v0]
            uvs[face[2]] = [(u0 + u1) / 2, v1]

        return uvs, face_camera_assignments

    def _find_best_camera(self, triangle_verts: np.ndarray,
                         cameras: List[Camera]) -> int:
        """Find the camera with best view of the triangle."""

        center = triangle_verts.mean(axis=0)

        # Compute face normal
        v0, v1, v2 = triangle_verts
        edge1 = v1 - v0
        edge2 = v2 - v0
        normal = np.cross(edge1, edge2)
        norm = np.linalg.norm(normal)
        if norm < 1e-10:
            return 0
        normal = normal / norm

        best_cam = 0
        best_score = -1

        for i, cam in enumerate(cameras):
            # View direction from camera to triangle
            view_dir = center - cam.center
            dist = np.linalg.norm(view_dir)
            if dist < 1e-10:
                continue
            view_dir = view_dir / dist

            # Dot product (how directly camera sees the face)
            dot = -np.dot(normal, view_dir)  # Negative because view_dir points away
            if dot <= 0:
                continue  # Camera behind face

            # Check if all vertices project inside image
            projected = cam.project(triangle_verts)
            w, h = cam.intrinsics.width, cam.intrinsics.height

            inside = (
                np.all(projected[:, 0] >= 0) and
                np.all(projected[:, 0] < w) and
                np.all(projected[:, 1] >= 0) and
                np.all(projected[:, 1] < h)
            )

            if not inside:
                continue

            # Score = view angle / distance
            score = dot / (dist + 1)

            if score > best_score:
                best_score = score
                best_cam = i

        return best_cam

    def _create_texture_atlas(self, mesh: Mesh,
                             images: List[np.ndarray],
                             cameras: List[Camera],
                             uvs: np.ndarray,
                             face_camera_assignments: np.ndarray) -> np.ndarray:
        """Create texture atlas by projecting images onto UV space."""

        texture = np.zeros((self.texture_size, self.texture_size, 3), dtype=np.uint8)

        grid_size = int(np.ceil(np.sqrt(mesh.n_faces)))
        cell_size = self.texture_size // grid_size

        for face_idx, face in enumerate(mesh.faces):
            row = face_idx // grid_size
            col = face_idx % grid_size

            cam_idx = face_camera_assignments[face_idx]
            if cam_idx >= len(cameras) or cam_idx >= len(images):
                continue

            cam = cameras[cam_idx]
            img = images[cam_idx]

            # Get 3D triangle vertices
            v3d = mesh.vertices[face]

            # Project to image
            proj = cam.project(v3d)

            # Destination triangle in texture
            dst_pts = np.array([
                [col * cell_size + cell_size * 0.1, row * cell_size + cell_size * 0.1],
                [col * cell_size + cell_size * 0.9, row * cell_size + cell_size * 0.1],
                [(col * cell_size + cell_size * 0.5), row * cell_size + cell_size * 0.9]
            ], dtype=np.float32)

            src_pts = proj.astype(np.float32)

            # Check if source points are valid
            h, w = img.shape[:2]
            if (np.any(src_pts[:, 0] < 0) or np.any(src_pts[:, 0] >= w) or
                np.any(src_pts[:, 1] < 0) or np.any(src_pts[:, 1] >= h)):
                # Fill with average color
                colors = []
                for pt in src_pts:
                    x, y = int(np.clip(pt[0], 0, w-1)), int(np.clip(pt[1], 0, h-1))
                    colors.append(img[y, x])
                avg_color = np.mean(colors, axis=0).astype(np.uint8)
                self._fill_triangle(texture, dst_pts.astype(int), avg_color)
                continue

            # Warp triangle from source to destination
            self._warp_triangle(img, texture, src_pts, dst_pts)

        return texture

    def _warp_triangle(self, src_img: np.ndarray, dst_img: np.ndarray,
                      src_pts: np.ndarray, dst_pts: np.ndarray):
        """Warp a triangular region from source to destination."""

        # Bounding rectangles
        src_rect = cv2.boundingRect(src_pts.astype(np.int32))
        dst_rect = cv2.boundingRect(dst_pts.astype(np.int32))

        # Crop source with bounds checking
        x, y, w, h = src_rect
        src_h, src_w = src_img.shape[:2]
        x_clamped = max(0, min(x, src_w - 1))
        y_clamped = max(0, min(y, src_h - 1))
        w = min(w, src_w - x_clamped)
        h = min(h, src_h - y_clamped)

        # Offset points using clamped coordinates
        src_pts_offset = src_pts - np.array([x_clamped, y_clamped])
        dst_pts_offset = dst_pts - np.array([dst_rect[0], dst_rect[1]])

        if w <= 0 or h <= 0:
            return

        src_crop = src_img[y_clamped:y_clamped+h, x_clamped:x_clamped+w].copy()

        # Affine transform
        try:
            M = cv2.getAffineTransform(
                src_pts_offset.astype(np.float32),
                dst_pts_offset.astype(np.float32)
            )
        except:
            return

        # Warp
        dx, dy, dw, dh = dst_rect
        if dw <= 0 or dh <= 0:
            return

        warped = cv2.warpAffine(src_crop, M, (dw, dh))

        # Create mask
        mask = np.zeros((dh, dw), dtype=np.uint8)
        pts = dst_pts_offset.astype(np.int32)
        cv2.fillConvexPoly(mask, pts, 255)

        # Blend into destination
        dst_y1 = max(0, dy)
        dst_y2 = min(dst_img.shape[0], dy + dh)
        dst_x1 = max(0, dx)
        dst_x2 = min(dst_img.shape[1], dx + dw)

        src_y1 = dst_y1 - dy
        src_y2 = src_y1 + (dst_y2 - dst_y1)
        src_x1 = dst_x1 - dx
        src_x2 = src_x1 + (dst_x2 - dst_x1)

        if src_y2 > src_y1 and src_x2 > src_x1:
            mask_crop = mask[src_y1:src_y2, src_x1:src_x2]
            warped_crop = warped[src_y1:src_y2, src_x1:src_x2]

            for c in range(3):
                dst_img[dst_y1:dst_y2, dst_x1:dst_x2, c] = np.where(
                    mask_crop > 0,
                    warped_crop[:, :, c] if len(warped_crop.shape) == 3 else warped_crop,
                    dst_img[dst_y1:dst_y2, dst_x1:dst_x2, c]
                )

    def _fill_triangle(self, img: np.ndarray, pts: np.ndarray, color):
        """Fill a triangle with solid color."""
        cv2.fillConvexPoly(img, pts, color.tolist())

    def export_textured_obj(self, mesh: Mesh, base_path: str):
        """Export mesh as OBJ with MTL and texture."""

        import os

        obj_path = base_path + ".obj"
        mtl_path = base_path + ".mtl"
        tex_path = base_path + "_texture.png"

        mtl_name = os.path.basename(mtl_path)
        tex_name = os.path.basename(tex_path)

        # Save texture
        if mesh.texture is not None:
            cv2.imwrite(tex_path, cv2.cvtColor(mesh.texture, cv2.COLOR_RGB2BGR))

        # Write MTL
        with open(mtl_path, 'w') as f:
            f.write("# Photogrammetry Studio Material\n")
            f.write("newmtl material0\n")
            f.write("Ka 1.0 1.0 1.0\n")
            f.write("Kd 1.0 1.0 1.0\n")
            f.write("Ks 0.0 0.0 0.0\n")
            f.write("d 1.0\n")
            f.write(f"map_Kd {tex_name}\n")

        # Write OBJ
        with open(obj_path, 'w') as f:
            f.write("# Photogrammetry Studio Export\n")
            f.write(f"mtllib {mtl_name}\n\n")

            # Vertices
            for v in mesh.vertices:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")

            f.write("\n")

            # Texture coordinates
            if mesh.uvs is not None:
                for uv in mesh.uvs:
                    f.write(f"vt {uv[0]} {1.0 - uv[1]}\n")  # Flip V

            f.write("\n")

            # Normals
            if mesh.normals is not None:
                for n in mesh.normals:
                    f.write(f"vn {n[0]} {n[1]} {n[2]}\n")

            f.write("\n")
            f.write("usemtl material0\n")

            # Faces
            for face in mesh.faces:
                if mesh.uvs is not None and mesh.normals is not None:
                    f.write(f"f {face[0]+1}/{face[0]+1}/{face[0]+1} "
                           f"{face[1]+1}/{face[1]+1}/{face[1]+1} "
                           f"{face[2]+1}/{face[2]+1}/{face[2]+1}\n")
                elif mesh.uvs is not None:
                    f.write(f"f {face[0]+1}/{face[0]+1} "
                           f"{face[1]+1}/{face[1]+1} "
                           f"{face[2]+1}/{face[2]+1}\n")
                else:
                    f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        return obj_path, mtl_path, tex_path
