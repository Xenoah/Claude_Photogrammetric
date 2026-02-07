import numpy as np
from typing import Optional, Tuple, List
from dataclasses import dataclass
from scipy.spatial import Delaunay


@dataclass
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    normals: Optional[np.ndarray] = None
    colors: Optional[np.ndarray] = None
    uvs: Optional[np.ndarray] = None
    texture: Optional[np.ndarray] = None

    @property
    def n_vertices(self):
        return len(self.vertices) if self.vertices is not None else 0

    @property
    def n_faces(self):
        return len(self.faces) if self.faces is not None else 0


class MeshGenerator:
    def __init__(self, max_edge_length: float = None):
        self.max_edge_length = max_edge_length

    def create_mesh_from_points(self, points: np.ndarray,
                                colors: Optional[np.ndarray] = None,
                                normal_estimation_k: int = 10) -> Mesh:
        """Create mesh from point cloud using 3D Delaunay triangulation."""
        if len(points) < 4:
            return Mesh(vertices=points, faces=np.array([]), colors=colors)

        # Estimate normals
        normals = self._estimate_normals(points, k=normal_estimation_k)

        # 3D Delaunay triangulation (creates tetrahedra)
        try:
            tri = Delaunay(points)
        except Exception:
            return Mesh(vertices=points, faces=np.array([]), colors=colors, normals=normals)

        # Extract surface faces from tetrahedra
        # A surface face is one that appears in only one tetrahedron
        face_count = {}
        for tetra in tri.simplices:
            # Each tetrahedron has 4 triangular faces
            tetra_faces = [
                tuple(sorted([tetra[0], tetra[1], tetra[2]])),
                tuple(sorted([tetra[0], tetra[1], tetra[3]])),
                tuple(sorted([tetra[0], tetra[2], tetra[3]])),
                tuple(sorted([tetra[1], tetra[2], tetra[3]])),
            ]
            for f in tetra_faces:
                face_count[f] = face_count.get(f, 0) + 1

        # Surface faces appear only once
        surface_faces = [list(f) for f, count in face_count.items() if count == 1]

        if not surface_faces:
            return Mesh(vertices=points, faces=np.array([]), colors=colors, normals=normals)

        faces = np.array(surface_faces)

        # Filter faces by edge length
        max_edge = self.max_edge_length
        if max_edge is None:
            # Auto-calculate based on point density
            from scipy.spatial import KDTree
            tree = KDTree(points)
            dists, _ = tree.query(points, k=2)
            avg_dist = dists[:, 1].mean()
            max_edge = avg_dist * 3

        valid_faces = []
        for face in faces:
            v0, v1, v2 = points[face]
            e1 = np.linalg.norm(v1 - v0)
            e2 = np.linalg.norm(v2 - v1)
            e3 = np.linalg.norm(v0 - v2)

            if max(e1, e2, e3) < max_edge:
                valid_faces.append(face)

        faces = np.array(valid_faces) if valid_faces else np.array([])

        # Compute face normals and ensure consistent orientation
        if len(faces) > 0:
            faces = self._orient_faces(points, faces, normals)

        return Mesh(
            vertices=points,
            faces=faces,
            normals=normals,
            colors=colors
        )

    def _estimate_normals(self, points: np.ndarray, k: int = 10) -> np.ndarray:
        """Estimate normals using PCA on local neighborhoods."""
        from scipy.spatial import KDTree

        tree = KDTree(points)
        normals = np.zeros_like(points)

        for i, pt in enumerate(points):
            _, idx = tree.query(pt, k=min(k, len(points)))
            neighbors = points[idx]

            # PCA
            centered = neighbors - neighbors.mean(axis=0)
            cov = np.cov(centered.T)

            try:
                eigenvalues, eigenvectors = np.linalg.eigh(cov)
                normal = eigenvectors[:, 0]  # Smallest eigenvalue = normal direction
            except np.linalg.LinAlgError:
                normal = np.array([0, 0, 1])

            normals[i] = normal

        # Orient normals consistently (outward from centroid for proper rendering)
        centroid = points.mean(axis=0)
        for i in range(len(normals)):
            from_centroid = points[i] - centroid
            if np.dot(normals[i], from_centroid) < 0:
                normals[i] = -normals[i]

        return normals

    def _orient_faces(self, vertices: np.ndarray, faces: np.ndarray,
                     vertex_normals: np.ndarray) -> np.ndarray:
        """Orient faces consistently based on vertex normals."""
        oriented_faces = []

        for face in faces:
            v0, v1, v2 = vertices[face]

            # Compute face normal
            edge1 = v1 - v0
            edge2 = v2 - v0
            face_normal = np.cross(edge1, edge2)
            norm = np.linalg.norm(face_normal)
            if norm > 1e-10:
                face_normal = face_normal / norm

            # Average vertex normal
            avg_normal = vertex_normals[face].mean(axis=0)
            avg_normal = avg_normal / (np.linalg.norm(avg_normal) + 1e-10)

            # Flip if necessary
            if np.dot(face_normal, avg_normal) < 0:
                face = face[[0, 2, 1]]  # Reverse winding

            oriented_faces.append(face)

        return np.array(oriented_faces)

    def simplify_mesh(self, mesh: Mesh, target_faces: int) -> Mesh:
        """Simple mesh decimation using vertex clustering."""
        if mesh.n_faces <= target_faces:
            return mesh

        # Voxel-based simplification
        reduction = target_faces / mesh.n_faces
        voxel_size = self._compute_voxel_size(mesh.vertices, reduction)

        # Cluster vertices
        voxel_indices = (mesh.vertices / voxel_size).astype(int)
        unique_voxels, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)

        # New vertices = voxel centers
        new_vertices = []
        new_colors = [] if mesh.colors is not None else None

        for i in range(len(unique_voxels)):
            mask = inverse == i
            new_vertices.append(mesh.vertices[mask].mean(axis=0))
            if mesh.colors is not None:
                new_colors.append(mesh.colors[mask].mean(axis=0))

        new_vertices = np.array(new_vertices)
        if new_colors:
            new_colors = np.array(new_colors)

        # Remap faces
        new_faces = []
        for face in mesh.faces:
            new_face = inverse[face]
            if len(set(new_face)) == 3:  # Valid triangle
                new_faces.append(new_face)

        new_faces = np.array(new_faces) if new_faces else np.array([])

        return Mesh(
            vertices=new_vertices,
            faces=new_faces,
            colors=new_colors
        )

    def _compute_voxel_size(self, vertices: np.ndarray, reduction: float) -> float:
        bbox = vertices.max(axis=0) - vertices.min(axis=0)
        volume = np.prod(bbox)
        target_voxels = len(vertices) * reduction
        return (volume / target_voxels) ** (1/3)

    def smooth_mesh(self, mesh: Mesh, iterations: int = 3) -> Mesh:
        """Laplacian smoothing."""
        if mesh.n_faces == 0:
            return mesh

        vertices = mesh.vertices.copy()

        # Build adjacency
        adjacency = [set() for _ in range(len(vertices))]
        for face in mesh.faces:
            for i in range(3):
                adjacency[face[i]].add(face[(i+1) % 3])
                adjacency[face[i]].add(face[(i+2) % 3])

        # Smooth
        for _ in range(iterations):
            new_vertices = vertices.copy()
            for i in range(len(vertices)):
                if adjacency[i]:
                    neighbors = list(adjacency[i])
                    new_vertices[i] = 0.5 * vertices[i] + 0.5 * vertices[neighbors].mean(axis=0)
            vertices = new_vertices

        # Recompute normals
        normals = self._estimate_normals(vertices)

        return Mesh(
            vertices=vertices,
            faces=mesh.faces,
            normals=normals,
            colors=mesh.colors,
            uvs=mesh.uvs,
            texture=mesh.texture
        )
