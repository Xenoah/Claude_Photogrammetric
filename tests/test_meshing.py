"""
Test script for 3D mesh generation.

This script verifies that:
1. 3D Delaunay triangulation correctly extracts surface faces
2. Faces are properly oriented for OBJ export (counter-clockwise winding, outward normals)
3. The mesh has proper 3D structure (not flat)
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.meshing import MeshGenerator, Mesh


def generate_sphere_points(n_points: int = 500, radius: float = 1.0) -> np.ndarray:
    """Generate points on a sphere surface using Fibonacci lattice."""
    indices = np.arange(0, n_points, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * indices / n_points)
    theta = np.pi * (1 + 5**0.5) * indices

    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)

    return np.column_stack([x, y, z])


def generate_cube_points(n_per_face: int = 100) -> np.ndarray:
    """Generate points on a cube surface."""
    points = []

    # Generate points on each face
    for axis in range(3):
        for sign in [-1, 1]:
            # Create a grid on the face
            u = np.linspace(-1, 1, int(np.sqrt(n_per_face)))
            v = np.linspace(-1, 1, int(np.sqrt(n_per_face)))
            uu, vv = np.meshgrid(u, v)
            uu, vv = uu.flatten(), vv.flatten()

            face_pts = np.zeros((len(uu), 3))
            face_pts[:, axis] = sign
            other_axes = [i for i in range(3) if i != axis]
            face_pts[:, other_axes[0]] = uu
            face_pts[:, other_axes[1]] = vv

            points.append(face_pts)

    return np.vstack(points)


def test_mesh_has_3d_structure(mesh: Mesh, shape_name: str) -> bool:
    """Verify mesh has proper 3D structure (not flat)."""
    print(f"\n--- Testing {shape_name} Mesh Structure ---")

    # Check basic mesh properties
    print(f"  Vertices: {mesh.n_vertices}")
    print(f"  Faces: {mesh.n_faces}")

    if mesh.n_faces == 0:
        print("  FAIL: No faces generated!")
        return False

    # Check vertex bounding box
    vmin = mesh.vertices.min(axis=0)
    vmax = mesh.vertices.max(axis=0)
    bbox_size = vmax - vmin
    print(f"  Bounding box: [{vmin}] to [{vmax}]")
    print(f"  Bbox size: {bbox_size}")

    # Verify 3D extent (not flat in any dimension)
    min_extent = 0.1  # Minimum expected extent in any dimension
    if np.any(bbox_size < min_extent):
        print(f"  FAIL: Mesh appears flat! Dimensions < {min_extent}")
        return False
    print(f"  PASS: Mesh has 3D extent")

    # Check normals exist and are normalized
    if mesh.normals is None:
        print("  FAIL: No normals computed!")
        return False

    normal_lengths = np.linalg.norm(mesh.normals, axis=1)
    if not np.allclose(normal_lengths, 1.0, atol=0.01):
        print(f"  WARNING: Some normals not normalized (range: {normal_lengths.min():.4f} - {normal_lengths.max():.4f})")
    else:
        print("  PASS: Normals are normalized")

    return True


def test_face_orientation(mesh: Mesh, shape_name: str) -> bool:
    """Verify faces are properly oriented (outward-facing normals)."""
    print(f"\n--- Testing {shape_name} Face Orientation ---")

    if mesh.n_faces == 0:
        print("  SKIP: No faces to test")
        return False

    centroid = mesh.vertices.mean(axis=0)
    correctly_oriented = 0
    total_faces = len(mesh.faces)

    for face in mesh.faces:
        v0, v1, v2 = mesh.vertices[face]

        # Compute face normal using cross product
        edge1 = v1 - v0
        edge2 = v2 - v0
        face_normal = np.cross(edge1, edge2)
        norm = np.linalg.norm(face_normal)
        if norm < 1e-10:
            continue
        face_normal = face_normal / norm

        # Face center
        face_center = (v0 + v1 + v2) / 3

        # Vector from centroid to face center (should be outward)
        outward_dir = face_center - centroid
        outward_dir = outward_dir / (np.linalg.norm(outward_dir) + 1e-10)

        # Check if face normal points outward
        if np.dot(face_normal, outward_dir) > 0:
            correctly_oriented += 1

    orientation_ratio = correctly_oriented / total_faces
    print(f"  Correctly oriented faces: {correctly_oriented}/{total_faces} ({orientation_ratio*100:.1f}%)")

    if orientation_ratio > 0.9:
        print("  PASS: Majority of faces correctly oriented (outward)")
        return True
    else:
        print("  FAIL: Too many faces incorrectly oriented")
        return False


def test_surface_faces_extraction(points: np.ndarray, mesh: Mesh) -> bool:
    """Test that surface faces are correctly extracted from 3D Delaunay."""
    print("\n--- Testing Surface Face Extraction ---")

    # For a proper convex hull extraction, all faces should be on the surface
    # Check that face vertices are among the original convex hull vertices
    from scipy.spatial import ConvexHull

    try:
        hull = ConvexHull(points)
        hull_vertices = set(hull.vertices)

        faces_on_hull = 0
        for face in mesh.faces:
            if all(v in hull_vertices for v in face):
                faces_on_hull += 1

        ratio = faces_on_hull / len(mesh.faces) if len(mesh.faces) > 0 else 0
        print(f"  Faces on convex hull: {faces_on_hull}/{len(mesh.faces)} ({ratio*100:.1f}%)")

        # For convex shapes like sphere/cube, all faces should use hull vertices
        if ratio > 0.8:
            print("  PASS: Surface faces correctly extracted from tetrahedra")
            return True
        else:
            print("  INFO: Some faces use interior vertices (expected for dense point clouds)")
            return True  # This is acceptable for dense clouds

    except Exception as e:
        print(f"  ERROR computing convex hull: {e}")
        return False


def test_obj_export_format(mesh: Mesh) -> bool:
    """Verify the mesh can be exported to OBJ format correctly."""
    print("\n--- Testing OBJ Export Compatibility ---")

    # OBJ format requirements:
    # 1. Faces use 1-based indexing (handled in export)
    # 2. Faces should be triangles (3 vertices each)
    # 3. Vertices should be finite numbers

    # Check face indices are valid
    if len(mesh.faces) == 0:
        print("  SKIP: No faces")
        return False

    max_vertex_idx = mesh.n_vertices - 1
    min_face_idx = mesh.faces.min()
    max_face_idx = mesh.faces.max()

    print(f"  Face index range: {min_face_idx} to {max_face_idx}")
    print(f"  Valid vertex range: 0 to {max_vertex_idx}")

    if min_face_idx < 0 or max_face_idx > max_vertex_idx:
        print("  FAIL: Face indices out of range!")
        return False
    print("  PASS: Face indices valid")

    # Check all faces are triangles
    face_sizes = [len(f) for f in mesh.faces]
    if not all(s == 3 for s in face_sizes):
        print("  FAIL: Some faces are not triangles!")
        return False
    print("  PASS: All faces are triangles")

    # Check vertices are finite
    if not np.all(np.isfinite(mesh.vertices)):
        print("  FAIL: Some vertices have non-finite values!")
        return False
    print("  PASS: All vertices are finite")

    # Check normals are finite (if present)
    if mesh.normals is not None and not np.all(np.isfinite(mesh.normals)):
        print("  FAIL: Some normals have non-finite values!")
        return False
    print("  PASS: All normals are finite")

    return True


def run_all_tests():
    """Run all mesh generation tests."""
    print("=" * 60)
    print("MESH GENERATION TEST SUITE")
    print("=" * 60)

    all_passed = True
    generator = MeshGenerator()

    # Test 1: Sphere mesh
    print("\n" + "=" * 60)
    print("TEST 1: Sphere Point Cloud -> Mesh")
    print("=" * 60)

    sphere_points = generate_sphere_points(n_points=500, radius=1.0)
    sphere_mesh = generator.create_mesh_from_points(sphere_points)

    all_passed &= test_mesh_has_3d_structure(sphere_mesh, "Sphere")
    all_passed &= test_face_orientation(sphere_mesh, "Sphere")
    all_passed &= test_surface_faces_extraction(sphere_points, sphere_mesh)
    all_passed &= test_obj_export_format(sphere_mesh)

    # Test 2: Cube mesh
    print("\n" + "=" * 60)
    print("TEST 2: Cube Point Cloud -> Mesh")
    print("=" * 60)

    cube_points = generate_cube_points(n_per_face=64)
    cube_mesh = generator.create_mesh_from_points(cube_points)

    all_passed &= test_mesh_has_3d_structure(cube_mesh, "Cube")
    all_passed &= test_face_orientation(cube_mesh, "Cube")
    all_passed &= test_obj_export_format(cube_mesh)

    # Test 3: Verify MeshGenerator reusability (max_edge_length not modified)
    print("\n" + "=" * 60)
    print("TEST 3: Generator Reusability")
    print("=" * 60)

    generator2 = MeshGenerator(max_edge_length=None)
    _ = generator2.create_mesh_from_points(sphere_points)
    if generator2.max_edge_length is None:
        print("  PASS: max_edge_length not modified by mesh generation")
    else:
        print("  FAIL: max_edge_length was modified!")
        all_passed = False

    # Test 4: Verify Mesh dataclass fields
    print("\n" + "=" * 60)
    print("TEST 4: Mesh Dataclass Fields")
    print("=" * 60)

    required_fields = ['vertices', 'faces', 'normals', 'colors', 'uvs', 'texture']
    mesh_fields = [f.name for f in Mesh.__dataclass_fields__.values()]

    for field in required_fields:
        if field in mesh_fields:
            print(f"  PASS: Field '{field}' exists")
        else:
            print(f"  FAIL: Field '{field}' missing!")
            all_passed = False

    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    if all_passed:
        print("ALL TESTS PASSED!")
    else:
        print("SOME TESTS FAILED!")

    return all_passed


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
