#!/usr/bin/env python3
"""
Test script for the mesh generation pipeline.

This script tests the end-to-end mesh generation from point cloud to OBJ export:
1. Creates a synthetic 3D point cloud (sphere with 500+ points)
2. Generates a mesh using MeshGenerator
3. Exports to OBJ file
4. Verifies the OBJ has faces (not just vertices)
"""

import numpy as np
import sys
import os
import tempfile

# Directly import meshing module to avoid cv2 dependencies in __init__.py
script_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, script_dir)

# Import meshing module directly to avoid cv2 dependency chain
import importlib.util
meshing_path = os.path.join(script_dir, 'src', 'core', 'meshing.py')
spec = importlib.util.spec_from_file_location("meshing", meshing_path)
meshing = importlib.util.module_from_spec(spec)
spec.loader.exec_module(meshing)

MeshGenerator = meshing.MeshGenerator
Mesh = meshing.Mesh


def generate_sphere_point_cloud(n_points: int = 600, radius: float = 1.0) -> tuple:
    """
    Generate a point cloud representing a sphere using fibonacci sphere sampling.

    Args:
        n_points: Number of points to generate (must be >= 500)
        radius: Radius of the sphere

    Returns:
        Tuple of (points, colors) as numpy arrays
    """
    assert n_points >= 500, "Must generate at least 500 points"

    # Fibonacci sphere sampling for uniform distribution
    indices = np.arange(n_points, dtype=float) + 0.5
    phi = np.arccos(1 - 2 * indices / n_points)
    theta = np.pi * (1 + 5**0.5) * indices

    x = radius * np.sin(phi) * np.cos(theta)
    y = radius * np.sin(phi) * np.sin(theta)
    z = radius * np.cos(phi)

    points = np.column_stack([x, y, z])

    # Generate colors based on position (for visual verification)
    # Map xyz to RGB
    colors = np.zeros_like(points)
    colors[:, 0] = (x - x.min()) / (x.max() - x.min())  # Red
    colors[:, 1] = (y - y.min()) / (y.max() - y.min())  # Green
    colors[:, 2] = (z - z.min()) / (z.max() - z.min())  # Blue

    return points, colors


def export_mesh_to_obj(mesh: Mesh, filepath: str) -> None:
    """
    Export a mesh to OBJ file format.

    Args:
        mesh: The Mesh object to export
        filepath: Path to write the OBJ file
    """
    with open(filepath, 'w') as f:
        f.write("# Test Mesh Export\n")
        f.write(f"# Vertices: {mesh.n_vertices}\n")
        f.write(f"# Faces: {mesh.n_faces}\n\n")

        # Write vertices
        for i, v in enumerate(mesh.vertices):
            if mesh.colors is not None:
                c = mesh.colors[i]
                if c.max() > 1.0:
                    c = c / 255.0
                f.write(f"v {v[0]} {v[1]} {v[2]} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
            else:
                f.write(f"v {v[0]} {v[1]} {v[2]}\n")

        f.write("\n")

        # Write normals if available
        if mesh.normals is not None:
            for n in mesh.normals:
                f.write(f"vn {n[0]} {n[1]} {n[2]}\n")
            f.write("\n")

        # Write faces (OBJ uses 1-based indexing)
        for face in mesh.faces:
            if mesh.normals is not None:
                f.write(f"f {face[0]+1}//{face[0]+1} {face[1]+1}//{face[1]+1} {face[2]+1}//{face[2]+1}\n")
            else:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")


def verify_obj_has_faces(filepath: str) -> tuple:
    """
    Parse an OBJ file and count vertices and faces.

    Args:
        filepath: Path to the OBJ file

    Returns:
        Tuple of (vertex_count, face_count)
    """
    vertex_count = 0
    face_count = 0

    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('v '):
                vertex_count += 1
            elif line.startswith('f '):
                face_count += 1

    return vertex_count, face_count


def run_tests():
    """Run all mesh pipeline tests."""
    print("=" * 60)
    print("Mesh Generation Pipeline Test")
    print("=" * 60)

    # Test 1: Generate point cloud
    print("\n[Test 1] Generating sphere point cloud...")
    points, colors = generate_sphere_point_cloud(n_points=600)
    print(f"  - Generated {len(points)} points")
    assert len(points) >= 500, "FAIL: Not enough points generated"
    assert points.shape[1] == 3, "FAIL: Points should have 3 coordinates"
    print("  - PASS: Point cloud generated successfully")

    # Test 2: Create mesh from points
    print("\n[Test 2] Generating mesh from point cloud...")
    mesher = MeshGenerator()
    mesh = mesher.create_mesh_from_points(points, colors)

    print(f"  - Mesh vertices: {mesh.n_vertices}")
    print(f"  - Mesh faces: {mesh.n_faces}")

    assert mesh.vertices is not None, "FAIL: Mesh has no vertices"
    assert mesh.n_vertices > 0, "FAIL: Mesh has 0 vertices"
    assert mesh.faces is not None, "FAIL: Mesh has no faces array"
    assert mesh.n_faces > 0, "FAIL: Mesh has 0 faces - meshing failed!"
    assert mesh.normals is not None, "FAIL: Mesh has no normals"
    print("  - PASS: Mesh generated with vertices and faces")

    # Test 3: Verify mesh faces are valid triangles
    print("\n[Test 3] Validating mesh faces...")
    assert mesh.faces.shape[1] == 3, "FAIL: Faces should be triangles (3 vertices each)"
    assert mesh.faces.min() >= 0, "FAIL: Face indices should be non-negative"
    assert mesh.faces.max() < mesh.n_vertices, "FAIL: Face indices out of bounds"
    print(f"  - All {mesh.n_faces} faces are valid triangles")
    print("  - PASS: Face validation successful")

    # Test 4: Export to OBJ
    print("\n[Test 4] Exporting mesh to OBJ...")

    # Use a temp file for the test
    with tempfile.NamedTemporaryFile(mode='w', suffix='.obj', delete=False) as tmp:
        obj_path = tmp.name

    export_mesh_to_obj(mesh, obj_path)
    print(f"  - Exported to: {obj_path}")

    # Verify the OBJ file
    vertex_count, face_count = verify_obj_has_faces(obj_path)
    print(f"  - OBJ contains {vertex_count} vertices")
    print(f"  - OBJ contains {face_count} faces")

    assert vertex_count == mesh.n_vertices, f"FAIL: OBJ vertex count mismatch ({vertex_count} vs {mesh.n_vertices})"
    assert face_count == mesh.n_faces, f"FAIL: OBJ face count mismatch ({face_count} vs {mesh.n_faces})"
    assert face_count > 0, "FAIL: OBJ has no faces - export only wrote vertices!"
    print("  - PASS: OBJ export contains both vertices and faces")

    # Test 5: Test mesh smoothing
    print("\n[Test 5] Testing mesh smoothing...")
    smoothed_mesh = mesher.smooth_mesh(mesh, iterations=2)
    assert smoothed_mesh.n_faces == mesh.n_faces, "FAIL: Smoothing changed face count"
    assert smoothed_mesh.n_vertices == mesh.n_vertices, "FAIL: Smoothing changed vertex count"
    print(f"  - Smoothed mesh: {smoothed_mesh.n_vertices} vertices, {smoothed_mesh.n_faces} faces")
    print("  - PASS: Mesh smoothing preserved topology")

    # Test 6: Export smoothed mesh and verify
    print("\n[Test 6] Exporting smoothed mesh...")
    with tempfile.NamedTemporaryFile(mode='w', suffix='_smoothed.obj', delete=False) as tmp:
        smoothed_obj_path = tmp.name

    export_mesh_to_obj(smoothed_mesh, smoothed_obj_path)
    sv_count, sf_count = verify_obj_has_faces(smoothed_obj_path)
    assert sf_count > 0, "FAIL: Smoothed mesh OBJ has no faces"
    print(f"  - Smoothed OBJ: {sv_count} vertices, {sf_count} faces")
    print("  - PASS: Smoothed mesh export successful")

    # Cleanup temp files
    os.unlink(obj_path)
    os.unlink(smoothed_obj_path)

    # Final summary
    print("\n" + "=" * 60)
    print("ALL TESTS PASSED!")
    print("=" * 60)
    print(f"\nSummary:")
    print(f"  - Input: {len(points)} point sphere")
    print(f"  - Output: {mesh.n_faces} triangular faces")
    print(f"  - OBJ export: Working correctly with faces")
    print(f"  - Smoothing: Topology preserved")

    return True


if __name__ == "__main__":
    try:
        success = run_tests()
        sys.exit(0 if success else 1)
    except AssertionError as e:
        print(f"\nTEST FAILED: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\nERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
