from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


FRAME_WIDTH = 468
FRAME_HEIGHT = 936
COLUMNS = 8
ROWS = 4
FRAME_COUNT = COLUMNS * ROWS
YAW_STEP_DEGREES = 360 / FRAME_COUNT

VOXEL_BASE = np.array([224, 224, 218], dtype=np.float32)
VOXEL_DARK = np.array([70, 72, 78], dtype=np.float32)
VOXEL_HIGHLIGHT = np.array([255, 255, 255], dtype=np.float32)

GLYPHS_5X7 = {
    "A": (
        "01110",
        "10001",
        "10001",
        "11111",
        "10001",
        "10001",
        "10001",
    ),
    "B": (
        "11110",
        "10001",
        "10001",
        "11110",
        "10001",
        "10001",
        "11110",
    ),
    "C": (
        "01111",
        "10000",
        "10000",
        "10000",
        "10000",
        "10000",
        "01111",
    ),
    "E": (
        "11111",
        "10000",
        "10000",
        "11110",
        "10000",
        "10000",
        "11111",
    ),
    "I": (
        "11111",
        "00100",
        "00100",
        "00100",
        "00100",
        "00100",
        "11111",
    ),
    "J": (
        "00111",
        "00010",
        "00010",
        "00010",
        "10010",
        "10010",
        "01100",
    ),
    "R": (
        "11110",
        "10001",
        "10001",
        "11110",
        "10100",
        "10010",
        "10001",
    ),
    "S": (
        "01111",
        "10000",
        "10000",
        "01110",
        "00001",
        "00001",
        "11110",
    ),
    "U": (
        "10001",
        "10001",
        "10001",
        "10001",
        "10001",
        "10001",
        "01110",
    ),
    "Y": (
        "10001",
        "10001",
        "01010",
        "00100",
        "00100",
        "00100",
        "00100",
    ),
}


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    faces: np.ndarray
    face_colors: np.ndarray | None = None


def normalize(vector: np.ndarray) -> np.ndarray:
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    return vector / np.maximum(length, 1e-8)


def load_obj(path: Path, z_up: bool = False) -> Mesh:
    vertices: list[list[float]] = []
    faces: list[list[int]] = []

    with path.open("r", encoding="utf-8", errors="ignore") as obj_file:
        for raw_line in obj_file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == "f" and len(parts) >= 4:
                face_indices = []
                for token in parts[1:]:
                    vertex_token = token.split("/")[0]
                    if not vertex_token:
                        continue
                    index = int(vertex_token)
                    if index < 0:
                        index = len(vertices) + index
                    else:
                        index -= 1
                    face_indices.append(index)

                for i in range(1, len(face_indices) - 1):
                    faces.append([face_indices[0], face_indices[i], face_indices[i + 1]])

    if not vertices or not faces:
        raise ValueError(f"{path} does not contain OBJ vertices and faces.")

    vertex_array = np.asarray(vertices, dtype=np.float32)
    if z_up:
        vertex_array = vertex_array[:, [0, 2, 1]]
        vertex_array[:, 2] *= -1

    return Mesh(vertex_array, np.asarray(faces, dtype=np.int32))


def uv_sphere(center: tuple[float, float, float], radius: float, rings: int = 16, segments: int = 32) -> Mesh:
    vertices = []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings
        y = math.cos(phi) * radius
        ring_radius = math.sin(phi) * radius
        for segment in range(segments):
            theta = math.tau * segment / segments
            vertices.append([
                center[0] + math.cos(theta) * ring_radius,
                center[1] + y,
                center[2] + math.sin(theta) * ring_radius,
            ])

    faces = []
    for ring in range(rings):
        for segment in range(segments):
            a = ring * segments + segment
            b = ring * segments + (segment + 1) % segments
            c = (ring + 1) * segments + segment
            d = (ring + 1) * segments + (segment + 1) % segments
            faces.append([a, c, b])
            faces.append([b, c, d])

    return Mesh(np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32))


def cylinder(
    y_min: float,
    y_max: float,
    radius_bottom: float,
    radius_top: float,
    segments: int = 36,
    center: tuple[float, float] = (0.0, 0.0),
) -> Mesh:
    vertices = []
    for y, radius in ((y_min, radius_bottom), (y_max, radius_top)):
        for segment in range(segments):
            theta = math.tau * segment / segments
            vertices.append([
                center[0] + math.cos(theta) * radius,
                y,
                center[1] + math.sin(theta) * radius,
            ])
    vertices.append([center[0], y_min, center[1]])
    vertices.append([center[0], y_max, center[1]])
    bottom_center = len(vertices) - 2
    top_center = len(vertices) - 1

    faces = []
    for segment in range(segments):
        a = segment
        b = (segment + 1) % segments
        c = segments + segment
        d = segments + (segment + 1) % segments
        faces.append([a, c, b])
        faces.append([b, c, d])
        faces.append([bottom_center, b, a])
        faces.append([top_center, c, d])

    return Mesh(np.asarray(vertices, dtype=np.float32), np.asarray(faces, dtype=np.int32))


def cuboid(center: tuple[float, float, float], size: tuple[float, float, float]) -> Mesh:
    cx, cy, cz = center
    sx, sy, sz = (component * 0.5 for component in size)
    vertices = np.asarray(
        [
            [cx - sx, cy - sy, cz - sz],
            [cx + sx, cy - sy, cz - sz],
            [cx + sx, cy + sy, cz - sz],
            [cx - sx, cy + sy, cz - sz],
            [cx - sx, cy - sy, cz + sz],
            [cx + sx, cy - sy, cz + sz],
            [cx + sx, cy + sy, cz + sz],
            [cx - sx, cy + sy, cz + sz],
        ],
        dtype=np.float32,
    )
    faces = np.asarray(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 6, 5],
            [4, 7, 6],
            [0, 4, 5],
            [0, 5, 1],
            [3, 2, 6],
            [3, 6, 7],
            [1, 5, 6],
            [1, 6, 2],
            [0, 3, 7],
            [0, 7, 4],
        ],
        dtype=np.int32,
    )
    return Mesh(vertices, faces)


def merge_meshes(meshes: list[Mesh]) -> Mesh:
    vertices = []
    faces = []
    face_colors = []
    has_face_colors = any(mesh.face_colors is not None for mesh in meshes)
    offset = 0
    for mesh in meshes:
        vertices.append(mesh.vertices)
        faces.append(mesh.faces + offset)
        if has_face_colors:
            if mesh.face_colors is None:
                color = np.tile(VOXEL_BASE, (len(mesh.faces), 1))
            else:
                color = mesh.face_colors
            face_colors.append(color)
        offset += len(mesh.vertices)
    colors = np.vstack(face_colors).astype(np.float32) if has_face_colors else None
    return Mesh(np.vstack(vertices), np.vstack(faces), colors)


def with_color(mesh: Mesh, color: tuple[int, int, int]) -> Mesh:
    colors = np.tile(np.asarray(color, dtype=np.float32), (len(mesh.faces), 1))
    return Mesh(mesh.vertices, mesh.faces, colors)


def transform_mesh(
    mesh: Mesh,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    translate: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotate: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Mesh:
    vertices = mesh.vertices * np.asarray(scale, dtype=np.float32)
    rx, ry, rz = (math.radians(angle) for angle in rotate)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    x_matrix = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float32)
    y_matrix = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    z_matrix = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    vertices = vertices @ (z_matrix @ y_matrix @ x_matrix).T
    vertices += np.asarray(translate, dtype=np.float32)
    return Mesh(vertices, mesh.faces, mesh.face_colors)


def voxel_word_columns(words: tuple[str, ...] = ("CYBER", "CIRUJAS")) -> Mesh:
    voxel_size = 1.0
    voxel_pitch = 1.18
    voxel_depth = 1.05
    letter_gap = 1.45
    column_gap = 5.25
    glyph_width = 5
    glyph_height = 7
    column_width = (glyph_width - 1) * voxel_pitch
    letter_stride = glyph_height * voxel_pitch + letter_gap
    meshes: list[Mesh] = []

    for word_index, word in enumerate(words):
        x_origin = word_index * (column_width + column_gap)
        for letter_index, letter in enumerate(word):
            glyph = GLYPHS_5X7[letter]
            y_origin = -letter_index * letter_stride
            for row_index, row in enumerate(glyph):
                for column_index, enabled in enumerate(row):
                    if enabled != "1":
                        continue

                    x = x_origin + column_index * voxel_pitch
                    y = y_origin - row_index * voxel_pitch
                    meshes.append(cuboid((x, y, 0.0), (voxel_size, voxel_size, voxel_depth)))

    return merge_meshes(meshes)


def electronic_components_mesh() -> Mesh:
    solder = (205, 213, 210)
    chip_black = (18, 20, 24)
    chip_mark = (218, 224, 218)
    ceramic_yellow = (214, 181, 48)
    capacitor_blue = (30, 84, 178)
    capacitor_dark = (20, 47, 108)
    resistor_body = (204, 154, 92)
    resistor_red = (166, 45, 40)
    resistor_gold = (214, 161, 55)
    diode_black = (22, 22, 24)
    led_red = (220, 40, 44)
    header_black = (16, 17, 18)

    def part(mesh: Mesh, color: tuple[int, int, int]) -> Mesh:
        return with_color(mesh, color)

    def placed(
        meshes: list[Mesh],
        translate: tuple[float, float, float],
        rotate: tuple[float, float, float],
        scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    ) -> Mesh:
        return transform_mesh(merge_meshes(meshes), scale=scale, translate=translate, rotate=rotate)

    chip_parts: list[Mesh] = [
        part(cuboid((0.0, 0.0, 0.0), (3.65, 5.2, 0.78)), chip_black),
        part(cuboid((-0.55, 1.62, 0.45), (0.82, 0.09, 0.10)), chip_mark),
        part(cuboid((0.58, 1.62, 0.45), (0.46, 0.09, 0.10)), chip_mark),
        part(cuboid((0.0, -2.16, 0.46), (0.86, 0.12, 0.10)), chip_mark),
    ]
    for i in range(7):
        y = -1.95 + i * 0.65
        chip_parts.append(part(cuboid((-2.18, y, -0.05), (0.86, 0.20, 0.28)), solder))
        chip_parts.append(part(cuboid((2.18, y, -0.05), (0.86, 0.20, 0.28)), solder))
    chip = placed(chip_parts, translate=(-1.6, 0.45, -0.35), rotate=(18.0, -28.0, -11.0), scale=(1.08, 1.08, 1.08))

    resistor_parts = [
        part(cylinder(-1.65, 1.65, 0.46, 0.46, segments=24), resistor_body),
        part(cylinder(-0.88, -0.66, 0.48, 0.48, segments=24), resistor_red),
        part(cylinder(-0.25, -0.03, 0.48, 0.48, segments=24), chip_black),
        part(cylinder(0.62, 0.84, 0.48, 0.48, segments=24), resistor_gold),
        part(cylinder(-2.7, -1.65, 0.08, 0.08, segments=12), solder),
        part(cylinder(1.65, 2.7, 0.08, 0.08, segments=12), solder),
    ]
    resistor = placed(resistor_parts, translate=(1.95, -1.55, 1.35), rotate=(4.0, 48.0, -67.0), scale=(1.18, 1.18, 1.18))

    diode_parts = [
        part(cylinder(-1.1, 1.1, 0.36, 0.36, segments=20), diode_black),
        part(cylinder(0.62, 0.88, 0.38, 0.38, segments=20), solder),
        part(cylinder(-2.05, -1.1, 0.07, 0.07, segments=10), solder),
        part(cylinder(1.1, 2.05, 0.07, 0.07, segments=10), solder),
    ]
    diode = placed(diode_parts, translate=(-2.9, -2.0, 0.85), rotate=(-8.0, -38.0, 74.0), scale=(1.18, 1.18, 1.18))

    cap_big_parts = [
        part(cylinder(-1.2, 1.2, 0.74, 0.74, segments=28), capacitor_blue),
        part(cuboid((0.0, 0.0, 0.77), (0.14, 2.08, 0.12)), chip_mark),
        part(cylinder(-1.72, -1.2, 0.08, 0.08, segments=10, center=(-0.24, 0.0)), solder),
        part(cylinder(-1.72, -1.2, 0.08, 0.08, segments=10, center=(0.24, 0.0)), solder),
    ]
    cap_big = placed(cap_big_parts, translate=(2.72, 1.32, -0.95), rotate=(-21.0, 22.0, 15.0), scale=(1.22, 1.22, 1.22))

    cap_small_parts = [
        part(cylinder(-0.92, 0.92, 0.52, 0.52, segments=24), capacitor_dark),
        part(cuboid((0.0, 0.0, 0.55), (0.11, 1.55, 0.10)), chip_mark),
        part(cylinder(-1.34, -0.92, 0.06, 0.06, segments=10, center=(-0.18, 0.0)), solder),
        part(cylinder(-1.34, -0.92, 0.06, 0.06, segments=10, center=(0.18, 0.0)), solder),
    ]
    cap_small = placed(cap_small_parts, translate=(-3.12, 1.95, 1.65), rotate=(18.0, -52.0, -20.0), scale=(1.35, 1.35, 1.35))

    led_parts = [
        part(transform_mesh(uv_sphere((0.0, 0.0, 0.0), 0.78, rings=12, segments=24), scale=(1.0, 1.0, 0.78)), led_red),
        part(cylinder(-1.62, -0.46, 0.07, 0.07, segments=10, center=(-0.28, 0.0)), solder),
        part(cylinder(-1.78, -0.46, 0.07, 0.07, segments=10, center=(0.28, 0.0)), solder),
    ]
    led = placed(led_parts, translate=(3.08, -0.25, 2.15), rotate=(-8.0, 38.0, 10.0), scale=(1.12, 1.12, 1.12))

    ceramic_parts = [
        part(cuboid((-0.62, 0.0, 0.0), (1.05, 0.82, 0.64)), ceramic_yellow),
        part(cuboid((0.62, 0.0, 0.0), (1.05, 0.82, 0.64)), ceramic_yellow),
        part(cylinder(-0.86, -0.44, 0.05, 0.05, segments=10, center=(-0.62, 0.0)), solder),
        part(cylinder(-0.86, -0.44, 0.05, 0.05, segments=10, center=(0.62, 0.0)), solder),
    ]
    ceramics = placed(ceramic_parts, translate=(0.38, -2.78, -1.18), rotate=(16.0, 30.0, -18.0), scale=(1.28, 1.28, 1.28))

    header_parts: list[Mesh] = []
    for i in range(6):
        x = -1.45 + i * 0.58
        header_parts.append(part(cuboid((x, 0.0, 0.0), (0.42, 0.52, 0.42)), header_black))
        header_parts.append(part(cuboid((x, 0.0, 0.55), (0.16, 0.16, 0.82)), solder))
    header = placed(header_parts, translate=(-0.25, 2.85, 0.7), rotate=(-25.0, 66.0, 6.0), scale=(1.35, 1.35, 1.35))

    return merge_meshes([chip, resistor, diode, cap_big, cap_small, led, ceramics, header])


def built_in_mesh() -> Mesh:
    return voxel_word_columns()


def prepare_mesh(mesh: Mesh) -> Mesh:
    vertices = mesh.vertices.astype(np.float32).copy()
    faces = mesh.faces.astype(np.int32).copy()

    if np.any(faces < 0) or np.any(faces >= len(vertices)):
        raise ValueError("Mesh contains face indices outside the vertex array.")

    minimum = vertices.min(axis=0)
    maximum = vertices.max(axis=0)
    center = (minimum + maximum) * 0.5
    size = float(np.max(maximum - minimum))
    if size <= 0:
        raise ValueError("Mesh has zero size.")

    vertices = (vertices - center) / size * 2.0
    return Mesh(vertices, faces, mesh.face_colors)


def limit_faces(mesh: Mesh, max_faces: int | None) -> Mesh:
    if max_faces is None or max_faces <= 0 or len(mesh.faces) <= max_faces:
        return mesh

    indices = np.linspace(0, len(mesh.faces) - 1, max_faces, dtype=np.int32)
    face_colors = None if mesh.face_colors is None else mesh.face_colors[indices]
    return Mesh(mesh.vertices, mesh.faces[indices], face_colors)


def compute_vertex_normals(mesh: Mesh) -> np.ndarray:
    vertices = mesh.vertices
    faces = mesh.faces
    normals = np.zeros_like(vertices, dtype=np.float32)

    tri = vertices[faces]
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_normals = normalize(face_normals)

    for corner in range(3):
        np.add.at(normals, faces[:, corner], face_normals)

    return normalize(normals)


def rotation_matrix(yaw_degrees: float, pitch_degrees: float) -> np.ndarray:
    yaw = math.radians(yaw_degrees)
    pitch = math.radians(pitch_degrees)

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)

    yaw_matrix = np.array([
        [cy, 0.0, sy],
        [0.0, 1.0, 0.0],
        [-sy, 0.0, cy],
    ], dtype=np.float32)
    pitch_matrix = np.array([
        [1.0, 0.0, 0.0],
        [0.0, cp, -sp],
        [0.0, sp, cp],
    ], dtype=np.float32)
    return pitch_matrix @ yaw_matrix


def project_vertices(vertices: np.ndarray, width: int, height: int, base: bool, zoom: float) -> tuple[np.ndarray, float]:
    xz_radius = float(np.max(np.hypot(vertices[:, 0], vertices[:, 2])))
    y_min = float(vertices[:, 1].min())
    y_max = float(vertices[:, 1].max())
    y_extent = max(y_max - y_min, 1e-6)

    available_width = width * 0.76
    available_height = height * (0.72 if base else 0.82)
    pixels_per_unit = min(available_width / max(2.0 * xz_radius, 1e-6), available_height / y_extent) * zoom

    foot_y = height * (0.82 if base else 0.88)
    projected = np.empty((len(vertices), 3), dtype=np.float32)
    projected[:, 0] = width * 0.5 + vertices[:, 0] * pixels_per_unit
    projected[:, 1] = foot_y - (vertices[:, 1] - y_min) * pixels_per_unit
    projected[:, 2] = vertices[:, 2]
    return projected, pixels_per_unit


def shade(
    normals: np.ndarray,
    seed_noise: np.ndarray | None = None,
    base_color: np.ndarray | None = None,
) -> np.ndarray:
    visible_normals = np.where(normals[:, :, 2:3] < 0, -normals, normals)
    visible_normals = normalize(visible_normals)

    light = np.array([-0.48, 0.72, 0.50], dtype=np.float32)
    light = light / np.linalg.norm(light)
    view = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    halfway = normalize(light + view)

    lambert = np.clip(np.sum(visible_normals * light, axis=2), 0.0, 1.0)
    specular = np.clip(np.sum(visible_normals * halfway, axis=2), 0.0, 1.0) ** 22
    rim = np.clip(1.0 - visible_normals[:, :, 2], 0.0, 1.0) ** 2

    grain = 0.0 if seed_noise is None else seed_noise
    base = VOXEL_BASE if base_color is None else base_color.astype(np.float32)
    dark = VOXEL_DARK if base_color is None else np.clip(base * 0.30, 8, 255)
    highlight = VOXEL_HIGHLIGHT if base_color is None else np.clip(base * 1.22 + 42, 0, 255)

    voxel = dark * (1.0 - lambert[:, :, None]) + base * (0.62 + lambert[:, :, None] * 0.56)
    voxel += highlight * (specular[:, :, None] * 0.36 + rim[:, :, None] * 0.08)
    voxel += grain[:, :, None] * 5.0
    return np.clip(voxel, 0, 255)


def render_mesh_frame(
    mesh: Mesh,
    vertex_normals: np.ndarray,
    yaw_degrees: float,
    pitch_degrees: float,
    supersample: int,
    base: bool,
    seed: int,
    zoom: float,
) -> Image.Image:
    width = FRAME_WIDTH * supersample
    height = FRAME_HEIGHT * supersample
    matrix = rotation_matrix(yaw_degrees, pitch_degrees)
    rotated_vertices = mesh.vertices @ matrix.T
    rotated_normals = vertex_normals @ matrix.T
    projected, _ = project_vertices(rotated_vertices, width, height, base, zoom)

    color_buffer = np.zeros((height, width, 3), dtype=np.float32)
    alpha_buffer = np.zeros((height, width), dtype=bool)
    z_buffer = np.full((height, width), -np.inf, dtype=np.float32)

    face_depth = rotated_vertices[mesh.faces, 2].mean(axis=1)
    draw_order = np.argsort(face_depth)
    rng = np.random.default_rng(seed)

    for face_index in draw_order:
        face = mesh.faces[face_index]
        points = projected[face]
        x0 = max(int(math.floor(np.min(points[:, 0]))), 0)
        x1 = min(int(math.ceil(np.max(points[:, 0]))), width - 1)
        y0 = max(int(math.floor(np.min(points[:, 1]))), 0)
        y1 = min(int(math.ceil(np.max(points[:, 1]))), height - 1)
        if x0 > x1 or y0 > y1:
            continue

        p0, p1, p2 = points
        denominator = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(float(denominator)) < 1e-5:
            continue

        yy, xx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        xx = xx.astype(np.float32) + 0.5
        yy = yy.astype(np.float32) + 0.5

        w0 = ((p1[1] - p2[1]) * (xx - p2[0]) + (p2[0] - p1[0]) * (yy - p2[1])) / denominator
        w1 = ((p2[1] - p0[1]) * (xx - p2[0]) + (p0[0] - p2[0]) * (yy - p2[1])) / denominator
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -0.001) & (w1 >= -0.001) & (w2 >= -0.001)
        if not np.any(inside):
            continue

        depth = w0 * p0[2] + w1 * p1[2] + w2 * p2[2]
        region_z = z_buffer[y0:y1 + 1, x0:x1 + 1]
        update = inside & (depth > region_z)
        if not np.any(update):
            continue

        normals = (
            w0[:, :, None] * rotated_normals[face[0]]
            + w1[:, :, None] * rotated_normals[face[1]]
            + w2[:, :, None] * rotated_normals[face[2]]
        )
        grain = rng.normal(0.0, 0.18, size=depth.shape).astype(np.float32)
        base_color = None if mesh.face_colors is None else mesh.face_colors[face_index]
        colors = shade(normalize(normals), grain, base_color)

        region_color = color_buffer[y0:y1 + 1, x0:x1 + 1]
        region_alpha = alpha_buffer[y0:y1 + 1, x0:x1 + 1]
        region_color[update] = colors[update]
        region_alpha[update] = True
        region_z[update] = depth[update]

    alpha_image = Image.fromarray((alpha_buffer.astype(np.uint8) * 255), "L")
    shadow = alpha_image.filter(ImageFilter.GaussianBlur(8 * supersample))
    shadow_layer = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    shadow_layer.putalpha(shadow.point(lambda value: int(value * 0.42)))

    rgba = np.dstack((np.clip(color_buffer, 0, 255).astype(np.uint8), alpha_buffer.astype(np.uint8) * 255))
    object_layer = Image.fromarray(rgba, "RGBA")

    frame = Image.new("RGBA", (width, height), (0, 0, 0, 255))
    frame.alpha_composite(shadow_layer, (int(18 * supersample), int(22 * supersample)))
    frame.alpha_composite(object_layer)
    if base:
        add_pedestal(frame, yaw_degrees, supersample)

    if supersample > 1:
        frame = frame.resize((FRAME_WIDTH, FRAME_HEIGHT), Image.Resampling.LANCZOS)
    return frame


def add_pedestal(frame: Image.Image, yaw_degrees: float, scale: int) -> None:
    draw = ImageDraw.Draw(frame, "RGBA")
    theta = math.radians(yaw_degrees)
    width, height = frame.size
    cx = width // 2
    base_y = int(height * 0.84)
    rx = int(width * 0.27 * (0.84 + 0.16 * abs(math.cos(theta))))
    ry = int(height * 0.036)

    draw.ellipse((cx - rx, base_y - ry, cx + rx, base_y + ry), fill=(125, 46, 25, 255))
    draw.ellipse((cx - rx, base_y - ry - 18 * scale, cx + rx, base_y + ry - 18 * scale), fill=(190, 86, 47, 255))
    draw.arc(
        (cx - rx, base_y - ry - 18 * scale, cx + rx, base_y + ry - 18 * scale),
        184,
        356,
        fill=(255, 169, 114, 180),
        width=max(1, 3 * scale),
    )
    draw.arc(
        (cx - rx, base_y - ry, cx + rx, base_y + ry),
        10,
        170,
        fill=(43, 14, 9, 210),
        width=max(1, 4 * scale),
    )


def make_sheet(mesh: Mesh, output: Path, pitch: float, yaw_offset: float, supersample: int, base: bool, zoom: float) -> None:
    mesh = prepare_mesh(mesh)
    vertex_normals = compute_vertex_normals(mesh)
    sheet = Image.new("RGBA", (FRAME_WIDTH * COLUMNS, FRAME_HEIGHT * ROWS), (0, 0, 0, 255))
    started_at = time.perf_counter()
    print(f"Mesh: {len(mesh.vertices)} vertices, {len(mesh.faces)} triangles.", flush=True)

    for frame_index in range(FRAME_COUNT):
        yaw = yaw_offset + frame_index * YAW_STEP_DEGREES
        print(
            f"[{frame_index + 1:02d}/{FRAME_COUNT}] rendering yaw {yaw:7.2f} deg...",
            flush=True,
        )
        frame = render_mesh_frame(
            mesh,
            vertex_normals,
            yaw,
            pitch_degrees=pitch,
            supersample=supersample,
            base=base,
            seed=1000 + frame_index * 31,
            zoom=zoom,
        )
        x = (frame_index % COLUMNS) * FRAME_WIDTH
        y = (frame_index // COLUMNS) * FRAME_HEIGHT
        sheet.alpha_composite(frame, (x, y))

    sheet.convert("RGB").save(output, optimize=True)
    elapsed = time.perf_counter() - started_at
    print(f"Done in {elapsed:.1f}s.", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate an 8x4 sprite sheet of rotating voxel text or electronic components."
    )
    parser.add_argument("--obj", type=Path, help="Path to an OBJ mesh to render. Uses a built-in mesh if omitted.")
    parser.add_argument("--preset", choices=("cyber", "electronics"), default="cyber", help="Built-in mesh to render.")
    parser.add_argument("--output", help="Output PNG path.")
    parser.add_argument("--z-up", action="store_true", help="Treat the OBJ as Z-up instead of Y-up.")
    parser.add_argument("--pitch", type=float, default=-6.0, help="Camera/object pitch in degrees.")
    parser.add_argument("--yaw-offset", type=float, default=0.0, help="Starting yaw angle in degrees.")
    parser.add_argument("--supersample", type=int, default=1, choices=(1, 2, 3), help="Antialiasing scale.")
    parser.add_argument("--zoom", type=float, help="Render zoom. Electronics defaults closer than cyber.")
    parser.add_argument("--max-faces", type=int, help="Render at most this many triangles from dense OBJ files.")
    parser.add_argument("--base", action="store_true", help="Add a clay pedestal under the object.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.obj:
        mesh = load_obj(args.obj, z_up=args.z_up)
    elif args.preset == "electronics":
        mesh = electronic_components_mesh()
    else:
        mesh = built_in_mesh()

    output = Path(args.output or ("electronics32.png" if args.preset == "electronics" else "cybercirujas32.png"))
    zoom = args.zoom if args.zoom is not None else (1.55 if args.preset == "electronics" and not args.obj else 1.0)
    mesh = limit_faces(mesh, args.max_faces)
    make_sheet(mesh, output, args.pitch, args.yaw_offset, args.supersample, args.base, zoom)
    print(f"Wrote {output} ({FRAME_WIDTH * COLUMNS}x{FRAME_HEIGHT * ROWS})")


if __name__ == "__main__":
    main()
