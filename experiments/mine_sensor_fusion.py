"""离线 LiDAR 与已校正相机的单帧几何融合。"""

from dataclasses import dataclass

import numpy as np

from interfaces import BEVConfig, LiDARFrame
from sensor2bev import LiDAR2BEV


@dataclass
class FusionResult:
    arrays: dict[str, np.ndarray]
    report: dict


def timestamp_skew_ms(lidar_seconds, camera_seconds, limit_ms):
    if not np.isfinite(limit_ms) or limit_ms < 0:
        raise ValueError("同步门限必须为非负有限毫秒数")
    if lidar_seconds is None and camera_seconds is None:
        return None
    if lidar_seconds is None or camera_seconds is None or not np.isfinite([lidar_seconds, camera_seconds]).all():
        raise ValueError("需要成对提供有限的秒级时间戳")
    skew = abs(lidar_seconds - camera_seconds) * 1000
    if skew > limit_ms:
        raise ValueError(f"点云和图像同步偏差 {skew:.3f} ms 超过 {limit_ms:g} ms")
    return skew


def _project(xyz, intrinsics, camera_from_ego, image_shape):
    optical = xyz @ camera_from_ego[:3, :3].T + camera_from_ego[:3, 3]
    depth = optical[:, 2]
    image_homogeneous = optical @ intrinsics.T
    uv = np.full((len(xyz), 2), np.nan)
    positive = depth > 1e-6
    uv[positive] = image_homogeneous[positive, :2] / depth[positive, None]
    height, width = image_shape
    inside = positive & (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return uv, depth, inside


def _cell_mean(values, row, col, counts):
    totals = np.zeros((*counts.shape, values.shape[1]), dtype=np.float32)
    np.add.at(totals, (row, col), values)
    totals /= np.maximum(counts[..., None], 1)
    return np.moveaxis(totals, -1, 0)


def _pixel_distances(projected, reference):
    if not len(projected):
        return None
    distances = np.linalg.norm(projected - reference, axis=1)
    return {'median': float(np.median(distances)), 'p95': float(np.percentile(distances, 95))}


def _reference_errors(references, uv, plane_uv, in_frame, plane_in_frame, image_shape):
    indices, pixels = references
    height, width = image_shape
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices >= len(uv))
            or len(np.unique(indices)) != len(indices) or pixels.shape != (len(indices), 2)
            or not np.isfinite(pixels).all() or np.any(pixels < 0)
            or np.any(pixels >= [width, height])):
        raise ValueError("独立对应点需要唯一有效的点云索引及图内像素坐标")
    in_both = in_frame[indices] & plane_in_frame[indices]
    common = indices[in_both]
    return {
        'annotated_points': len(indices),
        'calibrated_in_frame': int(in_frame[indices].sum()),
        'plane_in_frame': int(plane_in_frame[indices].sum()),
        'paired_points': len(common),
        'calibrated_error_px': _pixel_distances(uv[common], pixels[in_both]),
        'plane_error_px': _pixel_distances(plane_uv[common], pixels[in_both]),
    }


def fuse_frame(points, rgb, intrinsics, camera_from_ego, *, grid: BEVConfig,
               ground_z, depth_tolerance, probabilities=None, references=None) -> FusionResult:
    points = np.asarray(points, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    camera_from_ego = np.asarray(camera_from_ego, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError("点云必须为有限的 N×4 [x, y, z, intensity]")
    if rgb.ndim != 3 or rgb.shape[2] != 3 or not all(rgb.shape) or rgb.dtype != np.uint8:
        raise ValueError("RGB 图像必须为非空 H×W×3 uint8")
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or np.any(intrinsics.diagonal() <= 0) or not np.allclose(intrinsics[2], [0, 0, 1])):
        raise ValueError("校正图像需要有效的 3×3 相机内参")
    rotation = camera_from_ego[:3, :3] if camera_from_ego.shape == (4, 4) else None
    if (rotation is None or not np.isfinite(camera_from_ego).all()
            or not np.allclose(camera_from_ego[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)):
        raise ValueError("外参必须为从车体系到相机光学系的 4×4 刚体变换")
    if not np.isfinite([ground_z, depth_tolerance]).all() or depth_tolerance < 0:
        raise ValueError("地面阈值必须有限，深度容差必须为非负有限米数")
    if probabilities is not None and (
        probabilities.ndim != 3 or probabilities.shape[:2] != rgb.shape[:2]
        or probabilities.shape[2] < 1 or not np.isfinite(probabilities).all()
        or np.any(probabilities < 0) or np.any(probabilities > 1)
    ):
        raise ValueError("图像语义概率必须为同尺寸 H×W×K，取值在 [0, 1]")

    xyz = points[:, :3].astype(np.float64)
    uv, depth, in_frame = _project(xyz, intrinsics, camera_from_ego, rgb.shape[:2])
    projected = np.flatnonzero(in_frame)
    u, v = uv[projected].astype(np.intp).T
    closest = np.full(rgb.shape[:2], np.inf)
    np.minimum.at(closest, (v, u), depth[projected])
    visible = projected[depth[projected] <= closest[v, u] + depth_tolerance]

    plane_xyz = xyz.copy()
    plane_xyz[:, 2] = 0
    plane_uv, _, plane_in_frame = _project(plane_xyz, intrinsics, camera_from_ego, rgb.shape[:2])
    comparable = in_frame & plane_in_frame

    front, _, _, right = grid.extent
    rows = np.floor((front - xyz[visible, 0]) / grid.resolution).astype(np.intp)
    cols = np.floor((xyz[visible, 1] + right) / grid.resolution).astype(np.intp)
    height, width = grid.shape
    in_grid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    rows, cols = rows[in_grid], cols[in_grid]
    u, v = uv[visible[in_grid]].astype(np.intp).T
    counts = np.zeros(grid.shape, dtype=np.int32)
    np.add.at(counts, (rows, cols), 1)
    lidar = LiDAR2BEV(config=grid, ground_z=ground_z, max_points=max(len(points), 1))
    geometry = lidar.to_bev(LiDARFrame(points), 0, 0, 0)
    arrays = {
        'lidar_bev': geometry.data,
        'rgb_bev': _cell_mean(rgb[v, u] / 255.0, rows, cols, counts),
        'camera_support': counts > 0,
        'camera_point_count': counts,
        'visible_point_indices': visible,
        'visible_uv': uv[visible],
        'visible_depth_m': depth[visible],
    }
    if probabilities is not None:
        arrays['semantic_bev'] = _cell_mean(probabilities[v, u], rows, cols, counts)

    occupied = geometry.data[0] > 0
    report = {
        'lidar_points': len(points),
        'camera_in_frame': int(in_frame.sum()),
        'camera_visible': len(visible),
        'camera_visible_in_bev': int(in_grid.sum()),
        'plane_comparable_points': int(comparable.sum()),
        'plane_displacement_px': _pixel_distances(uv[comparable], plane_uv[comparable]),
        'rgb_supported_bev_cells': int((counts > 0).sum()),
        'bev_occupied_cells': int(occupied.sum()),
        'occupied_cells_with_camera_support': int((occupied & (counts > 0)).sum()),
        'bev': geometry.to_metadata(),
        'ground_z_m': ground_z,
        'depth_tolerance_m': depth_tolerance,
    }
    if references is not None:
        report['reference_reprojection'] = _reference_errors(
            references, uv, plane_uv, in_frame, plane_in_frame, rgb.shape[:2])
    return FusionResult(arrays, report)
