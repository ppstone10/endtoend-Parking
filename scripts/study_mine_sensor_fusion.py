"""在单帧实测数据上检查三维投影并导出融合 BEV。"""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.mine_sensor_fusion import fuse_frame, timestamp_skew_ms
from interfaces import BEVConfig


def load_kitti_example(directory, lidar_height):
    """读取 OpenMMLab 的 KITTI 000008 示例与 KITTI 原始标定包。"""
    frame_id = '000008'
    points = np.fromfile(directory / f'{frame_id}.bin', dtype='<f4').reshape(-1, 4)
    points[:, 2] += lidar_height
    with Image.open(directory / f'{frame_id}.png') as image:
        rgb = np.asarray(image.convert('RGB'))
    with ZipFile(directory / 'data_object_calib.zip') as archive:
        lines = archive.read(f'training/calib/{frame_id}.txt').decode('ascii').splitlines()
    calib = {key: np.asarray(values.split(), dtype=float) for key, values in
             (line.split(':', 1) for line in lines if ':' in line)}
    rectified_projection = calib['P2'].reshape(3, 4)
    intrinsics = rectified_projection[:, :3]
    rectification = calib['R0_rect'].reshape(3, 3)
    camera_from_lidar = rectification @ calib['Tr_velo_to_cam'].reshape(3, 4)
    camera_from_ego = np.eye(4)
    camera_from_ego[:3] = camera_from_lidar
    camera_from_ego[:3, 3] += np.linalg.solve(intrinsics, rectified_projection[:, 3])
    camera_from_ego[:3, 3] -= camera_from_lidar[:, 2] * lidar_height
    return points, rgb, intrinsics, camera_from_ego


def write_images(output, rgb, arrays):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    depths = arrays['visible_depth_m']
    # 远点先绘制，近点覆盖标记。红色较近，青色较远。
    hue = (np.clip(depths / 40, 0, 1) * 255).astype(int)
    for index in np.argsort(depths)[::-1]:
        x, y = arrays['visible_uv'][index].astype(int)
        tone = hue[index]
        draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(255 - tone, 90 + tone // 2, tone))
    image.save(output / 'projection_overlay.png')

    occupied = arrays['lidar_bev'][0] > 0
    support = arrays['camera_support']
    panel = np.full((*occupied.shape, 3), 20, dtype=np.uint8)
    panel[occupied] = [120, 120, 120]
    panel[support] = np.round(np.moveaxis(arrays['rgb_bev'], 0, -1)[support] * 255).astype(np.uint8)
    # 网格列号递增指向车体左侧，显示时把车体左侧放到图左。
    height, width = occupied.shape
    Image.fromarray(panel[:, ::-1]).resize((width * 3, height * 3), Image.Resampling.NEAREST).save(
        output / 'fused_bev.png')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--frame', type=Path, help='已同步与校正的 NPZ 单帧')
    inputs.add_argument('--kitti-example', type=Path, help='包含 KITTI 000008 图片、点云及官方标定包的目录')
    parser.add_argument('--source', help='NPZ 的数据集、序列、帧身份')
    parser.add_argument('--lidar-height', type=float, help='KITTI 对照的局部近似离地高度，米')
    parser.add_argument('--output', type=Path, required=True, help='新建产物目录')
    parser.add_argument('--resolution', type=float, default=.25)
    parser.add_argument('--extent', type=float, nargs=4, default=(20, 20, 20, 20),
                        metavar=('FRONT', 'BACK', 'LEFT', 'RIGHT'))
    parser.add_argument('--ground-z', type=float, default=.1)
    parser.add_argument('--depth-tolerance', type=float, default=.2)
    parser.add_argument('--max-skew-ms', type=float, default=50)
    args = parser.parse_args()

    lidar_time = camera_time = probabilities = semantic_classes = references = None
    if args.kitti_example:
        if args.lidar_height is None or not np.isfinite(args.lidar_height) or args.lidar_height <= 0:
            parser.error('KITTI 对照需要显式填写正数 --lidar-height')
        if args.source is not None:
            parser.error('KITTI 对照的数据来源已固定')
        points, rgb, intrinsics, extrinsics = load_kitti_example(args.kitti_example, args.lidar_height)
        source = 'KITTI object training 000008, OpenMMLab preprocessed road example'
    else:
        if not args.source or not args.source.strip() or args.lidar_height is not None:
            parser.error('NPZ 输入需要 --source，并直接提供地面基准下的车体系点云')
        with np.load(args.frame, allow_pickle=False) as frame:
            points, rgb = frame['points'], frame['rgb']
            intrinsics, extrinsics = frame['intrinsics'], frame['camera_from_ego']
            if 'lidar_seconds' in frame:
                lidar_time = frame['lidar_seconds'].item()
            if 'camera_seconds' in frame:
                camera_time = frame['camera_seconds'].item()
            probabilities = frame.get('semantic_probabilities')
            semantic_classes = frame.get('semantic_classes')
            if 'reference_indices' in frame or 'reference_uv' in frame:
                if 'reference_indices' not in frame or 'reference_uv' not in frame:
                    parser.error('独立对应点需要同时提供 reference_indices 和 reference_uv')
                references = frame['reference_indices'], frame['reference_uv']
        source = args.source

    if probabilities is not None or semantic_classes is not None:
        if (probabilities is None or probabilities.ndim != 3 or semantic_classes is None
                or semantic_classes.shape != (probabilities.shape[-1],) or semantic_classes.dtype.kind != 'U'
                or not all(name.strip() for name in semantic_classes)
                or len(np.unique(semantic_classes)) != len(semantic_classes)):
            parser.error('语义概率需要按通道顺序提供唯一、非空的 Unicode semantic_classes')

    skew = timestamp_skew_ms(lidar_time, camera_time, args.max_skew_ms)
    grid = BEVConfig(resolution=args.resolution, extent=tuple(args.extent))
    start = perf_counter()
    result = fuse_frame(points, rgb, intrinsics, extrinsics, grid=grid, ground_z=args.ground_z,
                        depth_tolerance=args.depth_tolerance, probabilities=probabilities, references=references)
    result.report.update(
        source=source, lidar_seconds=lidar_time, camera_seconds=camera_time, timestamp_skew_ms=skew,
        max_skew_ms=args.max_skew_ms, lidar_height_assumption_m=args.lidar_height,
        intrinsics=intrinsics.tolist(), camera_from_ego=extrinsics.tolist(),
        semantic_classes=None if semantic_classes is None else semantic_classes.tolist(),
        fusion_elapsed_ms=(perf_counter() - start) * 1000,
    )
    args.output.mkdir(parents=True)
    np.savez_compressed(args.output / 'fusion.npz', **result.arrays)
    write_images(args.output, rgb, result.arrays)
    report = json.dumps(result.report, ensure_ascii=False, indent=2, allow_nan=False)
    (args.output / 'report.json').write_text(report + '\n', encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
