import argparse
import json
import pickle
from pathlib import Path

import numpy as np


def read_scenes(path, split):
    result = []
    for line in Path(path).read_text().splitlines():
        fields = [part.strip() for part in line.split(',')]
        if len(fields) == 1 and fields[0]:
            result.append(fields[0])
        elif len(fields) == 2 and fields[0].lower() == split:
            result.append(fields[1])
    if not result:
        raise ValueError('No scenes found for split ' + split)
    return result


def make_index(root, dataset, scenes, allow_unposed=False):
    root = Path(root)
    class_id = {'scannet': 'ScanNet', '3dmatch': '3DMatch', 'sim_rgbd': 'Sim_RGBD'}[dataset]
    result = {class_id: {}}
    for scene in scenes:
        if dataset == 'scannet':
            frames = root / scene / 'frames'
            intrinsic = np.loadtxt(frames / 'intrinsic/intrinsic_color.txt')[:3, :3]
            images = sorted((frames / 'color').glob('*.jpg'), key=lambda p: int(p.stem))
            items = [(int(p.stem), p, frames / 'depth' / (p.stem + '.png'), frames / 'pose' / (p.stem + '.txt')) for p in images]
            groups = [(scene, items, intrinsic)]
        elif dataset == '3dmatch':
            intrinsic = np.loadtxt(root / scene / 'camera-intrinsics.txt')[:3, :3]
            groups = []
            for sequence in sorted((root / scene).glob('seq-*')):
                items = []
                for image in sorted(sequence.glob('*.color.png')):
                    stem = image.name[:-len('.color.png')]
                    items.append((int(stem.split('-')[-1]), image, sequence / (stem + '.depth.png'), sequence / (stem + '.pose.txt')))
                groups.append((scene + '_' + sequence.name, items, intrinsic))
        else:
            camera = json.loads((root / scene / 'cam_params.json').read_text())['camera']
            intrinsic = np.array([[camera['fx'], 0, camera['cx']], [0, camera['fy'], camera['cy']], [0, 0, 1]])
            poses = np.loadtxt(root / scene / 'traj_collation.txt').reshape(-1, 4, 4)
            frames = root / scene / 'results'
            items = [(i, frames / ('frame%06d.png' % i), frames / ('depth%06d.png' % i), pose @ np.diag([1., -1., -1., 1.])) for i, pose in enumerate(poses)]
            groups = [(scene, items, intrinsic)]
        for name, items, intrinsic in groups:
            instances = {}
            for frame_id, rgb, depth, pose in items:
                if not rgb.is_file() or not depth.is_file():
                    continue
                if isinstance(pose, Path):
                    pose = np.loadtxt(pose) if pose.is_file() else np.full((4, 4), np.nan)
                if pose.shape != (4, 4) or not np.isfinite(pose).all():
                    if allow_unposed:
                        pose = np.eye(4)
                    else:
                        continue
                instances[frame_id] = {'rgb_path': str(rgb.relative_to(root)), 'dep_path': str(depth.relative_to(root)), 'extrinsic': pose, 'intrinsic': intrinsic}
            if instances:
                result[class_id][name] = {'instances': instances, 'ori_num_frames': max(item[0] for item in items) + 1}
    if not result[class_id]:
        raise ValueError('No valid frames found; check the dataset layout and scene list')
    return result


def main():
    parser = argparse.ArgumentParser(description='Create a F2M-Reg RGB-D index')
    parser.add_argument('--dataset', choices=['scannet', '3dmatch', 'sim_rgbd'], required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--scene-list', required=True)
    parser.add_argument('--split', choices=['train', 'valid', 'test'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--allow-unposed', action='store_true')
    args = parser.parse_args()
    if args.allow_unposed and (args.split != 'train' or args.dataset == 'sim_rgbd'):
        parser.error('--allow-unposed is only valid for real-data training')
    scenes = read_scenes(args.scene_list, args.split)
    index = make_index(args.data_root, args.dataset, scenes, args.allow_unposed)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('wb') as stream:
        pickle.dump(index, stream, protocol=4)
    print('Saved', output)


if __name__ == '__main__':
    main()
