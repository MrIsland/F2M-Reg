import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from config import load_config, parse_args
from prepare_data import make_index
from vision3d.weighted_procrustes import weighted_procrustes


class ReleaseTests(unittest.TestCase):
    def test_relative_config_inheritance_and_cycle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'base.yaml').write_text('value: 1\nnested:\n  left: 2\n')
            (root / 'child.yaml').write_text('inherit_from: base.yaml\nnested:\n  right: 3\n')
            self.assertEqual(load_config(root / 'child.yaml')['nested'], {'left': 2, 'right': 3})
            (root / 'base.yaml').write_text('inherit_from: child.yaml\n')
            with self.assertRaisesRegex(ValueError, 'Cyclic'):
                load_config(root / 'child.yaml')

    def test_checkpoint_override_requires_both_arguments(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(['--cfg', 'configs/scannet_test.yaml', '--ckpt_path', 'weights'])
        args = parse_args(['--cfg', 'configs/scannet_train.yaml', '--ckpt_path', 'weights', '--ckpt_name', 'pretrain.pkl'])
        self.assertTrue(args.cfg['ckpt']['load_ckpt'])
        self.assertEqual(args.cfg['ckpt']['ckpt_name'], 'pretrain.pkl')

    def test_prepare_scannet_keeps_all_selected_scenes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for scene in ['scene0000_00', 'scene0001_00']:
                frames = root / scene / 'frames'
                for sub in ['color', 'depth', 'pose', 'intrinsic']:
                    (frames / sub).mkdir(parents=True)
                (frames / 'color/0.jpg').touch()
                (frames / 'depth/0.png').touch()
                np.savetxt(frames / 'pose/0.txt', np.eye(4))
                np.savetxt(frames / 'intrinsic/intrinsic_color.txt', np.eye(4))
            result = make_index(root, 'scannet', ['scene0000_00', 'scene0001_00'])
            self.assertEqual(len(result['ScanNet']), 2)
            self.assertEqual(result['ScanNet']['scene0000_00']['instances'][0]['extrinsic'].shape, (4, 4))

    def test_procrustes_recovers_transform_and_rejects_nan(self):
        torch.manual_seed(3)
        source = torch.rand(32, 3)
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        translation = torch.tensor([0.2, -0.3, 0.1])
        target = source @ rotation.T + translation
        transform = weighted_procrustes(source, target)
        self.assertTrue(torch.allclose(transform[:3, :3], rotation, atol=1e-4))
        self.assertTrue(torch.allclose(transform[:3, 3], translation, atol=1e-4))
        source[0, 0] = float('nan')
        with self.assertRaises(ValueError):
            weighted_procrustes(source, target)

    def test_best_checkpoint_saves_numeric_step(self):
        from matching_real import Matching_Real
        trainer = Matching_Real.__new__(Matching_Real)
        trainer.model = torch.nn.Linear(2, 2)
        trainer.optimizer = torch.optim.Adam(trainer.model.parameters())
        trainer.step_epoch = 2
        trainer.step = 3
        with tempfile.TemporaryDirectory() as directory:
            trainer.cfg = {'data': {'output': directory}, 'training': {'eval_step': 10}, 'type': 'real'}
            trainer.save_ckpt_best_loss()
            saved = torch.load(Path(directory) / 'best_loss_valid_23.pkl', map_location='cpu')
            self.assertEqual(saved['step'], 23)

    def test_evaluation_low_inlier_fallback_keeps_batch_shape(self):
        import test as evaluation
        evaluator = evaluation.test.__new__(evaluation.test)
        evaluator.device = 'cpu'
        evaluator.n_views = 2
        source = torch.rand(1, 8, 3)
        target = source + 100
        features = torch.rand(1, 8, 4)
        evaluator.model = Mock(return_value=([source, target], [features, features]))
        evaluator.model.generate_pointclouds.return_value = torch.cat([source, target], dim=1)
        evaluator.align = Mock(return_value=torch.eye(4).unsqueeze(0))
        evaluator.Matcher = Mock()
        evaluator.ir_caculator = Mock(return_value={key: torch.ones(1) for key in ['IR', 'FMR', 'RR']})
        evaluator.PsnrAndOverlap_calculator = Mock(return_value=([0.0], [0.0]))
        batch = {'uid': torch.zeros(1, dtype=torch.long), 'K': torch.eye(3).unsqueeze(0)}
        for index in range(2):
            batch['rgb_%d' % index] = torch.rand(1, 3, 2, 2)
            batch['depth_%d' % index] = torch.ones(1, 1, 2, 2)
            batch['Rt_%d' % index] = torch.eye(4)[:3].unsqueeze(0)
        indices = torch.arange(8).unsqueeze(0)
        with patch.object(evaluation, 'get_correspondences_mutual', return_value=(indices, indices, torch.ones(1, 8), None)), patch.object(evaluation, 'chamfer_distance', return_value=(torch.zeros(1), None)), patch.object(evaluation, 'evaluate_pose_Rt', return_value={'vp-error_R': torch.zeros(1)}) as metric:
            result = evaluator.forward_test_batch_ransac_cosine_upcr(batch)
        self.assertEqual(tuple(metric.call_args[0][0].shape), (1, 3, 4))
        self.assertIn('chamfer', result)
        evaluator.Matcher.SC2_PCR.assert_not_called()

    def test_sc2_small_correspondence_set(self):
        from utils.SC2_PCR import Matcher
        torch.manual_seed(4)
        source = torch.rand(1, 8, 3)
        target = source + torch.tensor([0.1, 0.2, 0.3])
        matcher = Matcher(k1=30, k2=20, ratio=0.01)
        result = matcher.SC2_PCR(source, target)
        self.assertEqual(tuple(result.shape), (1, 4, 4))
        self.assertTrue(torch.isfinite(result).all())

    def test_validation_includes_last_pair(self):
        from Dataset.ScanNet_Valid_Hybrid import ScanNet_Valid_Hybrid
        from Dataset.ThreeMatch_Valid_Hybrid import ThreeMatch_Valid_Hybrid
        data = {'dataset': {'scene': {'instances': {i: {} for i in range(3)}}}}
        for cls in [ScanNet_Valid_Hybrid, ThreeMatch_Valid_Hybrid]:
            dataset = cls.__new__(cls)
            dataset.view_spacing = 1
            dataset.num_views = 2
            self.assertEqual(len(dataset.dict_to_instances(data, True)), 2)

    def test_rgbd_loader_cpp_collation_and_model_forward(self):
        import pickle
        from PIL import Image
        from Dataset.ScanNet_Valid_Hybrid import ScanNet_Valid_Hybrid
        from Dataset.builder import collate_fn_hybrid
        from utils.model_utils import build_model
        cfg = load_config('configs/scannet_test.yaml')
        cfg['matching']['device'] = 'cpu'
        cfg['hybrid_matching']['view_spacing'] = 1
        cfg['hybrid_matching']['img_dim'] = 32
        cfg['cam']['png_depth_scale'] = 5000.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            intrinsic = np.array([[40., 0., 16.], [0., 40., 16.], [0., 0., 1.]])
            instances = {}
            rng = np.random.RandomState(0)
            for index in range(2):
                rgb_name = '%d.jpg' % index
                depth_name = '%d.png' % index
                Image.fromarray(rng.randint(0, 255, size=(32, 32, 3), dtype=np.uint8)).save(root / rgb_name)
                Image.fromarray(np.full((32, 32), 5000, dtype=np.uint16)).save(root / depth_name)
                instances[index] = {'rgb_path': rgb_name, 'dep_path': depth_name, 'intrinsic': intrinsic, 'extrinsic': np.eye(4)}
            path = root / 'index.pkl'
            with path.open('wb') as stream:
                pickle.dump({'ScanNet': {'scene': {'instances': instances, 'ori_num_frames': 2}}}, stream)
            cfg['pkl']['test'] = {'path': str(path), 'data_path': directory}
            dataset = ScanNet_Valid_Hybrid(cfg, directory, 'test')
            self.assertEqual(len(dataset), 1)
            sample = dataset[0]
            self.assertTrue(torch.allclose(sample['depth_0'], torch.ones_like(sample['depth_0'])))
            batch = collate_fn_hybrid([sample], cfg, np.array([30, 30, 35]))
            model = build_model(cfg).eval()
            with torch.no_grad():
                points, features = model(batch, [batch['rgb_0'], batch['rgb_1']], batch['K'], [batch['depth_0'], batch['depth_1']])
            self.assertEqual(tuple(features[0].shape), (1, 1024, 32))
            self.assertTrue(all(torch.isfinite(value).all() for value in points + features))


if __name__ == '__main__':
    unittest.main(verbosity=2)
