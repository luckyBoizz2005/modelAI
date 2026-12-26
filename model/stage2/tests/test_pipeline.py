"""Run: python -m unittest discover -s stage2/tests -v."""

import csv
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from stage2.data import (EITDataset, checked_volume, dataset_records,
                         fit_normalization, normalize)
from stage2.engine import (load_checkpoint, random_state, restore_random_state,
                           save_checkpoint, seed_everything, segmentation_loss)
from stage2.evaluate import segmentation_metrics, summarize
from stage2.model import ResidualUNet3D
from stage2 import train, evaluate
from stage2.train import run_pipeline


ROOT = Path(__file__).resolve().parents[2] / "dataset/dataset_eit_H_MULTI_5000"


class MetricsTests(unittest.TestCase):
    def test_empty_conventions_and_undefined_centroids(self):
        zero = np.zeros((8, 8, 8), dtype=np.uint8)
        one = zero.copy()
        one[1, 2, 3] = 1
        empty = segmentation_metrics(zero, zero)
        self.assertEqual((empty["dice"], empty["iou"]), (1.0, 1.0))
        self.assertIsNone(empty["centroid_distance"])
        for p, t in ((one, zero), (zero, one)):
            r = segmentation_metrics(p, t)
            self.assertEqual((r["dice"], r["iou"]), (0.0, 0.0))
            self.assertIsNone(r["centroid_distance"])
        summary = summarize([empty, segmentation_metrics(one, one)])
        self.assertEqual(summary["centroid_undefined_samples"], 1)
        self.assertEqual(summary["dice"], 1.0)

    def test_physical_axis_errors_and_height(self):
        p = np.zeros((8, 8, 8), dtype=np.uint8)
        t = p.copy()
        t[1, 1, 1] = 1
        p[2, 3, 4:6] = 1
        grid = {"spacing": [.1, .2, .3], "coordinate_unit": "model_length_unit"}
        r = segmentation_metrics(p, t, grid)
        np.testing.assert_allclose([r[f"centroid_{a}_offset"] for a in "xyz"], [.1, .4, 1.05])
        self.assertAlmostEqual(r["height_z_error"], .3)

    def test_average_is_per_sample(self):
        t = np.ones((4, 4, 4), dtype=np.uint8)
        good, bad = segmentation_metrics(t, t), segmentation_metrics(np.zeros_like(t), t)
        summary = summarize([good, bad])
        self.assertEqual(summary["dice"], .5)
        self.assertEqual(summary["height_z_mae"], 2.0)
        self.assertEqual(summary["height_z_mae"], summary["height_z_error"])
        self.assertAlmostEqual(summary["height_z_rmse"], np.sqrt(8))


class DataTests(unittest.TestCase):
    def test_reject_shape_nonfinite_and_nonbinary_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "volume.npy"
            np.save(path, np.zeros((2, 2, 3)))
            with self.assertRaises(ValueError):
                checked_volume(path, (2, 2, 2))
            np.save(path, np.full((2, 2, 2), np.nan))
            with self.assertRaises(ValueError):
                checked_volume(path, (2, 2, 2))
            np.save(path, np.full((2, 2, 2), .5))
            with self.assertRaises(ValueError):
                checked_volume(path, (2, 2, 2), label=True)

    def test_normalization_uses_only_train_inside_tank(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            values = np.arange(8, dtype=np.float32).reshape(2, 2, 2)-4
            np.save(root / "train.npy", values)
            tank = np.zeros((2, 2, 2), dtype=bool)
            tank[0] = True
            # The validation file does not exist: fitting must never access it.
            records = [{"split": "train", "input": "train.npy", "sample_id": "train"},
                       {"split": "val", "input": "must_not_be_read.npy", "sample_id": "val"}]
            stats = fit_normalization(root, records, values.shape, tank)
            self.assertAlmostEqual(stats["mean"][0], float(values[tank].mean()))
            self.assertEqual(stats["sample_ids"], ["train"])
            result = normalize(values, stats, tank)
            self.assertEqual(result.shape, (1, 2, 2, 2))
            np.testing.assert_array_equal(result[0][~tank], 0)
            np.testing.assert_allclose(result[0][tank].mean(), 0, atol=1e-7)

    @unittest.skipUnless((ROOT / "manifest.csv").is_file(), "Real dataset not available")
    def test_real_dataset_pairing_xyz_and_dtypes(self):
        with (ROOT / "manifest.csv").open(encoding="utf-8-sig", newline="") as manifest:
            rows = list(csv.DictReader(manifest))
        splits = ("train", "val", "test")
        self.assertEqual([sum(row["split"] == split for row in rows) for split in splits],
                         [4000, 500, 500])
        selected = [next(row for row in rows if row["split"] == split) for split in splits]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model").mkdir()
            for filename in ("config.json", "tank_mask.npy"):
                shutil.copyfile(ROOT / "model" / filename, root / "model" / filename)
            for row in selected:
                folder = Path(row["split"]) / row["sample_id"]
                (root / folder).mkdir(parents=True)
                for filename in ("metadata.json", "jac_64.npy", "binary_model.npy"):
                    shutil.copyfile(ROOT / folder / filename, root / folder / filename)
            with (root / "manifest.csv").open("w", encoding="utf-8", newline="") as manifest:
                writer = csv.DictWriter(manifest, fieldnames=list(selected[0]))
                writer.writeheader()
                writer.writerows(selected)

            records, grid, tank, _ = dataset_records(root)
            stats = fit_normalization(root, records, grid["shape"], tank)
            sample = EITDataset(root, records[:1], grid, stats, tank)[0]
            self.assertEqual(sample["input"].shape, (1, 64, 64, 64))
            self.assertEqual(sample["input"].dtype, torch.float32)
            self.assertEqual(sample["target"].dtype, torch.long)
            expected = np.load(ROOT / records[0]["label"])
            np.testing.assert_array_equal(sample["target"].numpy(), expected)
            self.assertEqual(grid["axes"], "x,y,z")


class ModelTests(unittest.TestCase):
    def test_shape_finite_backward_and_projection(self):
        torch.set_num_threads(2)
        model = ResidualUNet3D(base_channels=3)
        x = torch.zeros((1, 1, 16, 16, 16))
        target = torch.zeros((1, 16, 16, 16), dtype=torch.long)
        target[:, 6:10, 5:9, 7:12] = 1
        logits = model(x)
        self.assertEqual(logits.shape, (1, 2, 16, 16, 16))
        loss = segmentation_loss(logits, target)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_checkpoint_weights_only_roundtrip_and_rng(self):
        seed_everything(123)
        model = ResidualUNet3D(base_channels=2)
        state = random_state()
        reference = torch.rand(4)
        restore_random_state(state)
        torch.testing.assert_close(torch.rand(4), reference)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            save_checkpoint(path, {"format_version": 1, "model_state_dict": model.state_dict(), "rng_state": state})
            restored = load_checkpoint(path)
            other = ResidualUNet3D(base_channels=2)
            other.load_state_dict(restored["model_state_dict"])
            for p, q in zip(model.parameters(), other.parameters()):
                torch.testing.assert_close(p, q, rtol=0, atol=0)


class RunnerModeTests(unittest.TestCase):
    def test_pipeline_cli_smoke_preserves_config_and_uses_isolated_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = json.loads(train.CONFIG.read_text(encoding='utf-8'))
            original.update(data_root='dataset', output_dir='run/training')
            filename = root/'config.json'
            filename.write_text(json.dumps(original))
            with patch('sys.argv', ['train', '--config', str(filename), '--pipeline',
                                    '--smoke', '--device', 'cpu', '--no-animations']), \
                    patch.object(train, 'run_pipeline') as pipeline, \
                    patch.object(train, 'train_model') as direct_train:
                train.main()
                direct_train.assert_not_called()
                effective = json.loads(pipeline.call_args.args[1].read_text())
                self.assertEqual(effective['dataset']['split_counts'], [3, 1, 1])
                self.assertEqual(effective['epochs'], 1)
                self.assertEqual(effective['model']['base_channels'], 2)
                self.assertEqual(effective['device'], 'cpu')
                self.assertEqual(Path(effective['data_root']), root/'dataset_smoke')
                self.assertEqual(Path(effective['output_dir']), root/'run_smoke/training')
                self.assertTrue(pipeline.call_args.kwargs['no_animations'])
            self.assertEqual(json.loads(filename.read_text()), original)

    def test_train_only_requires_prepared_data_without_starting_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            config=dict(data_root='dataset',output_dir='run/training',device='cpu',seed=42)
            filename=root/'config.json'; filename.write_text(json.dumps(config))
            with patch('stage2.train.subprocess.run') as subprocess_run:
                with self.assertRaisesRegex(FileNotFoundError,'fully prepared'):
                    run_pipeline(None,filename,train_only=True)
                subprocess_run.assert_not_called()

    def test_prepare_only_validates_existing_data_without_cuda_or_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            model=root/'dataset/model'; model.mkdir(parents=True)
            # Single-angle vectors use the scalar encoding produced by MATLAB.
            dataset=dict(split_counts=[4000,500,500],protocol_id='H_V0',meas_offsets=[0],meas_angles=[0])
            (model/'config.json').write_text(json.dumps(dict(dataset,seed=42,meas_offsets=0,meas_angles=0)))
            (model/'stage1_config.json').write_text('{}')
            config=dict(data_root='dataset',output_dir='run/training',device='cuda:0',seed=42,dataset=dataset)
            filename=root/'config.json'; filename.write_text(json.dumps(config))
            summary=dict(samples=5000,splits=dict(train=4000,val=500,test=500))
            def validate(command,**kwargs):
                self.assertIn('dataset/inspect_eit_dataset.py',command)
                kwargs['stdout'].write(json.dumps(summary).encode())
            with patch('stage2.train.check_environment',return_value={}) as environment, \
                 patch('stage2.train.subprocess.run',side_effect=validate) as process, \
                 patch('stage2.train.read_progress') as checkpoint:
                run_pipeline(None,filename,prepare_only=True)
                self.assertFalse(environment.call_args.kwargs['training'])
                self.assertFalse(environment.call_args.kwargs['require_matlab'])
                self.assertEqual(process.call_count,1)
                checkpoint.assert_not_called()
            status=json.loads((root/'run/status.json').read_text())
            self.assertEqual(status['phase'],'data_ready')

    def test_existing_protocol_mismatch_blocks_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); model=root/'dataset/model'; model.mkdir(parents=True)
            (model/'config.json').write_text(json.dumps(dict(seed=42,protocol_id='BASELINE')))
            (model/'stage1_config.json').write_text('{}')
            config=dict(data_root='dataset',output_dir='run/training',device='cpu',seed=42,
                        dataset=dict(protocol_id='H_MULTI'))
            filename=root/'config.json'; filename.write_text(json.dumps(config))
            with patch('stage2.train.check_environment',return_value={}), \
                 patch('stage2.train.subprocess.run') as process:
                with self.assertRaisesRegex(ValueError,'protocol_id'):
                    run_pipeline(None,filename,train_only=True)
                process.assert_not_called()


class TrainingSmokeTests(unittest.TestCase):
    def test_train_checkpoint_and_inference_with_h_multi_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root/'dataset', root/'training'
            (data/'model').mkdir(parents=True)
            config = json.loads((Path(__file__).parents[1]/'config_5000_cuda_50epochs.json').read_text())
            generation = dict(config['dataset'], grid_size=[64]*3, radius=.5, height=2,
                              measurement_count=1344)
            (data/'model/config.json').write_text(json.dumps(generation))
            np.save(data/'model/tank_mask.npy',np.ones((64,64,64),dtype=np.uint8))
            rows = []
            for i,split in enumerate(('train','val','test')):
                sid = f'sample_{i+1:06d}'
                folder = data/split/sid
                folder.mkdir(parents=True)
                mask = np.zeros((64,64,64),dtype=np.uint8)
                mask[20+i:28+i,25:33,25:39]=1
                np.save(folder/'binary_model.npy',mask)
                np.save(folder/'jac_64.npy',mask.astype(np.float32)*-.3)
                (folder/'metadata.json').write_text(json.dumps(dict(sample_id=sid,split=split,
                    axes='x,y,z',group_id=f'geometry:{sid}',measurement_count=1344)))
                rows.append(dict(sample_id=sid,split=split))
            with (data/'manifest.csv').open('w',newline='') as handle:
                writer=csv.DictWriter(handle,fieldnames=['sample_id','split'])
                writer.writeheader(); writer.writerows(rows)
            config.update(data_root=str(data),output_dir=str(output),device='cpu',amp=False,
                          batch_size=1,epochs=1,cpu_threads=2,early_stopping_patience=0)
            config['model']['base_channels']=2
            filename = root/'config.json'
            filename.write_text(json.dumps(config))
            with patch('sys.argv',['train','--config',str(filename)]):
                train.main()
            checkpoint=load_checkpoint(output/'best.pt')
            self.assertEqual(checkpoint['grid']['shape'],[64]*3)
            self.assertEqual(checkpoint['normalization']['sample_ids'],['sample_000001'])
            self.assertEqual(checkpoint['epoch'],1)
            predictions=root/'predictions'
            with patch('sys.argv',['evaluate','infer','--checkpoint',str(output/'best.pt'),
                       '--data-root',str(data),'--split','test','--output-dir',str(predictions),
                       '--device','cpu','--cpu-threads','2','--no-plots']):
                evaluate.main()
            mask=np.load(predictions/'sample_000003/prediction_mask.npy')
            self.assertEqual(mask.shape,(64,64,64))
            self.assertTrue(set(np.unique(mask)).issubset({0,1}))
            self.assertTrue((predictions/'summary.json').is_file())


if __name__ == '__main__':
    unittest.main()
