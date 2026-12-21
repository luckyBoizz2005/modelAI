"""Protocol, size-stratified reports and learning-rate resume regressions."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from dataset.inspect_eit_dataset import validate_protocol, validate_size_metadata
from stage2.export_3d import representative_samples, summarize_by_size
from stage2.metrics import segmentation_metrics
from stage2.train import learning_rate_for_epoch
import numpy as np


class ExperimentDesignTests(unittest.TestCase):
    def test_rate_boundaries_and_resuming_at_any_epoch(self):
        config = json.loads(Path(__file__).parents[1].joinpath('config_5000_cuda_50epochs.json').read_text())
        expected = [3e-4]*15+[1e-4]*15+[3e-5]*10+[1e-5]*10
        actual = [learning_rate_for_epoch(config, e) for e in range(1, 51)]
        self.assertEqual(actual, expected)
        for restart in (1, 15, 16, 30, 31, 40, 41, 50):
            self.assertEqual([learning_rate_for_epoch(config, e) for e in range(restart, 51)], expected[restart-1:])
        self.assertEqual(learning_rate_for_epoch({'learning_rate': .001}, 20), .001)
        config['learning_rate_schedule'][1]['start_epoch'] = 1
        with self.assertRaises(ValueError):
            learning_rate_for_epoch(config, 1)

    def test_protocol_rejects_drive_electrode_measurement_and_wrong_order(self):
        fields = ('index', 'ring', 'stimulation', 'inject_plus', 'inject_minus', 'measure_plus', 'measure_minus')
        for cross, expected_count in ((False, 416), (True, 864)):
            rows = []
            for ring in range(2):
                for k in range(16):
                    minus, plus = ring*16+k+1, ring*16+(k+1) % 16+1
                    pairs = [(ring*16+a, ring*16+a % 16+1) for a in range(1, 17)]
                    if cross:
                        pairs += [(a, a+16) for a in range(1, 17)]
                    for pair in pairs:
                        if set(pair).isdisjoint({plus, minus}):
                            rows.append(dict(zip(fields, (len(rows)+1, ring+1, ring*16+k+1, plus, minus, *pair))))
            self.assertEqual(len(rows), expected_count)
            config = {'n_per_ring': 16, 'include_inter_ring': cross}
            validate_protocol(rows, config)
            rows[0]['measure_plus'] = rows[0]['inject_plus']
            with self.assertRaises(AssertionError):
                validate_protocol(rows, config)

    def test_size_family_requires_shared_pose_and_distinct_scales(self):
        config = {'large_scale_range': [.75, 1], 'test_scales': [.4, 1],
                  'object_height_range': [.36, .48], 'circle_radius_range': [.1275, .17]}
        family = {}
        meta = {'split': 'test', 'size_scale': .4, 'size_bin': 'scale_040', 'group_id': 'pose1',
                'geometry': {'kind': 'cylinder', 'height': .192, 'radius': .068,
                             'centre': [0, 0, 1.1], 'angle': 0, 'sigma': .5}}
        validate_size_metadata(meta, config, family)
        with self.assertRaises(AssertionError):
            validate_size_metadata(meta, config, family)
        meta.update(size_scale=1, size_bin='scale_100')
        meta['geometry'].update(height=.48, radius=.17, centre=[.1, 0, 1.1])
        with self.assertRaises(AssertionError):
            validate_size_metadata(meta, config, family)

    def test_representatives_cover_sizes_without_best_metric_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [{'split': 'test', 'sample_id': f'sample_{i:06d}', 'shape': 'cylinder', 'size_bin': size}
                    for i, size in enumerate(('scale_040', 'scale_100', 'scale_040'), 1)]
            with (root/'manifest.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
            for row, dice in zip(rows, (.1, .8, 1)):
                folder = root/'predictions'/row['sample_id']
                folder.mkdir(parents=True)
                (folder/'metrics.json').write_text(json.dumps({'dice': dice}))
            self.assertEqual(representative_samples(root, root/'predictions'),
                             [('cylinder', 'sample_000001'), ('cylinder', 'sample_000002')])
        mask = np.ones((2, 2, 2), dtype=np.uint8)
        good = segmentation_metrics(mask, mask)
        bad = segmentation_metrics(mask*0, mask)
        rows = [dict(bad, shape='cylinder', size_bin='scale_040'),
                dict(good, shape='cylinder', size_bin='scale_100')]
        groups = summarize_by_size(rows)
        self.assertEqual([g['dice'] for g in groups], [0, 1])
        self.assertEqual([g['samples'] for g in groups], [1, 1])


if __name__ == '__main__':
    unittest.main()
