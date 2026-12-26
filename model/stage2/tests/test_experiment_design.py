"""Protocol, size-stratified reports and learning-rate resume regressions."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from dataset.inspect_eit_dataset import (PROTOCOLS, expected_protocol, protocol_settings,
                                         validate_protocol, validate_size_metadata)
from stage2.export_3d import representative_samples, summarize_by_size
from stage2.metrics import segmentation_metrics
from stage2.train import learning_rate_for_epoch
import numpy as np


class ExperimentDesignTests(unittest.TestCase):
    def test_rate_boundaries_and_resuming_at_any_epoch(self):
        config = {'learning_rate': 3e-4, 'learning_rate_schedule': [
            {'start_epoch': epoch, 'learning_rate': rate}
            for epoch, rate in ((1,3e-4),(16,1e-4),(31,3e-5),(41,1e-5))]}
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

    def test_discrete_sizes_for_every_split_and_shape(self):
        config = {'size_policy': 'discrete_scales', 'size_scales': [.7, .84, 1],
                  'object_height_range': [.36, .48], 'circle_radius_range': [.1275, .17],
                  'square_side_range': [.225, .30], 'triangle_side_range': [.285, .38]}
        for split in ('train', 'val', 'test'):
            for kind, parameter, maximum in (('cylinder', 'radius', .17),
                                              ('square', 'side', .30),
                                              ('triangle', 'side', .38)):
                for scale in config['size_scales']:
                    with self.subTest(split=split, kind=kind, scale=scale):
                        meta = {'split': split, 'size_scale': scale,
                                'size_bin': f'scale_{round(100*scale):03d}',
                                'geometry': {'kind': kind, 'height': scale*.48,
                                             parameter: scale*maximum}}
                        families = {}
                        validate_size_metadata(meta, config, families)
                        self.assertEqual(families, {})
                        meta['geometry']['height'] *= .5
                        with self.assertRaises(AssertionError):
                            validate_size_metadata(meta, config, {})
            empty = {'split': split, 'size_scale': 0, 'size_bin': 'empty',
                     'geometry': {'kind': 'empty'}}
            validate_size_metadata(empty, config, {})
            empty['size_scale'] = .7
            with self.assertRaises(AssertionError):
                validate_size_metadata(empty, config, {})

    def test_discrete_sizes_reject_old_scale_and_wrong_bin(self):
        config = {'size_policy': 'discrete_scales', 'size_scales': [.7, .84, 1],
                  'object_height_range': [.36, .48], 'circle_radius_range': [.1275, .17]}
        for split in ('train', 'val', 'test'):
            for scale, size_bin in ((.4, 'scale_040'), (.85, 'scale_085'), (.84, 'large')):
                with self.subTest(split=split, scale=scale, size_bin=size_bin):
                    meta = {'split': split, 'size_scale': scale, 'size_bin': size_bin,
                            'geometry': {'kind': 'cylinder', 'height': scale*.48,
                                         'radius': scale*.17}}
                    with self.assertRaises(AssertionError):
                        validate_size_metadata(meta, config, {})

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


class ProtocolTests(unittest.TestCase):
    def test_counts_order_signs_and_independent_reference(self):
        for name, offsets in PROTOCOLS.items():
            c = dict(n_per_ring=16, **protocol_settings(name))
            rows = expected_protocol(c)
            validate_protocol(rows, c)
            self.assertEqual(len(rows), 864 if name == 'BASELINE' else 448*len(offsets))
            if name == 'BASELINE':
                continue
            for drive in range(32):
                block = [r for r in rows if r['stimulation']==drive+1]
                first = (17 if drive < 16 else 1)+drive % 16
                second = (17 if drive < 16 else 1)+(drive+1) % 16
                for offset in offsets:
                    group = [r for r in block if r['offset']==offset]
                    expected = [(17+j,1+(j+offset)%16) for j in range(16)
                                if first not in (17+j,1+(j+offset)%16)
                                and second not in (17+j,1+(j+offset)%16)]
                    self.assertEqual([(r['measure_plus'],r['measure_minus']) for r in group],expected)
                    self.assertEqual(len(group),14)
                    self.assertTrue(all((r['inject_plus'],r['inject_minus'])==(first,second) for r in group))

    def test_reject_sign_angle_order_and_duplicate_corruption(self):
        c = dict(n_per_ring=16, **protocol_settings())
        for key, value in [('inject_plus',18),('measure_plus',3),('angle_deg',90),('offset',4)]:
            rows = expected_protocol(c)
            rows[0][key] = value
            with self.assertRaises(AssertionError): validate_protocol(rows,c)
        rows = expected_protocol(c)
        rows[1] = rows[0].copy()
        with self.assertRaises(AssertionError): validate_protocol(rows,c)
        with self.assertRaises(ValueError): protocol_settings('H_MULTI',[0,8])
        with self.assertRaises(ValueError): protocol_settings('CUSTOM',[0,0])
        with self.assertRaises(ValueError): protocol_settings('CUSTOM',[-4])
        custom = dict(n_per_ring=16,**protocol_settings('CUSTOM',[0,2]))
        self.assertEqual(len(expected_protocol(custom)),896)
        single = dict(n_per_ring=16,**protocol_settings('H_D90'))
        single.update(meas_offsets=4,meas_angles=90)
        self.assertEqual(len(expected_protocol(single)),448)

    def test_main_config_matches_protocol_and_preserves_training_shape(self):
        filename = Path(__file__).parents[1]/'config_5000_cuda_50epochs.json'
        config = json.loads(filename.read_text(encoding='utf-8'))
        self.assertFalse(Path(config['data_root']).is_absolute())
        self.assertEqual(config['dataset']['split_counts'], [4000, 500, 500])
        self.assertEqual(config['dataset']['size_scales'], [.7, .84, 1.0])
        self.assertEqual(config['model']['in_channels'], 1)
        self.assertEqual(config['input_filename'], 'jac_64.npy')
        generation = dict(n_per_ring=16, **config['dataset'])
        rows = expected_protocol(generation)
        self.assertEqual(len(rows), 1344)
        validate_protocol(rows, generation)


if __name__ == '__main__':
    unittest.main()
