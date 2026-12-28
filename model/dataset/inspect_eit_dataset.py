"""Kiểm tra dataset EIT và xuất ảnh xem trước khi cần.

--preview xuất lát cắt 2D. --preview-3d xuất bề mặt voxel 3D.
--fraction chỉnh ngưỡng hiển thị 3D. Giá trị mặc định 0.4 tương ứng 40%.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

PROTOCOLS = {
    'H_V0': [0], 'H_D90': [4], 'H_D180': [8],
    'H_V0_D90': [0, 4], 'H_V0_D180': [0, 8], 'H_D90_D180': [4, 8],
    'H_MULTI': [0, 4, 8], 'BASELINE': [],
}


def canonical_protocol_value(key, value):
    # MATLAB jsonencode represents a one-element numeric vector as a scalar.
    if key in ('meas_offsets', 'meas_angles') and not isinstance(value, list):
        return [value]
    return value


def protocol_settings(protocol_id='H_MULTI', offsets=None):
    if offsets is not None:
        offsets = canonical_protocol_value('meas_offsets', offsets)
    if protocol_id == 'CUSTOM':
        if offsets is None:
            raise ValueError('CUSTOM requires meas_offsets')
    elif protocol_id in PROTOCOLS:
        expected = PROTOCOLS[protocol_id]
        if offsets is not None and list(offsets) != expected:
            raise ValueError('meas_offsets disagree with protocol_id')
        offsets = expected
    else:
        raise ValueError(f'Unknown protocol_id: {protocol_id}')
    offsets = list(offsets)
    if (any(type(x) is not int or not 0 <= x < 16 for x in offsets)
            or len(set(offsets)) != len(offsets)
            or (not offsets and protocol_id != 'BASELINE')):
        raise ValueError('Offsets must be distinct integers in [0,15]')
    return dict(protocol_id=protocol_id, meas_offsets=offsets,
                meas_angles=[x*22.5 for x in offsets], n_electrodes=32,
                n_rings=2, n_electrodes_per_ring=16, n_stimulations=32,
                n_measurements=864 if protocol_id == 'BASELINE' else 448*len(offsets),
                electrode_order='lower_then_upper', experiment_label_order='upper_then_lower')


def expected_protocol(config):
    n = config['n_per_ring']
    protocol_id = config.get('protocol_id')
    if protocol_id == 'STEP5_32':
        lower, upper = config['channel_order_lower'], config['channel_order_upper']
        channels = list(lower) + list(upper)
        if n != 16 or len(lower) != 16 or len(upper) != 16 or sorted(channels) != list(range(1, 33)):
            raise ValueError('STEP5_32 requires two ordered rings containing channels 1 through 32')
        channel_to_fem = {channel: i + 1 for i, channel in enumerate(channels)}
        rows = []
        for drive in range(1, 33):
            drive_minus = (drive - 1 + 5) % 32 + 1
            excluded = {(drive - 1 - 5) % 32 + 1, drive, drive_minus}
            valid = [m for m in range(1, 33) if m not in excluded]
            for ordinal, m in enumerate(valid, 1):
                mm = (m - 1 + 5) % 32 + 1
                rows.append(dict(index=len(rows) + 1, stimulation=drive, inject_channel_plus=drive,
                                 inject_channel_minus=drive_minus, measure_channel_plus=m,
                                 measure_channel_minus=mm, inject_plus=channel_to_fem[drive],
                                 inject_minus=channel_to_fem[drive_minus],
                                 measure_plus=channel_to_fem[m], measure_minus=channel_to_fem[mm],
                                 measurement_in_stimulation=ordinal))
        if config.get('n_measurements', 928) != len(rows):
            raise ValueError('STEP5_32 requires exactly 928 measurements')
        return rows
    if protocol_id:
        if n != 16:
            raise ValueError('Experiment protocols require 16 electrodes per ring')
        settings = protocol_settings(protocol_id, config.get('meas_offsets'))
        for key, value in settings.items():
            if key in config and canonical_protocol_value(key,config[key]) != value:
                raise ValueError(f'Protocol setting mismatch: {key}')
    rows = []
    modern = protocol_id and protocol_id != 'BASELINE'
    for drive in range(2*n):
        position, k = divmod(drive, n)
        ring = 1-position if modern else position  # zero-based physical ring
        first, second = ring*n+k+1, ring*n+(k+1) % n+1
        plus, minus = (first, second) if modern else (second, first)
        groups = []
        if modern:
            for offset in settings['meas_offsets']:
                groups.append((offset, [(n+j+1, (j+offset) % n+1) for j in range(n)]))
        else:
            pairs = [(ring*n+a, ring*n+a % n+1) for a in range(1, n+1)]
            if config.get('include_inter_ring', False) or protocol_id == 'BASELINE':
                pairs += [(a, a+n) for a in range(1, n+1)]
            groups.append((None, pairs))
        within_drive = 0
        for offset, pairs in groups:
            valid = [p for p in pairs if set(p).isdisjoint((plus, minus))]
            for within_angle, (a, b) in enumerate(valid, 1):
                within_drive += 1
                row = dict(index=len(rows)+1, ring=ring+1, stimulation=drive+1,
                           inject_plus=plus, inject_minus=minus, measure_plus=a, measure_minus=b)
                if modern:
                    row.update(angle_deg=offset*360/n, offset=offset,
                               measurement_in_stimulation=within_drive,
                               measurement_in_angle=within_angle)
                rows.append(row)
    return rows


def ideal_geometry(config, geometry):
    axes = []
    bounds = [(-config['radius'], config['radius']), (-config['radius'], config['radius']), (0, config['height'])]
    for (lo, hi), n in zip(bounds, config['grid_size']):
        e = np.linspace(lo, hi, n + 1)
        axes.append((e[:-1] + e[1:])/2)
    x, y, z = np.meshgrid(*axes, indexing='ij')
    g = geometry
    if g['kind'] == 'empty':
        return np.zeros(tuple(config['grid_size']), dtype=bool)
    dx, dy = x - g['centre'][0], y - g['centre'][1]
    u = np.cos(g['angle'])*dx + np.sin(g['angle'])*dy
    v = -np.sin(g['angle'])*dx + np.cos(g['angle'])*dy
    if g['kind'] == 'cylinder':
        xy = u*u + v*v <= g['radius']**2
    elif g['kind'] == 'square':
        xy = (np.abs(u) <= g['side']/2) & (np.abs(v) <= g['side']/2)
    elif g['kind'] == 'triangle':
        a = np.arange(3)*2*np.pi/3
        vertices = g['side']/np.sqrt(3)*np.stack([np.cos(a), np.sin(a)], axis=1)
        xy = np.ones(x.shape, dtype=bool)
        for i in range(3):
            start, end = vertices[i], vertices[(i+1) % 3]
            cross = (end[0]-start[0])*(v-start[1]) - (end[1]-start[1])*(u-start[0])
            xy &= cross >= -1e-14
    else:
        raise ValueError(f'Unknown shape: {g["kind"]}')
    return xy & (np.abs(z-g['centre'][2]) <= g['height']/2)


def validate_protocol(protocol, config):
    expected = expected_protocol(config)
    assert len(protocol) == len(expected), 'Unexpected number of voltage measurements'
    for row, reference in zip(protocol, expected):
        for key, value in reference.items():
            assert float(row[key]) == value, f'Protocol mismatch at row {reference["index"]}: {key}'


def validate_size_metadata(meta, config, families):
    g, scale = meta['geometry'], meta['size_scale']
    if g['kind'] == 'empty':
        assert scale == 0 and meta['size_bin'] == 'empty'
        return
    if config.get('size_policy') == 'discrete_scales':
        assert meta['split'] in ('train', 'val', 'test')
        assert scale in config['size_scales'], 'Unexpected discrete object size'
        assert meta['size_bin'] == f'scale_{round(100*scale):03d}'
    elif meta['split'] in ('train', 'val'):
        lo, hi = config['large_scale_range']
        assert lo <= scale <= hi and meta['size_bin'] == 'large'
    else:
        assert scale in config['test_scales']
        assert meta['size_bin'] == f'scale_{round(100*scale):03d}'
        pose = [g['kind'], g['centre'], g['angle'], g['sigma']]
        family = families.setdefault(meta['group_id'], {'pose': pose, 'scales': []})
        assert family['pose'] == pose, 'Test size variants must share pose and conductivity'
        assert scale not in family['scales'], 'Duplicate test family scale'
        family['scales'].append(scale)
    assert np.isclose(g['height'], scale*config['object_height_range'][1])
    field, parameter = {'cylinder': ('circle_radius_range', 'radius'),
                        'square': ('square_side_range', 'side'),
                        'triangle': ('triangle_side_range', 'side')}[g['kind']]
    assert np.isclose(g[parameter], scale*config[field][1])


def inspect(root, require_stage1=False, preview=False, *, preview_3d=False, fraction=0.4):
    root = Path(root)
    config = json.loads((root / 'model/config.json').read_text())
    size = tuple(config['grid_size'])
    reference = np.loadtxt(root / 'model/reference_voltage.csv', delimiter=',', ndmin=2)
    count = int(config.get('measurement_count', len(expected_protocol(config))))
    assert reference.shape == (count, 1) and np.isfinite(reference).all()
    reference = reference[:, 0]
    tank = np.load(root / 'model/tank_mask.npy').astype(bool)
    assert tank.shape == size
    with (root / 'model/measurement_protocol.csv').open(newline='') as f:
        protocol = list(csv.DictReader(f))
    validate_protocol(protocol, config)
    assert len(protocol) == count
    n = config['n_per_ring']
    centres = np.loadtxt(root / 'model/electrode_centres_xyz.csv', delimiter=',')
    angles = np.tile(np.arange(n)*2*np.pi/n, 2)
    expected = np.column_stack([config['radius']*np.sin(angles),
                                config['radius']*np.cos(angles),
                                np.repeat(config['ring_z'], n)])
    assert centres.shape == (2*n, 3) and np.max(np.abs(centres-expected)) < 0.03
    with (root / 'manifest.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    seen = set()
    summary = {}
    examples = {}
    size_counts, families = {}, {}
    for r in rows:
        sid = r['sample_id']
        assert sid not in seen, f'Duplicate sample id: {sid}'
        seen.add(sid)
        p = root / r['split'] / sid
        meta = json.loads((p / 'metadata.json').read_text())
        assert meta['sample_id'] == sid and meta['split'] == r['split']
        if 'protocol_id' in config:
            assert meta['measurement_count'] == count
        if config.get('size_policy') in ('large_train_multiscale_test', 'discrete_scales'):
            validate_size_metadata(meta, config, families)
            key = f"{r['split']}/{meta['geometry']['kind']}/{meta['size_bin']}"
            size_counts[key] = size_counts.get(key, 0) + 1
        dv = np.loadtxt(p / f'voltages_{count}.csv', delimiter=',', ndmin=2)
        clean = np.loadtxt(p / f'voltages_clean_{count}.csv', delimiter=',', ndmin=2)
        assert dv.shape == clean.shape == (count, 1)
        dv, clean = dv[:, 0], clean[:, 0]
        mask = np.load(p / 'binary_model.npy')
        ideal = np.load(p / 'ideal_model.npy')
        assert dv.shape == clean.shape == (count,)
        assert np.isfinite(dv).all() and np.isfinite(clean).all()
        assert mask.shape == ideal.shape == size
        assert mask.dtype == ideal.dtype == np.uint8
        assert set(np.unique(mask)).issubset({0, 1})
        assert set(np.unique(ideal)).issubset({0, 1})
        if config['voltage_noise_relative'] == config['voltage_noise_floor_fraction'] == 0:
            assert np.array_equal(dv, clean)
        assert np.array_equal(ideal.astype(bool), ideal_geometry(config, meta['geometry'])), f'XYZ geometry mismatch: {p}'
        assert not np.any(mask[~tank])
        assert int(mask.sum()) == int(r['voxels']) == meta['voxels']
        assert meta['axes'] == 'x,y,z'
        if meta['geometry']['kind'] == 'empty':
            assert not mask.any() and not ideal.any()
            assert np.max(np.abs(clean)) < 1e-9
        else:
            assert int(r['fem_elements']) >= config['min_fem_elements']
            assert mask.sum() >= config['min_voxels']
            assert np.linalg.norm(clean) > 0
            g = meta['geometry']
            assert g['centre'][2] - g['height']/2 >= config['ring_z'][0] + config['ring_margin'] - 1e-12
            assert g['centre'][2] + g['height']/2 <= config['ring_z'][1] - config['ring_margin'] + 1e-12
            examples.setdefault(g['kind'], p)
        files = [p / n for n in ('jac_64.npy', 'greit_64.npy', 'input_2ch.npy')]
        present = [f.is_file() for f in files]
        assert all(present) or not any(present), f'Partial Stage 1 output: {p}'
        if require_stage1:
            assert all(present), f'Missing Stage 1: {p}'
        if all(present):
            if 'stage1_noise_relative_range' in config:
                noise = json.loads((p / 'stage1_noise.json').read_text())
                lo, hi = config['stage1_noise_relative_range']
                assert lo <= noise['relative'] <= hi
                assert noise['seed'] == meta['seed'] + config['stage1_noise_seed_offset']
                assert noise['floor_fraction'] == config['stage1_noise_floor_fraction']
                assert noise['measurement_count'] == count
            j, g, x = [np.load(f) for f in files]
            assert j.shape == g.shape == size
            assert x.shape == (2, *size)
            assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in (j, g, x))
            assert np.array_equal(x[0], j) and np.array_equal(x[1], g)
            assert not np.any(j[~tank]) and not np.any(g[~tank])
            if meta['geometry']['kind'] != 'empty':
                assert np.ptp(j[tank]) > 0 and np.ptp(g[tank]) > 0
        summary[r['split']] = summary.get(r['split'], 0) + 1
    for name, n in zip(config['split_names'], config['split_counts']):
        assert summary.get(name, 0) == n
    if config.get('size_policy') == 'large_train_multiscale_test':
        assert len(families) == 3*config['test_groups_per_shape']
        for family in families.values():
            assert sorted(family['scales']) == sorted(config['test_scales'])
        for kind in ('cylinder', 'square', 'triangle'):
            for scale in config['test_scales']:
                key = f'test/{kind}/scale_{round(100*scale):03d}'
                assert size_counts.get(key, 0) == config['test_groups_per_shape']
    # Dùng chung mẫu đại diện đã chọn trong khi kiểm tra manifest.
    if preview:
        make_preview(root, examples)
    if preview_3d:
        make_preview_3d(root, examples, config, tank, fraction)
    print(json.dumps({'samples': len(rows), 'splits': summary, 'status': 'passed',
                      'stage1_required': require_stage1, 'measurements': count, 'size_counts': size_counts}, indent=2))


def make_preview(root, examples):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 4, figsize=(12, 3*len(examples)), squeeze=False)
    for row, (kind, p) in enumerate(examples.items()):
        mask = np.load(p / 'binary_model.npy')
        ideal = np.load(p / 'ideal_model.npy')
        k = int(np.argmax(mask.sum(axis=(0, 1))))
        arrays = [ideal, mask]
        for n in ('jac_64.npy', 'greit_64.npy'):
            arrays.append(np.load(p / n) if (p / n).exists() else None)
        for col, (a, title) in enumerate(zip(arrays, ('Ideal geometry', 'FEM label', 'JAC', 'GREIT'))):
            if a is None:
                axes[row, col].text(0.5, 0.5, 'Not generated', ha='center', va='center')
                axes[row, col].set_title(title)
                axes[row, col].set_axis_off()
                continue
            options = {'cmap': 'viridis', 'vmin': 0, 'vmax': 1}
            if col >= 2:
                limit = max(float(np.max(np.abs(a[:, :, k]))), 1e-12)
                options = {'cmap': 'RdBu_r', 'vmin': -limit, 'vmax': limit}
            im = axes[row, col].imshow(a[:, :, k].T, origin='lower', **options)
            axes[row, col].set_title(f'{title} (z={k})')
            axes[row, col].set_xlabel('x index')
            axes[row, col].set_ylabel('y index')
            fig.colorbar(im, ax=axes[row, col], fraction=0.046)
        axes[row, 0].set_ylabel(f'{kind}\ny index')
    fig.tight_layout()
    out = root / 'preview.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'Preview: {out}')


def draw_voxel_surface(ax, mask, edges, color, alpha=0.9):
    """Vẽ các mặt voxel lộ ra ngoài để thấy đường bao của vùng được chọn."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    faces = []
    # So sánh mỗi voxel với láng giềng theo cả hai hướng trên từng trục XYZ.
    for axis in range(3):
        other = [d for d in range(3) if d != axis]
        for direction in (-1, 1):
            adjacent = np.roll(mask, -direction, axis=axis)
            boundary = [slice(None)]*3
            boundary[axis] = -1 if direction == 1 else 0
            adjacent[tuple(boundary)] = False
            indices = np.argwhere(mask & ~adjacent)
            for index in indices:
                face = []
                for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    corner = index.copy()
                    corner[axis] += int(direction == 1)
                    corner[other[0]] += u
                    corner[other[1]] += v
                    face.append([edges[d][corner[d]] for d in range(3)])
                faces.append(face)
    if faces:
        ax.add_collection3d(Poly3DCollection(faces, facecolor=color,
                                           edgecolor='none', alpha=alpha))


def make_preview_3d(root, examples, config, tank, fraction):
    """Vẽ cùng một mẫu đại diện ở bốn cột hình học, FEM, JAC và GREIT."""
    if not examples:
        print('Preview 3D skipped: no samples with objects')
        return

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Biên voxel theo tọa độ vật lý để giữ đúng tỷ lệ X, Y và Z.
    radius, height = config['radius'], config['height']
    edges = [np.linspace(a, b, n+1) for (a, b), n in zip(
        [(-radius, radius), (-radius, radius), (0, height)], config['grid_size'])]
    electrodes = np.loadtxt(root/'model/electrode_centres_xyz.csv', delimiter=',')
    fig = plt.figure(figsize=(16, 18))
    report = []
    theta = np.linspace(0, 2*np.pi, 100)
    for row, (kind, folder) in enumerate(examples.items()):
        info = {'shape': kind, 'sample': folder.name, 'thresholds': {}}
        for col, (name, title) in enumerate(zip(
                ['ideal_model.npy', 'binary_model.npy', 'jac_64.npy', 'greit_64.npy'],
                ['Ideal geometry', 'FEM label', 'JAC', 'GREIT'])):
            ax = fig.add_subplot(len(examples), 4, row*4+col+1, projection='3d')
            path = folder / name
            if not path.is_file():
                ax.text2D(0.5, 0.5, 'Not generated', transform=ax.transAxes, ha='center')
                ax.set_title(f'{kind}: {title}')
                ax.set_axis_off()
                continue
            data = np.load(path)
            if col < 2:
                draw_voxel_surface(ax, data.astype(bool), edges, '#e5a928')
            else:
                # Chỉ chọn voxel để vẽ. Ngưỡng = fraction × max(|ảnh|) trong bể.
                threshold = fraction*float(np.max(np.abs(data[tank])))
                if threshold > 0:
                    draw_voxel_surface(ax, (data <= -threshold) & tank, edges, '#2676bd')
                    draw_voxel_surface(ax, (data >= threshold) & tank, edges, '#cb3939', 0.65)
                info['thresholds'][title] = threshold
                title += f'\n|value| >= {threshold:.3g}'
            for z in [0, *config['ring_z'], height]:
                ax.plot(radius*np.cos(theta), radius*np.sin(theta), z,
                        color='gray', alpha=0.35, linewidth=0.7)
            for angle in np.arange(4)*np.pi/2:
                ax.plot([radius*np.cos(angle)]*2, [radius*np.sin(angle)]*2,
                        [0, height], color='gray', alpha=0.25, linewidth=0.6)
            ax.scatter(*electrodes.T, s=5, color='black', alpha=0.45)
            ax.set(xlim=(-radius, radius), ylim=(-radius, radius), zlim=(0, height),
                   xlabel='x', ylabel='y', zlabel='z', title=f'{kind}: {title}')
            ax.set_box_aspect((2*radius, 2*radius, height))
            ax.set_xticks([-radius, 0, radius])
            ax.set_yticks([-radius, 0, radius])
            ax.set_zticks([0, 0.5, 1, 1.5, height])
            ax.tick_params(labelsize=8)
            ax.set_title(f'{kind}: {title}', fontsize=11, pad=12)
            ax.view_init(elev=22, azim=-58)
        report.append(info)
    fig.suptitle('EIT 3D preview — true physical aspect ratio\n'
                 f'Gold: object label | Blue: negative | Red: positive | '
                 f'Reconstruction display threshold: {fraction:.0%} of each volume max |value|',
                 fontsize=12)
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.92,
                        wspace=0.08, hspace=0.22)
    output = root/'preview_3d.png'
    fig.savefig(output, dpi=150, bbox_inches='tight')
    plt.close(fig)
    (root/'preview_3d_settings.json').write_text(json.dumps(
        {'display_fraction': fraction, 'samples': report,
         'note': 'Threshold is for visualization only; source arrays are unchanged.'}, indent=2))
    print(f'Preview 3D: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate an EIT dataset and optionally render previews.')
    parser.add_argument('root', type=Path)
    parser.add_argument('--require-stage1', action='store_true')
    parser.add_argument('--preview', action='store_true', help='render 2D slices')
    parser.add_argument('--preview-3d', action='store_true', help='render 3D voxel surfaces')
    parser.add_argument('--fraction', type=float, default=0.4,
                        help='3D display threshold as a fraction of max absolute JAC/GREIT value (default: 0.4)')
    args = parser.parse_args()
    if not 0 < args.fraction < 1:
        parser.error('--fraction must be between 0 and 1')
    inspect(args.root, args.require_stage1, args.preview,
            preview_3d=args.preview_3d, fraction=args.fraction)
