function [stim, protocol] = eit_protocol(c)
% Unified stimulation and measurement protocol builder for all EIT protocols:
%   - BASELINE (or legacy configs without protocol_id): adjacent intra-ring + optional vertical
%   - STEP5_32: 32-channel step-5 injection/measurement with ring channel mapping (928 rows)
%   - H_V0, H_D90, H_D180, H_V0_D90, H_V0_D180, H_D90_D180, H_MULTI, CUSTOM: inter-ring angles

assert(isfinite(c.current) && c.current > 0, 'Current must be finite and positive.');
n = c.n_per_ring;

if ~isfield(c, 'protocol_id') || strcmp(c.protocol_id, 'BASELINE')
    % Adjacent current injection in each ring, plus optional vertical voltages.
    % Lower ring: 1..N; upper ring: N+1..2N. No voltage uses a drive electrode.
    assert(n >= 4 && n == floor(n));
    cross_ring = isfield(c, 'include_inter_ring') && c.include_inter_ring;
    per_drive = n - 3 + cross_ring * (n - 2);
    stim = repmat(struct('stimulation', 'Amp', 'stim_pattern', [], 'meas_pattern', []), 2 * n, 1);
    rows = zeros(2 * n * per_drive, 7);
    p = 0;
    for ring = 1:2
        offset = n * (ring - 1);
        for k = 1:n
            q = offset + k;
            minus = offset + k;
            plus = offset + mod(k, n) + 1;
            pairs = zeros(0, 2);
            for a = 1:n
                pair = offset + [a, mod(a, n) + 1];
                if ~any(ismember(pair, [plus, minus]))
                    pairs(end + 1, :) = pair; %#ok<AGROW>
                end
            end
            if cross_ring
                for a = 1:n
                    pair = [a, a + n];
                    if ~any(ismember(pair, [plus, minus]))
                        pairs(end + 1, :) = pair; %#ok<AGROW>
                    end
                end
            end
            assert(size(pairs, 1) == per_drive);
            stim(q).stim_pattern = sparse([plus, minus], [1, 1], [c.current, -c.current], 2 * n, 1);
            stim(q).meas_pattern = sparse([(1:per_drive)'; (1:per_drive)'], ...
                [pairs(:, 1); pairs(:, 2)], [ones(per_drive, 1); -ones(per_drive, 1)], per_drive, 2 * n);
            rows(p + (1:per_drive), :) = [(p + (1:per_drive))', repmat([ring, q, plus, minus], per_drive, 1), pairs];
            p = p + per_drive;
        end
    end
    protocol = array2table(rows, 'VariableNames', ...
        {'index', 'ring', 'stimulation', 'inject_plus', 'inject_minus', 'measure_plus', 'measure_minus'});
    return;
end

if strcmp(c.protocol_id, 'STEP5_32')
    % Physical FEM order: 16 lower electrodes then 16 upper electrodes.
    % Channel order lists describe consecutive positions around each ring.
    channels = [c.channel_order_lower(:); c.channel_order_upper(:)];
    assert(numel(channels) == 32 && isequal(sort(channels), (1:32)'));
    channel_to_fem = zeros(32, 1);
    channel_to_fem(channels) = (1:32)';
    stim = repmat(struct('stimulation', 'Amp', 'stim_pattern', [], 'meas_pattern', []), 32, 1);
    rows = zeros(928, 11);
    cursor = 0;
    for drv = 1:32
        drive_minus = mod(drv - 1 + 5, 32) + 1;
        excluded = [mod(drv - 1 - 5, 32) + 1, drv, drive_minus];
        m = (1:32)';
        m(ismember(m, excluded)) = [];
        measure_minus = mod(m - 1 + 5, 32) + 1;
        assert(numel(m) == 29);
        plus_fem = channel_to_fem(drv);
        minus_fem = channel_to_fem(drive_minus);
        a = channel_to_fem(m);
        b = channel_to_fem(measure_minus);
        stim(drv).stim_pattern = sparse([plus_fem; minus_fem], [1; 1], ...
            [c.current; -c.current], 32, 1);
        stim(drv).meas_pattern = sparse([(1:29)'; (1:29)'], [a; b], ...
            [ones(29, 1); -ones(29, 1)], 29, 32);
        indices = cursor + (1:29);
        rows(indices, :) = [indices', repmat(drv, 29, 1), repmat(drv, 29, 1), repmat(drive_minus, 29, 1), ...
            m, measure_minus, repmat(plus_fem, 29, 1), repmat(minus_fem, 29, 1), ...
            a, b, (1:29)'];
        cursor = cursor + 29;
    end
    protocol = array2table(rows, 'VariableNames', {'index', 'stimulation', 'inject_channel_plus', ...
        'inject_channel_minus', 'measure_channel_plus', 'measure_channel_minus', ...
        'inject_plus', 'inject_minus', 'measure_plus', 'measure_minus', 'measurement_in_stimulation'});
    return;
end

% One FEM solve per drive; all angles are rows in the same measurement matrix.
count = (n - 2) * numel(c.meas_offsets);
stim = repmat(struct('stimulation', 'Amp', 'stim_pattern', [], 'meas_pattern', []), 2 * n, 1);
rows = zeros(c.n_measurements, 11);
cursor = 0;
% Upper ring first in experiment order; preserve the original FEM indices.
for ring = [2, 1]
    base = (ring - 1) * n;
    for k = 1:n
        drive = (2 - ring) * n + k;
        plus = base + k;
        minus = base + mod(k, n) + 1;
        pairs = zeros(count, 2);
        row = 0;
        for a = 1:numel(c.meas_offsets)
            offset = c.meas_offsets(a);
            j = (1:n)';
            candidates = [n + j, mod(j - 1 + offset, n) + 1]; % V_upper - V_lower
            candidates(any(ismember(candidates, [plus, minus]), 2), :) = [];
            assert(size(candidates, 1) == n - 2);
            indices = row + (1:n - 2);
            pairs(indices, :) = candidates;
            rows(cursor + indices, :) = [(cursor + indices)', ...
                repmat([ring, drive, plus, minus], n - 2, 1), candidates, ...
                repmat([c.meas_angles(a), offset], n - 2, 1), indices', (1:n - 2)'];
            row = row + n - 2;
        end
        stim(drive).stim_pattern = sparse([plus, minus], [1, 1], [c.current, -c.current], 2 * n, 1);
        stim(drive).meas_pattern = sparse([(1:count)'; (1:count)'], ...
            [pairs(:, 1); pairs(:, 2)], [ones(count, 1); -ones(count, 1)], count, 2 * n);
        cursor = cursor + count;
    end
end
assert(cursor == c.n_measurements);
protocol = array2table(rows, 'VariableNames', {'index', 'ring', 'stimulation', ...
    'inject_plus', 'inject_minus', 'measure_plus', 'measure_minus', 'angle_deg', ...
    'offset', 'measurement_in_stimulation', 'measurement_in_angle'});
end
