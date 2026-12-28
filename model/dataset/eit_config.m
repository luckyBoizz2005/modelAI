%cau hinh dien cuc luoi
function [c,stim,protocol,electrode_map] = eit_config(c,centres)
% Configuration and all stimulation/measurement logic live in this file.
% c = eit_config(): defaults; c = eit_config(c): refresh derived settings.
% [c,stim,protocol,map] = eit_config(c,centres): validate FEM order, then build.
if nargin < 1
    c.eidors_startup = getenv('EIDORS_STARTUP'); % Or pass startup.m to generate_5000.
    c.output_root = fullfile(fileparts(mfilename('fullpath')), 'dataset_eit_H_MULTI_5000');
    c.reference_model = []; % New protocol requires new forward/reconstruction operators.
    c.build_stage1 = true;
    c.seed = 20300000;
    c.split_names = {'train', 'val', 'test'};
    c.split_counts = [4000, 500, 500];
    c.include_inter_ring = true;
    c.size_policy = 'discrete_scales';
    c.size_scales = [0.70, 0.84, 1.0]; % Same size choices for train, val and test.
    c.radius = 0.5;
    c.height = 2.0;
    c.ring_z = [0.8, 1.4];
    c.n_per_ring = 16;
    c.electrode_radius = 0.025;
    c.contact_impedance = 0.01;
    c.current = 1e-3;
    c.mesh_size = 0.05;
    c.electrode_mesh_size = 0.015;
    c.sigma_background = 1.0;
    c.sigma_object_range = [0.2, 0.8];
    c.object_height_range = [0.36, 0.48];
    c.circle_radius_range = [0.1275, 0.17];
    c.square_side_range = [0.225, 0.30];
    c.triangle_side_range = [0.285, 0.38];
    c.radial_margin = 0.05;
    c.ring_margin = 0.04;
    c.empty_probability = 0.10;
    c.min_fem_elements = 15;
    c.min_voxels = 100;
    c.max_attempts = 200;
    c.grid_size = [64, 64, 64];
    c.voltage_noise_relative = 0.0;
    c.voltage_noise_floor_fraction = 0.0;
    % Noise is added once to dV in Stage 1, shared by JAC and GREIT.
    c.stage1_noise_relative_range = [0.001, 0.005];
    c.stage1_noise_floor_fraction = 0.0001;
    c.stage1_noise_seed_offset = 3000000;
    c.jac_grid_size = [12, 12, 16];
    c.jac_correlation_length = [0.10, 0.10, 0.15];
    %tham số tiên nghiệm
    c.jac_prior_std = 0.25;
    c.jac_covariance_jitter = 1e-8;
    %tham số điều chỉnh độ ổn đinh
    c.jac_lambda = 5.0;
    c.jac_noise_relative = 0.005;
    c.jac_noise_floor_fraction = 0.0001;
    c.greit_grid_size = [16, 16, 24];
    c.greit_downsample = [3, 0];
    c.greit_target_size = 0.16;
    c.greit_desired_radius = 0.20;
    c.greit_noise_figure = 1.0;
    c.greit_fixed_weight = [];
    c.protocol_id = 'H_MULTI';
end
% Old saved configurations have no protocol_id; preserve their baseline rules.
if isfield(c,'protocol_id')
    c = configure_protocol(c);
end
electrode_map = [];
if nargin >= 2
    electrode_map = validate_electrode_map(centres,c);
end
if nargout >= 2
    [stim,protocol] = eit_protocol(c);
end
end

function c = configure_protocol(c)
% Central protocol settings. FEM indices remain lower 1:N, upper N+1:2N.
% Experiment labels E1:EN refer to the UPPER ring; see electrode_map.csv.
n = c.n_per_ring;
assert(n==16, 'These experiment protocols require 16 electrodes per ring.');
c.protocol_id = char(c.protocol_id);
if strcmp(c.protocol_id,'STEP5_32')
    if ~isfield(c,'channel_order_lower') || isempty(c.channel_order_lower)
        c.channel_order_lower = [1,4,5,8,9,12,13,16,17,20,21,24,25,28,29,32];
    end
    if ~isfield(c,'channel_order_upper') || isempty(c.channel_order_upper)
        c.channel_order_upper = [2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31];
    end
    channels = [c.channel_order_lower(:); c.channel_order_upper(:)];
    assert(numel(channels)==32 && isequal(sort(channels),(1:32)'), ...
        'Channel orders must be a permutation of 1:32.');
    c.meas_offsets = []; c.meas_angles = [];
    c.n_electrodes = 32; c.n_rings = 2; c.n_electrodes_per_ring = 16;
    c.n_stimulations = 32; c.n_measurements = 928;
    c.electrode_order = 'lower_then_upper';
    c.experiment_label_order = 'channel_order_by_ring';
    return;
end
switch c.protocol_id
    case 'H_V0', offsets = 0;
    case 'H_D90', offsets = 4;
    case 'H_D180', offsets = 8;
    case 'H_V0_D90', offsets = [0,4];
    case 'H_V0_D180', offsets = [0,8];
    case 'H_D90_D180', offsets = [4,8];
    case 'H_MULTI', offsets = [0,4,8];
    case 'BASELINE', offsets = [];
    case 'CUSTOM', offsets = c.meas_offsets;
    otherwise, error('Unknown protocol_id: %s',c.protocol_id);
end
offsets = reshape(offsets,1,[]);
assert(all(isfinite(offsets)) && all(offsets==floor(offsets)) && ...
    all(offsets>=0 & offsets<n) && numel(unique(offsets))==numel(offsets), 'eit:InvalidOffsets', ...
    'meas_offsets must be unique integer offsets in [0,15].');
assert(strcmp(c.protocol_id,'BASELINE') || ~isempty(offsets));
c.meas_offsets = offsets;
c.meas_angles = offsets*360/n;
c.n_electrodes = 2*n;
c.n_rings = 2;
c.n_electrodes_per_ring = n;
c.n_stimulations = 2*n;
c.electrode_order = 'lower_then_upper';
c.experiment_label_order = 'upper_then_lower';
if strcmp(c.protocol_id,'BASELINE')
    c.include_inter_ring = true;
    c.n_measurements = 2*n*((n-3)+(n-2));
else
    c.n_measurements = 2*n*(n-2)*numel(offsets);
end
end

function t = validate_electrode_map(centres,c)
% Validate actual FEM electrode order and record the user's logical labels.
n = c.n_per_ring;
assert(numel(c.ring_z)==2 && c.ring_z(1)<c.ring_z(2));
angles = repmat((0:n-1)'*2*pi/n,2,1);
expected = [c.radius*sin(angles),c.radius*cos(angles), ...
    [repmat(c.ring_z(1),n,1);repmat(c.ring_z(2),n,1)]];
assert(isequal(size(centres),[2*n,3]) && all(isfinite(centres(:))));
assert(max(abs(centres(:)-expected(:)))<0.03, ...
    'FEM electrode coordinates/order differ from lower-then-upper angular order.');
if isfield(c,'protocol_id') && strcmp(c.protocol_id,'STEP5_32')
    experiment_channels = [c.channel_order_lower(:);c.channel_order_upper(:)];
else
    experiment_channels = [(n+1:2*n)';(1:n)'];
end
t = table((1:2*n)',experiment_channels, ...
    [repmat("lower",n,1);repmat("upper",n,1)],angles*180/pi, ...
    centres(:,1),centres(:,2),centres(:,3), ...
    'VariableNames',{'fem_index','experiment_electrode','ring','angle_deg','x','y','z'});
end
