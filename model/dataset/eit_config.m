%cau hinh dien cuc luoi
function c = eit_config()
c.eidors_startup = 'D:/App/MATLAB/eidors/eidors-v3.12-ng/eidors/startup.m';
c.output_root = fullfile(fileparts(mfilename('fullpath')), 'dataset_eit_2ring16_interring_15000');
c.reference_model = []; % New protocol requires new forward/reconstruction operators.
c.build_stage1 = true;
c.seed = 20300000;
c.split_names = {'train', 'val', 'test'};
c.split_counts = [12000, 1500, 1500];
c.include_inter_ring = true;
c.size_policy = 'large_train_multiscale_test';
c.large_scale_range = [0.75, 1.0];
c.test_scales = [0.40, 0.55, 0.70, 0.85, 1.0];
c.test_groups_per_shape = 90; % 3 shapes * 90 poses * 5 scales + 150 empty.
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
end
