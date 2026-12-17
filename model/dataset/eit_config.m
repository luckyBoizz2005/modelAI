%cau hinh dien cuc luoi
function c = eit_config()
c.eidors_startup = 'D:/App/MATLAB/eidors/eidors-v3.12-ng/eidors/startup.m';
c.output_root = fullfile(fileparts(mfilename('fullpath')), 'dataset_eit_2ring16_5000');
c.seed = 20300000;
c.split_names = {'train', 'val', 'test'};
c.split_counts = [4000, 500, 500];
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
c.object_height_range = [0.20, 0.40];
c.circle_radius_range = [0.07, 0.13];
c.square_side_range = [0.12, 0.22];
c.triangle_side_range = [0.16, 0.28];
c.radial_margin = 0.05;
c.ring_margin = 0.04;
c.empty_probability = 0.10;
c.min_fem_elements = 15;
c.min_voxels = 100;
c.max_attempts = 200;
c.grid_size = [64, 64, 64];
c.voltage_noise_relative = 0.0;
c.voltage_noise_floor_fraction = 0.0;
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
