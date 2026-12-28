function build_stage1(output_root, reference_root)
% Stage 1: doc dV theo giao thuc dataset va tao anh JAC/GREIT tren luoi XYZ.
%   build_stage1()                  Tinh lai toan tu cho bo trong eit_config.
%   build_stage1(output_root)       Tinh lai cho bo du lieu chi dinh.
%   build_stage1(output_root, reference_root)  Dung toan tu tham chieu da luu.
% reference_root la thu muc chua model/forward_model.mat va cac file Stage 1.

project_root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(project_root, 'dataset'));
settings = eit_config();
if nargin < 1 || isempty(output_root)
    output_root = settings.output_root;
end
use_cached_operators = nargin >= 2 && ~isempty(reference_root);

model_dir = fullfile(output_root, 'model');
s = load(fullfile(model_dir, 'forward_model.mat'));
config = s.c;
config.output_root = output_root;
if isfield(config,'protocol_id')
    [~,expected_stim,expected_protocol] = eit_config(config);
    assert(isequal(s.fmdl.stimulation,expected_stim) && ...
        numel(s.vh.meas)==height(expected_protocol), ...
        'Saved FEM protocol differs from dataset config. Regenerate raw data.');
end
if isempty(which('inv_solve'))
    if ~isfile(config.eidors_startup) && isfile(getenv('EIDORS_STARTUP'))
        config.eidors_startup = getenv('EIDORS_STARTUP');
    end
    assert(isfile(config.eidors_startup), 'Set c.eidors_startup in the dataset configuration.');
    run(config.eidors_startup);
end
fields = reconstruction_settings();
% Honor the dataset's saved experiment settings, including custom overrides.
for i = 1:numel(fields)
    if ~isfield(config,fields{i})
        config.(fields{i}) = settings.(fields{i});
    end
end
if ~use_cached_operators && all(cellfun(@(name) isfile(fullfile(model_dir,name)), ...
        {'jac_stage1.mat','greit_stage1.mat','greit_output_mapping.mat'}))
    reference_root = output_root;
    use_cached_operators = true;
end

% 1. Chon nguon cua toan tu. Ca hai nhanh dung chung vong lap tai tao.
if use_cached_operators
    reference_dir = fullfile(reference_root, 'model');
    [jacobian, greit, mapping] = load_compatible_operators(reference_dir, s, fields);
else
    jacobian = build_jacobian_operator(s, config, model_dir);
    [greit, mapping] = build_greit_operator(s, config, model_dir);
end
assert(size(jacobian.R_jac, 2) == numel(s.vh.meas) && ...
    size(greit.imdl.solve_use_matrix.RM, 2) == numel(s.vh.meas));

% 2. Tai tao tung mau tu dV va ghi ba mang NPY.
reconstruct_samples(output_root, s, config, jacobian, greit, mapping, use_cached_operators);

if use_cached_operators && ~strcmp(reference_dir,model_dir)
    for name = {'jac_stage1.mat', 'greit_stage1.mat', 'greit_output_mapping.mat'}
        copyfile(fullfile(reference_dir, name{1}), fullfile(model_dir, name{1}));
    end
end
% Runner dung file nay de nhan biet Stage 1 da ghi xong.
write_json(fullfile(model_dir, 'stage1_config.json'), config);
fprintf('Stage 1 complete. Output: %s\n', output_root);
end

function names = reconstruction_settings()
names = {'jac_grid_size','jac_correlation_length','jac_prior_std', ...
    'jac_covariance_jitter','jac_lambda','jac_noise_relative', ...
    'jac_noise_floor_fraction','greit_grid_size','greit_downsample', ...
    'greit_target_size','greit_desired_radius','greit_noise_figure','greit_fixed_weight'};
end

function [jacobian, greit, mapping] = load_compatible_operators(reference_dir, s, fields)
% Ma tran tai tao phu thuoc vao luoi FEM, thu tu phep do va dien ap nen.
reference = load(fullfile(reference_dir,'forward_model.mat'));
assert(isequal(s.fmdl.nodes,reference.fmdl.nodes) && ...
    isequal(s.fmdl.elems,reference.fmdl.elems) && ...
    isequal(s.fmdl.stimulation,reference.fmdl.stimulation) && ...
    isequal(s.fmdl.electrode,reference.fmdl.electrode) && ...
    isequal(s.vh.meas,reference.vh.meas) && ...
    isequal(s.x,reference.x) && isequal(s.y,reference.y) && ...
    isequal(s.z,reference.z) && isequal(s.tank_mask,reference.tank_mask), ...
    'Cached Stage 1 requires identical forward model/protocol/grid.');
jacobian = load(fullfile(reference_dir,'jac_stage1.mat'));
greit = load(fullfile(reference_dir,'greit_stage1.mat'));
mapping = load(fullfile(reference_dir,'greit_output_mapping.mat'));
for i = 1:numel(fields)
    name = fields{i};
    assert(isequal(s.c.(name), jacobian.c.(name)) && ...
        isequal(s.c.(name), greit.c.(name)), ...
        'Cached Stage 1 setting mismatch: %s', name);
end
end

function operator = build_jacobian_operator(s, c, model_dir)
fmdl = s.fmdl;
vh = s.vh;
fprintf('Building fixed JAC3D Gaussian-prior reconstruction...\n');
% Jacobian cho biet dien ap thay doi ra sao khi do dan FEM thay doi.
Jfine = calc_jacobian(mk_image(fmdl,c.sigma_background));
% Kiem tra quy uoc dV bang mot nhieu loan do dan nho.
assert(size(Jfine,1)==numel(vh.meas) && size(Jfine,2)==size(fmdl.elems,1));
[~,probe_element] = max(sum(abs(Jfine),1));
probe_img = mk_image(fmdl,c.sigma_background);
perturbation = 1e-3*c.sigma_background;
probe_img.elem_data(probe_element) = probe_img.elem_data(probe_element)+perturbation;
probe_voltage = fwd_solve(probe_img);
prediction = perturbation*Jfine(:,probe_element);
jacobian_fd_error = norm(probe_voltage.meas-vh.meas-prediction)/max(norm(prediction),eps);
fprintf('Jacobian finite-difference relative error: %.4g\n',jacobian_fd_error);
assert(jacobian_fd_error<0.05,'Jacobian/voltage convention mismatch.');
[C,active,jx,jy,jz,coords] = coarse_mapping(s.elem_centres,c);
J = full(Jfine*C);
% Prior Gaussian lien ket do dan giua cac o gan nhau.
scaled_coords = bsxfun(@rdivide,coords,c.jac_correlation_length);
d2 = bsxfun(@plus,sum(scaled_coords.^2,2),sum(scaled_coords.^2,2)') ...
    - 2*(scaled_coords*scaled_coords');
Gamma = c.jac_prior_std^2*exp(-0.5*max(d2,0));
Gamma = Gamma+c.jac_covariance_jitter*eye(size(Gamma));
noise_std = c.jac_noise_relative*abs(vh.meas) + ...
    c.jac_noise_floor_fraction*max(abs(vh.meas));
assert(all(noise_std>0) && c.jac_lambda>0);
B = Gamma*J';
A = J*B + c.jac_lambda^2*diag(noise_std.^2);
A = (A+A')/2;
stabilizer = max(1e-12*trace(A)/size(A,1),eps);
A = A+stabilizer*eye(size(A));
% Giai he tuyen tinh bang Cholesky de tao R_jac.
H = chol(A,'lower');
R_jac = (H'\(H\B'))';
assert(all(isfinite(R_jac(:))));
save(fullfile(model_dir,'jac_stage1.mat'),'R_jac','active','jx','jy','jz', ...
    'coords','c','noise_std','stabilizer','-v7.3');
operator = struct('R_jac', R_jac, 'active', active, 'jx', jx, 'jy', jy, 'jz', jz);
end

function [operator, mapping] = build_greit_operator(s, c, model_dir)
fmdl = s.fmdl;
vh = s.vh;
fprintf('Building fixed GREIT3D model...\n');
% Phan bo muc tieu GREIT tren nhieu lop Z.
vopt.xvec = linspace(-c.radius,c.radius,c.greit_grid_size(1)+1);
vopt.yvec = linspace(-c.radius,c.radius,c.greit_grid_size(2)+1);
vopt.zvec = linspace(0,c.height,c.greit_grid_size(3)+1);
vopt.downsample = c.greit_downsample;
vopt.save_memory = 1;
vopt.cube_voxels = false;
vopt.prune_model = true;
[imdl,distr] = GREIT3D_distribution(fmdl,vopt);
assert(size(distr,1)==3 && size(distr,2)>1);
assert(max(distr(3,:))-min(distr(3,:)) > 0.2,'GREIT targets must span multiple z layers.');
% Tinh bo giai nghich dao cho cac muc tieu.
gopt.distr = distr;
gopt.target_size = c.greit_target_size;
gopt.noise_figure = c.greit_noise_figure;
imdl.jacobian_bkgnd.value = c.sigma_background;
imdl = mk_GREIT_model(imdl,c.greit_desired_radius,c.greit_fixed_weight,gopt);
imdl.inv_solve.calc_solution_error = 0;
assert(size(imdl.solve_use_matrix.RM,2)==numel(vh.meas));
save(fullfile(model_dir,'greit_stage1.mat'),'imdl','distr','c','-v7.3');
% Moi tam voxel XYZ lay gia tri tu phan tu GREIT chua no.
probe = inv_solve(imdl,vh.meas,vh.meas);
rmdl = probe.fwd_model;
tr = triangulation(double(rmdl.elems),double(rmdl.nodes));
[xx,yy,zz] = ndgrid(s.x,s.y,s.z);
point_to_element = pointLocation(tr,[xx(:),yy(:),zz(:)]);
valid = ~isnan(point_to_element) & s.tank_mask(:);
assert(nnz(valid)>0.9*nnz(s.tank_mask),'GREIT output grid does not cover the tank.');
save(fullfile(model_dir,'greit_output_mapping.mat'),'point_to_element','valid','-v7.3');
operator = struct('imdl', imdl);
mapping = struct('point_to_element', point_to_element, 'valid', valid);
end

function reconstruct_samples(root, s, c, jacobian, greit, mapping, use_cached_operators)
samples = readtable(fullfile(root, 'manifest.csv'), 'TextType', 'string', ...
    'ReadVariableNames',true,'Delimiter',',','VariableNamingRule','preserve');
[xx, yy, zz] = ndgrid(s.x, s.y, s.z);
voltage_reference = s.vh.meas;
write_marker = isfield(s.c, 'require_completion_marker') && s.c.require_completion_marker;
output_names = {'jac_64.npy', 'greit_64.npy', 'input_2ch.npy'};
if write_marker
    output_names{end+1} = 'stage1_complete.json';
end
noise_settings = struct('relative_range',[0,0],'floor_fraction',0,'seed_offset',0);
if isfield(c,'stage1_noise_relative_range')
    noise_settings.relative_range = c.stage1_noise_relative_range;
    noise_settings.floor_fraction = c.stage1_noise_floor_fraction;
    noise_settings.seed_offset = c.stage1_noise_seed_offset;
end

% GPU support is limited to the JAC matrix-vector product.
% EIDORS FEM/GREIT and voxel interpolation remain on the CPU.
jac_operator = jacobian.R_jac;
use_gpu = false;
try
    if exist('gpuDeviceCount','file') && gpuDeviceCount("available") > 0
        gpuDevice;
        jac_operator = gpuArray(jac_operator);
        use_gpu = true;
    end
catch err
    fprintf('JAC GPU unavailable (%s); using CPU.\n', err.message);
    jac_operator = jacobian.R_jac;
end
if use_gpu
    fprintf('JAC matrix multiplication: CUDA GPU; FEM/GREIT: CPU.\n');
else
    fprintf('JAC matrix multiplication, FEM and GREIT: CPU.\n');
end

for i = 1:height(samples)
    split = char(samples.split(i));
    sample_id = char(samples.sample_id(i));
    folder = fullfile(root, split, sample_id);
    % Nhánh cached tiếp tục từ mẫu còn thiếu. Nhánh tính lại dựng mọi mẫu.
    if use_cached_operators && all(cellfun(@(name) isfile(fullfile(folder, name)), output_names))
        marker_path = fullfile(folder,'stage1_complete.json');
        if isfile(marker_path)
            marker = jsondecode(fileread(marker_path));
            if isfield(marker,'noise_settings') && ...
                    isequal(marker.noise_settings.relative_range(:),noise_settings.relative_range(:)) && ...
                    marker.noise_settings.floor_fraction==noise_settings.floor_fraction && ...
                    marker.noise_settings.seed_offset==noise_settings.seed_offset
                fprintf('Resume Stage 1: %s/%s\n', split, sample_id);
                continue;
            end
        end
    end

    measurements = load(fullfile(folder, 'measurements.mat'), 'dV');
    dV = double(measurements.dV);
    meta = jsondecode(fileread(fullfile(folder,'metadata.json')));
    % Thêm nhiễu một lần để JAC và GREIT dùng cùng vector điện áp.
    [dV,noise_info] = stage1_noisy_voltage(dV,voltage_reference,noise_settings,meta.seed);
    write_json(fullfile(folder,'stage1_noise.json'),noise_info);

    % JAC: nhan voi R_jac, dien luoi tho, noi suy ve XYZ va xoa ngoai be.
    coarse_volume = zeros(c.jac_grid_size);
    if use_gpu
        try
            jac_values = gather(jac_operator * gpuArray(dV));
        catch err
            fprintf('JAC GPU failed (%s); continuing on CPU.\n', err.message);
            use_gpu = false;
            jac_operator = jacobian.R_jac;
            jac_values = jac_operator * dV;
        end
    else
        jac_values = jac_operator * dV;
    end
    coarse_volume(jacobian.active) = jac_values;
    interpolate = griddedInterpolant({jacobian.jx, jacobian.jy, jacobian.jz}, ...
        coarse_volume, 'linear', 'nearest');
    jac_volume = interpolate(xx, yy, zz);
    jac_volume(~s.tank_mask) = 0;

    % GREIT: giai tu dien ap nen va dien ap mau, roi gan phan tu vao voxel.
    reconstruction = inv_solve(greit.imdl, voltage_reference, voltage_reference + dV);
    element_values = double(reconstruction.elem_data(:));
    greit_mesh = reconstruction.fwd_model;
    if numel(element_values) ~= size(greit_mesh.elems, 1)
        assert(isfield(greit_mesh, 'coarse2fine') && ...
            size(greit_mesh.coarse2fine, 2) == numel(element_values), ...
            'Unsupported GREIT output parametrization.');
        element_values = greit_mesh.coarse2fine * element_values;
    end
    assert(numel(element_values) == size(greit_mesh.elems, 1));
    greit_volume = zeros(c.grid_size);
    greit_volume(mapping.valid) = element_values(mapping.point_to_element(mapping.valid));
    assert(all(isfinite(jac_volume(:))) && all(isfinite(greit_volume(:))));

    % Dau ra hai kenh theo thu tu JAC, GREIT. Stage 2 mac dinh doc JAC.
    write_npy_eit(fullfile(folder, 'jac_64.npy'), single(jac_volume));
    write_npy_eit(fullfile(folder, 'greit_64.npy'), single(greit_volume));
    input = cat(1, reshape(single(jac_volume), [1, c.grid_size]), ...
        reshape(single(greit_volume), [1, c.grid_size]));
    write_npy_eit(fullfile(folder, 'input_2ch.npy'), input);
    if write_marker
        write_json(fullfile(folder, 'stage1_complete.json'), ...
            struct('sample_id', sample_id, 'complete', true,'noise_settings',noise_settings));
    end
    fprintf('Stage 1: %d/%d %s/%s\n', i, height(samples), split, sample_id);
end
end

function [noisy,info] = stage1_noisy_voltage(dV,reference,settings,sample_seed)
% Tạo nhiễu Gaussian theo điện áp nền và seed riêng của mỗi mẫu.
bounds = settings.relative_range(:);
assert(numel(bounds)==2 && all(isfinite(bounds)) && all(bounds>=0) && bounds(2)>=bounds(1));
assert(isfinite(settings.floor_fraction) && settings.floor_fraction>=0);
assert(isequal(size(dV),size(reference)) && all(isfinite(dV(:))) && all(isfinite(reference(:))));
% Khôi phục trạng thái RNG của bên gọi sau khi sinh nhiễu.
previous = rng;
restore = onCleanup(@() rng(previous));
seed = sample_seed+settings.seed_offset;
rng(seed,'twister');
relative = bounds(1)+diff(bounds)*rand;
sigma = relative*abs(reference)+settings.floor_fraction*max(abs(reference));
noisy = dV+sigma.*randn(size(dV));
info = struct('seed',seed,'relative',relative,'floor_fraction',settings.floor_fraction, ...
    'definition','sigma = relative*abs(vh) + floor_fraction*max(abs(vh))', ...
    'input','measurements.mat:dV','measurement_count',numel(dV),'noise_l2',norm(noisy-dV));
end

function write_json(path, data)
fid = fopen(path, 'w');
assert(fid >= 0, 'Cannot write %s', path);
closer = onCleanup(@() fclose(fid));
fprintf(fid, '%s', jsonencode(data));
end

function [C,active,x,y,z,coords] = coarse_mapping(points,c)
sz = c.jac_grid_size;
xe = linspace(-c.radius,c.radius,sz(1)+1);
ye = linspace(-c.radius,c.radius,sz(2)+1);
ze = linspace(0,c.height,sz(3)+1);
x = (xe(1:end-1)+xe(2:end))/2;
y = (ye(1:end-1)+ye(2:end))/2;
z = (ze(1:end-1)+ze(2:end))/2;
ix = min(max(floor((points(:,1)+c.radius)/(2*c.radius)*sz(1))+1,1),sz(1));
iy = min(max(floor((points(:,2)+c.radius)/(2*c.radius)*sz(2))+1,1),sz(2));
iz = min(max(floor(points(:,3)/c.height*sz(3))+1,1),sz(3));
full_id = sub2ind(sz,ix,iy,iz);
[active,~,col] = unique(full_id);
% Moi hang gan mot phan tu FEM vao dung mot o JAC.
C = sparse((1:size(points,1))',col,ones(size(col)),size(points,1),numel(active));
assert(all(full(sum(C,2))==1));
[xx,yy,zz] = ndgrid(x,y,z);
coords = [xx(active),yy(active),zz(active)];
end
