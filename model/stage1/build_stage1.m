function build_stage1()
% Shared configuration and NPY writer live in the dataset directory.
project_root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(project_root,'dataset'));
settings = eit_config();
if isempty(which('calc_jacobian'))
    assert(isfile(settings.eidors_startup),'Set c.eidors_startup in eit_config.m.');
    run(settings.eidors_startup);
end
required = {'GREIT3D_distribution','mk_GREIT_model','triangulation'};
for i = 1:numel(required)
    assert(~isempty(which(required{i})),'Missing function: %s',required{i});
end
root = settings.output_root;
model_dir = fullfile(root,'model');
s = load(fullfile(model_dir,'forward_model.mat'));
fmdl = s.fmdl;
vh = s.vh;
c = s.c;
c.output_root = settings.output_root;
names = {'jac_grid_size','jac_correlation_length','jac_prior_std', ...
    'jac_covariance_jitter','jac_lambda','jac_noise_relative', ...
    'jac_noise_floor_fraction','greit_grid_size','greit_downsample', ...
    'greit_target_size','greit_desired_radius','greit_noise_figure','greit_fixed_weight'};
%lay tham so tu eit config
for i = 1:numel(names)
    c.(names{i}) = settings.(names{i});
end
fprintf('Building fixed JAC3D Gaussian-prior reconstruction...\n');
%Tinh ma tran jacobian dua tren mô hình độ dẫn điện đồng nhất
Jfine = calc_jacobian(mk_image(fmdl,c.sigma_background));
%kiem tra kich thuoc
assert(size(Jfine,1)==416 && size(Jfine,2)==size(fmdl.elems,1));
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
%đưa kiến thức tiên nghiệm hệ số tương quan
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
H = chol(A,'lower');
R_jac = (H'\(H\B'))';
assert(all(isfinite(R_jac(:))));
save(fullfile(model_dir,'jac_stage1.mat'),'R_jac','active','jx','jy','jz', ...
    'coords','c','noise_std','stabilizer','-v7.3');
clear Jfine J Gamma d2 A B H scaled_coords C;
fprintf('Building fixed GREIT3D model...\n');
%tạo lưới GREIt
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
%xây ma trận tái tạo
gopt.distr = distr;
gopt.target_size = c.greit_target_size;
gopt.noise_figure = c.greit_noise_figure;
imdl.jacobian_bkgnd.value = c.sigma_background;
imdl = mk_GREIT_model(imdl,c.greit_desired_radius,c.greit_fixed_weight,gopt);
imdl.inv_solve.calc_solution_error = 0;
assert(size(imdl.solve_use_matrix.RM,2)==416);
save(fullfile(model_dir,'greit_stage1.mat'),'imdl','distr','c','-v7.3');
%ánh xạ lưới greit về lưới fem 64x64x64
probe = inv_solve(imdl,vh.meas,vh.meas);
rmdl = probe.fwd_model;
tr = triangulation(double(rmdl.elems),double(rmdl.nodes));
[xx,yy,zz] = ndgrid(s.x,s.y,s.z);
point_to_element = pointLocation(tr,[xx(:),yy(:),zz(:)]);
valid = ~isnan(point_to_element) & s.tank_mask(:);
assert(nnz(valid)>0.9*nnz(s.tank_mask),'GREIT output grid does not cover the tank.');
save(fullfile(model_dir,'greit_output_mapping.mat'),'point_to_element','valid','-v7.3');
t = readtable(fullfile(root,'manifest.csv'),'TextType','string');
for i = 1:height(t)
    folder = fullfile(root,char(t.split(i)),char(t.sample_id(i)));
    m = load(fullfile(folder,'measurements.mat'));
    xj = R_jac*double(m.dV);
    box = zeros(c.jac_grid_size);
    box(active) = xj;
    interp = griddedInterpolant({jx,jy,jz},box,'linear','nearest');
    jac = interp(xx,yy,zz);
    jac(~s.tank_mask) = 0;
    rimg = inv_solve(imdl,vh.meas,vh.meas+double(m.dV));
    data = double(rimg.elem_data(:));
    if numel(data) ~= size(rmdl.elems,1)
        assert(isfield(rmdl,'coarse2fine') && size(rmdl.coarse2fine,2)==numel(data), ...
            'Unsupported GREIT output parametrization.');
        data = rmdl.coarse2fine*data;
    end
    assert(numel(data)==size(rmdl.elems,1));
    greit = zeros(c.grid_size);
    greit(valid) = data(point_to_element(valid));
    assert(all(isfinite(jac(:))) && all(isfinite(greit(:))));
    write_npy_eit(fullfile(folder,'jac_64.npy'),single(jac));
    write_npy_eit(fullfile(folder,'greit_64.npy'),single(greit));
    input = cat(1,reshape(single(jac),[1,c.grid_size]), ...
        reshape(single(greit),[1,c.grid_size]));
    write_npy_eit(fullfile(folder,'input_2ch.npy'),input);
    fprintf('Stage 1: %s/%s\n',char(t.split(i)),char(t.sample_id(i)));
end
fid = fopen(fullfile(model_dir,'stage1_config.json'),'w');
assert(fid>=0);
closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(c));
fprintf('Done. input_2ch.npy shape = [2,64,64,64], channel order = JAC,GREIT.\n');
end
% maping từng phần tử vào từng ô lưới fem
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
%ma trận mô tả từng phần tử thuộc ô lưới nào
C = sparse((1:size(points,1))',col,ones(size(col)),size(points,1),numel(active));
assert(all(full(sum(C,2))==1));
[xx,yy,zz] = ndgrid(x,y,z);
coords = [xx(active),yy(active),zz(active)];
end
