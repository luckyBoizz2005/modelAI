function apply_stage1_cached(output_root,reference_root)
% Apply fixed JAC/GREIT operators only to an identical FEM/protocol/grid.
project_root = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(project_root,'dataset'));
if nargin < 1
    output_root = fullfile(project_root,'dataset','dataset_eit_2ring16_5000');
end
if nargin < 2
    reference_root = fullfile(project_root,'dataset','reference_fem');
end
settings = eit_config();
if isempty(which('inv_solve'))
    run(settings.eidors_startup);
end
target_dir = fullfile(output_root,'model');
reference_dir = fullfile(reference_root,'model');
s = load(fullfile(target_dir,'forward_model.mat'));
completion_marker = isfield(s.c,'require_completion_marker') && s.c.require_completion_marker;
reference = load(fullfile(reference_dir,'forward_model.mat'));
assert(isequal(s.fmdl.nodes,reference.fmdl.nodes) && ...
    isequal(s.fmdl.elems,reference.fmdl.elems) && ...
    isequal(s.fmdl.stimulation,reference.fmdl.stimulation) && ...
    isequal(s.fmdl.electrode,reference.fmdl.electrode) && ...
    isequal(s.vh.meas,reference.vh.meas) && ...
    isequal(s.x,reference.x) && isequal(s.y,reference.y) && ...
    isequal(s.z,reference.z) && isequal(s.tank_mask,reference.tank_mask), ...
    'Cached Stage 1 requires identical forward model/protocol/grid.');
clear reference;
j = load(fullfile(reference_dir,'jac_stage1.mat'));
g = load(fullfile(reference_dir,'greit_stage1.mat'));
mapping = load(fullfile(reference_dir,'greit_output_mapping.mat'));
fields = {'jac_grid_size','jac_correlation_length','jac_prior_std', ...
    'jac_covariance_jitter','jac_lambda','jac_noise_relative', ...
    'jac_noise_floor_fraction','greit_grid_size','greit_downsample', ...
    'greit_target_size','greit_desired_radius','greit_noise_figure','greit_fixed_weight'};
for k = 1:numel(fields)
    assert(isequal(s.c.(fields{k}),j.c.(fields{k})) && ...
        isequal(s.c.(fields{k}),g.c.(fields{k})), ...
        'Cached Stage 1 setting mismatch: %s',fields{k});
end
assert(size(j.R_jac,2)==416 && size(g.imdl.solve_use_matrix.RM,2)==416);
[xx,yy,zz] = ndgrid(s.x,s.y,s.z);
t = readtable(fullfile(output_root,'manifest.csv'),'TextType','string');
for i = 1:height(t)
    folder = fullfile(output_root,char(t.split(i)),char(t.sample_id(i)));
    names = {'jac_64.npy','greit_64.npy','input_2ch.npy'};
    if completion_marker
        names{end+1} = 'stage1_complete.json';
    end
    if all(cellfun(@(name) isfile(fullfile(folder,name)),names))
        fprintf('Resume Stage 1: %s/%s\n',char(t.split(i)),char(t.sample_id(i)));
        continue;
    end
    m = load(fullfile(folder,'measurements.mat'));
    xj = j.R_jac*double(m.dV);
    box = zeros(j.c.jac_grid_size);
    box(j.active) = xj;
    interp = griddedInterpolant({j.jx,j.jy,j.jz},box,'linear','nearest');
    jac = interp(xx,yy,zz);
    jac(~s.tank_mask) = 0;
    rimg = inv_solve(g.imdl,s.vh.meas,s.vh.meas+double(m.dV));
    data = double(rimg.elem_data(:));
    rmdl = rimg.fwd_model;
    if numel(data) ~= size(rmdl.elems,1)
        assert(isfield(rmdl,'coarse2fine') && size(rmdl.coarse2fine,2)==numel(data));
        data = rmdl.coarse2fine*data;
    end
    greit = zeros(s.c.grid_size);
    greit(mapping.valid) = data(mapping.point_to_element(mapping.valid));
    assert(all(isfinite(jac(:))) && all(isfinite(greit(:))));
    write_npy_eit(fullfile(folder,'jac_64.npy'),single(jac));
    write_npy_eit(fullfile(folder,'greit_64.npy'),single(greit));
    input = cat(1,reshape(single(jac),[1,s.c.grid_size]), ...
        reshape(single(greit),[1,s.c.grid_size]));
    write_npy_eit(fullfile(folder,'input_2ch.npy'),input);
    if completion_marker
        marker_path = fullfile(folder,'stage1_complete.json');
        marker_file = fopen(marker_path,'w');
        assert(marker_file>=0,'Cannot write %s',marker_path);
        fprintf(marker_file,'%s',jsonencode(struct('sample_id',char(t.sample_id(i)),'complete',true)));
        fclose(marker_file);
    end
    fprintf('Stage 1 cached: %d/%d %s/%s\n',i,height(t),char(t.split(i)),char(t.sample_id(i)));
end
for name = {'jac_stage1.mat','greit_stage1.mat','greit_output_mapping.mat'}
    copyfile(fullfile(reference_dir,name{1}),fullfile(target_dir,name{1}));
end
fid = fopen(fullfile(target_dir,'stage1_config.json'),'w');
assert(fid>=0); closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(s.c));
fprintf('Cached Stage 1 complete for %d samples.\n',height(t));
end
