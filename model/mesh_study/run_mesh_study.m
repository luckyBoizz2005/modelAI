function results = run_mesh_study(startup_file, sample_meta_path)
% Khảo sát ảnh hưởng của kích thước lưới FEM (mesh_size) và lưới thích nghi
% (dày ở vật thể, thưa ở nền) lên tín hiệu điện áp 928 kênh STEP5_32 trên 1 mẫu.
%
% Chạy từ thư mục model/:
%   addpath('mesh_study', 'dataset');
%   run_mesh_study();

study_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(study_dir);
addpath(fullfile(project_root, 'dataset'));

if nargin < 1 || isempty(startup_file)
    startup_file = getenv('EIDORS_STARTUP');
    if isempty(startup_file)
        startup_file = 'D:/eidors-v3.12-ng/eidors-v3.12-ng/eidors/startup.m';
    end
end
if nargin < 2 || isempty(sample_meta_path)
    sample_meta_path = fullfile(project_root, 'dataset', 'dataset_eit_STEP5_5000', ...
        'train', 'sample_000001', 'metadata.json');
end

if isempty(which('ng_mk_cyl_models'))
    assert(isfile(startup_file), 'Không tìm thấy EIDORS startup.m: %s', startup_file);
    run(startup_file);
end

% Nạp thông số mẫu thử nghiệm (mặc định sample_000001)
meta = jsondecode(fileread(sample_meta_path));
g = meta.geometry;
assert(strcmp(g.kind, 'cylinder'), 'Ví dụ adaptive solid hiện hỗ trợ vật hình trụ (cylinder).');
cx = g.centre(1); cy = g.centre(2); cz = g.centre(3);
r_obj = g.radius; h_obj = g.height; sigma_obj = g.sigma;
z0 = cz - h_obj / 2;
z1 = cz + h_obj / 2;
analytical_vol = pi * r_obj^2 * h_obj;

% Cấu hình STEP5_32 chuẩn
c = eit_config();
c.protocol_id = 'STEP5_32';
c.ring_z = [0.7, 1.3];
c = eit_config(c);

angles = (0:c.n_per_ring-1)' * 360 / c.n_per_ring;
positions = [angles, repmat(c.ring_z(1), c.n_per_ring, 1); ...
             angles, repmat(c.ring_z(2), c.n_per_ring, 1)];

% Định nghĩa 5 cấu hình lưới khảo sát
cases = {
    struct('name', 'uniform_005',          'mode', 'uniform',  'bg_h', 0.05, 'obj_h', NaN,  'elec_h', c.electrode_mesh_size)
    struct('name', 'uniform_004',          'mode', 'uniform',  'bg_h', 0.04, 'obj_h', NaN,  'elec_h', c.electrode_mesh_size)
    struct('name', 'uniform_003',          'mode', 'uniform',  'bg_h', 0.03, 'obj_h', NaN,  'elec_h', c.electrode_mesh_size)
    struct('name', 'adaptive_bg005_obj002','mode', 'adaptive', 'bg_h', 0.05, 'obj_h', 0.02, 'elec_h', c.electrode_mesh_size)
    struct('name', 'adaptive_bg006_obj002','mode', 'adaptive', 'bg_h', 0.06, 'obj_h', 0.02, 'elec_h', c.electrode_mesh_size)
};

out_dir = fullfile(study_dir, 'results');
if ~isfolder(out_dir), mkdir(out_dir); end

% Định nghĩa khối trụ vật thể cho Netgen adaptive mesh
solid_tpl = @(obj_h) sprintf( ...
    'solid obj = cylinder(%.10f,%.10f,%.10f; %.10f,%.10f,%.10f; %.10f) and plane(0,0,%.10f; 0,0,-1) and plane(0,0,%.10f; 0,0,1) -maxh=%.4f;', ...
    cx, cy, z0, cx, cy, z1, r_obj, z0, z1, obj_h);

results = struct([]);
for i = 1:numel(cases)
    cs = cases{i};
    fprintf('\n=== [%d/%d] Running case: %s (mode=%s, bg_h=%.3f, obj_h=%.3f) ===\n', ...
        i, numel(cases), cs.name, cs.mode, cs.bg_h, cs.obj_h);

    t0 = tic;
    if strcmp(cs.mode, 'uniform')
        fmdl = ng_mk_cyl_models([c.height, c.radius, cs.bg_h], ...
            positions, [c.electrode_radius, 0, cs.elec_h]);
    else
        extra = {'obj', solid_tpl(cs.obj_h)};
        fmdl = ng_mk_cyl_models([c.height, c.radius, cs.bg_h], ...
            positions, [c.electrode_radius, 0, cs.elec_h], extra);
    end
    build_sec = toc(t0);

    centres = zeros(2*c.n_per_ring, 3);
    for e = 1:2*c.n_per_ring
        fmdl.electrode(e).z_contact = c.contact_impedance;
        centres(e, :) = mean(fmdl.nodes(fmdl.electrode(e).nodes, :), 1);
    end
    [~, stim] = eit_config(c, centres);
    fmdl.stimulation = stim;

    % Xác định phần tử thuộc vật thể
    if strcmp(cs.mode, 'adaptive') && isfield(fmdl, 'mat_idx') && numel(fmdl.mat_idx) >= 2
        inside = false(size(fmdl.elems, 1), 1);
        inside(fmdl.mat_idx{2}) = true;
    else
        elem_c = (fmdl.nodes(fmdl.elems(:,1),:) + fmdl.nodes(fmdl.elems(:,2),:) + ...
                  fmdl.nodes(fmdl.elems(:,3),:) + fmdl.nodes(fmdl.elems(:,4),:)) / 4;
        dx = elem_c(:,1) - cx;
        dy = elem_c(:,2) - cy;
        inside = (dx.^2 + dy.^2 <= r_obj^2) & (elem_c(:,3) >= z0) & (elem_c(:,3) <= z1);
    end

    elem_vol = get_elem_volume(fmdl);
    fem_obj_vol = sum(elem_vol(inside));
    vol_err_pct = 100 * (fem_obj_vol - analytical_vol) / analytical_vol;

    % Giải thuận nền đồng nhất (vh) và có vật thể (vi) trên CÙNG lưới
    t1 = tic;
    img_h = mk_image(fmdl, c.sigma_background);
    vh_struct = fwd_solve(img_h);
    img_i = img_h;
    img_i.elem_data(inside) = sigma_obj;
    vi_struct = fwd_solve(img_i);
    solve_sec = toc(t1);

    vh = double(vh_struct.meas(:));
    vi = double(vi_struct.meas(:));
    dV = vi - vh;

    % Lưu kết quả từng case
    writematrix(dV, fullfile(out_dir, [cs.name '_dV.csv']));
    writematrix(vh, fullfile(out_dir, [cs.name '_vh.csv']));
    writematrix(vi, fullfile(out_dir, [cs.name '_vi.csv']));

    rec = struct( ...
        'name', cs.name, ...
        'mode', cs.mode, ...
        'bg_h', cs.bg_h, ...
        'obj_h', cs.obj_h, ...
        'elec_h', cs.elec_h, ...
        'n_nodes', size(fmdl.nodes, 1), ...
        'n_elems', size(fmdl.elems, 1), ...
        'n_obj_elems', sum(inside), ...
        'analytical_vol', analytical_vol, ...
        'fem_obj_vol', fem_obj_vol, ...
        'vol_err_pct', vol_err_pct, ...
        'build_sec', build_sec, ...
        'solve_sec', solve_sec, ...
        'vh_l2', norm(vh), ...
        'dV_l2', norm(dV), ...
        'dV_max_abs', max(abs(dV)) ...
    );
    if isempty(results)
        results = rec;
    else
        results(end+1) = rec; %#ok<AGROW>
    end

    fprintf('  nodes=%d, elems=%d, obj_elems=%d, vol_err=%+.2f%%, build=%.1fs, solve=%.2fs, ||dV||=%.6e\n', ...
        rec.n_nodes, rec.n_elems, rec.n_obj_elems, rec.vol_err_pct, rec.build_sec, rec.solve_sec, rec.dV_l2);
end

payload = struct('sample_id', meta.sample_id, 'geometry', g, 'protocol_id', c.protocol_id, 'cases', results);
fid = fopen(fullfile(out_dir, 'raw_results.json'), 'w');
fprintf(fid, '%s', jsonencode(payload, 'PrettyPrint', true));
fclose(fid);
fprintf('\nSaved all mesh study results to %s\n', out_dir);
end
