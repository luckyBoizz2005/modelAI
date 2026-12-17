function generate_5000(eidors_startup_file, c)
% Mac dinh: tao 5000 mau FEM va anh JAC/GREIT.
% Sua eit_config.m de doi mac dinh, hoac truyen struct c cho mot lan chay.
% c.reference_model = [] tao FEM moi va chi ghi du lieu tho.

dataset_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(dataset_dir);
addpath(dataset_dir, fullfile(project_root, 'stage1'));

% 1. Doc cau hinh. Seed, split_counts va output_root nam trong eit_config.m.
if nargin < 2
    c = eit_config();
end
if nargin >= 1 && ~isempty(eidors_startup_file)
    c.eidors_startup = eidors_startup_file;
end
if ~isfield(c, 'reference_model')
    c.reference_model = fullfile(dataset_dir, 'reference_fem', 'model', 'forward_model.mat');
end
if ~isfield(c, 'resume_generation')
    c.resume_generation = true;
end
if ~isfield(c, 'require_completion_marker')
    c.require_completion_marker = true;
end

% 2. Nap EIDORS va gioi han cache trong luc chay.
if isempty(which('ng_mk_cyl_models'))
    assert(isfile(c.eidors_startup), 'Set c.eidors_startup in eit_config.m.');
    run(c.eidors_startup);
end
previous_cache_size = eidors_cache('cache_size');
restore_cache_size = onCleanup(@() eidors_cache('cache_size', previous_cache_size));
eidors_cache('cache_size', 128 * 1024^2);

% 3. Sinh dien ap, nhan FEM va manifest.
generate_raw_dataset(c);

% 4. Stage 1 chi dung toan tu da tinh khi co FEM tham chieu tuong thich.
if isempty(c.reference_model)
    fprintf('Raw data only. Run build_stage1 to create new reconstruction operators.\n');
else
    reference_root = fileparts(fileparts(c.reference_model));
    build_stage1(c.output_root, reference_root);
end
end

function generate_raw_dataset(c)
resume = isfield(c,'resume_generation') && c.resume_generation;
completion_marker = isfield(c,'require_completion_marker') && c.require_completion_marker;
assert(~isfolder(c.output_root) || resume, 'Output already exists. Choose a NEW output_root.');
% Kiem tra cau hinh truoc khi tiep tuc mot dataset cu.
if isfolder(c.output_root)
    saved = jsondecode(fileread(fullfile(c.output_root,'model','config.json')));
    fields = {'seed','split_counts','radius','height','ring_z','grid_size', ...
        'sigma_background','sigma_object_range','object_height_range', ...
        'circle_radius_range','square_side_range','triangle_side_range', ...
        'radial_margin','ring_margin','empty_probability','min_fem_elements', ...
        'min_voxels','max_attempts','voltage_noise_relative','voltage_noise_floor_fraction', ...
        'n_per_ring','electrode_radius','contact_impedance','current', ...
        'mesh_size','electrode_mesh_size'};
    for k = 1:numel(fields)
        name = fields{k};
        assert(isequal(double(saved.(name)(:)),double(c.(name)(:))), ...
            'Cannot resume with changed setting: %s',name);
    end
    assert(isequal(string(saved.split_names(:)),string(c.split_names(:))), ...
        'Cannot resume with changed split names.');
end
assert(numel(c.split_names) == numel(c.split_counts));
assert(all(c.split_counts >= 1));
assert(c.object_height_range(2) < diff(c.ring_z) - 2*c.ring_margin);
rng(c.seed, 'twister');
mkdir(c.output_root);
model_dir = fullfile(c.output_root, 'model');
mkdir(model_dir);
% Tai su dung FEM tham chieu hoac tao luoi FEM moi.
if ~isempty(c.reference_model)
    base = load(c.reference_model);
    fields = {'radius','height','ring_z','grid_size','sigma_background', ...
        'n_per_ring','electrode_radius','contact_impedance','current', ...
        'mesh_size','electrode_mesh_size'};
    for k = 1:numel(fields)
        name = fields{k};
        assert(isequal(base.c.(name),c.(name)), ...
            'Reference FEM model differs in %s',name);
    end
    fmdl = base.fmdl; vh = base.vh;
    elem_centres = base.elem_centres;
    x = base.x; y = base.y; z = base.z;
    voxel_element = base.voxel_element; tank_mask = base.tank_mask;
    protocol = base.protocol;
    centres = zeros(32,3);
    for e = 1:32
        centres(e,:) = mean(fmdl.nodes(fmdl.electrode(e).nodes,:),1);
    end
    [xx,yy,zz] = ndgrid(x,y,z);
    points = [xx(:),yy(:),zz(:)];
    fprintf('Reusing identical fixed FEM mesh and voxel mapping: %s\n',c.reference_model);
    clear base;
else
    angles = (0:c.n_per_ring-1)' * 360/c.n_per_ring;
    positions = [angles, repmat(c.ring_z(1), c.n_per_ring, 1); ...
                 angles, repmat(c.ring_z(2), c.n_per_ring, 1)];
    fprintf('Building fixed 3D FEM mesh...\n');
    fmdl = ng_mk_cyl_models([c.height, c.radius, c.mesh_size], ...
        positions, [c.electrode_radius, 0, c.electrode_mesh_size]);
    assert(size(fmdl.elems, 2) == 4, 'Expected a tetrahedral 3D mesh.');
    assert(numel(fmdl.electrode) == 32, 'Expected 32 electrodes.');
    centres = zeros(32, 3);
    for e = 1:32
        fmdl.electrode(e).z_contact = c.contact_impedance;
        centres(e,:) = mean(fmdl.nodes(fmdl.electrode(e).nodes,:), 1);
    end
    expected_z = [repmat(c.ring_z(1),16,1); repmat(c.ring_z(2),16,1)];
    assert(max(abs(centres(:,3)-expected_z)) < 0.03, 'Electrode ring ordering mismatch.');
    [stim, protocol] = make_protocol(c);
    fmdl.stimulation = stim;
    if isfield(fmdl, 'meas_select')
        fmdl = rmfield(fmdl, 'meas_select');
    end
    fmdl.solve = @fwd_solve_1st_order;
    fmdl.system_mat = @system_mat_1st_order;
    %tạo ma trận jacocbian bằng phương pháp liên hợp
    fmdl.jacobian = @jacobian_adjoint;
    fmdl = mdl_normalize(fmdl, 0);
    img_ref = mk_image(fmdl, c.sigma_background);
    %giai dien ap nen
    vh = fwd_solve(img_ref);
    assert(numel(vh.meas) == 416, 'Expected 416 voltage measurements.');
    assert(all(isfinite(vh.meas)));
    elem_centres = zeros(size(fmdl.elems,1), 3);
    for k = 1:4
        elem_centres = elem_centres + fmdl.nodes(fmdl.elems(:,k),:)/4;
    end
    xe = linspace(-c.radius,c.radius,c.grid_size(1)+1);
    ye = linspace(-c.radius,c.radius,c.grid_size(2)+1);
    ze = linspace(0,c.height,c.grid_size(3)+1);
    x = (xe(1:end-1)+xe(2:end))/2;
    y = (ye(1:end-1)+ye(2:end))/2;
    z = (ze(1:end-1)+ze(2:end))/2;
    [xx,yy,zz] = ndgrid(x,y,z);
    points = [xx(:),yy(:),zz(:)];
    fprintf('Mapping output voxels to FEM elements...\n');
    %anh xa voxel sang fem(xac dinh tam tung voxel thuoc phan tu fem nao)
    tr = triangulation(double(fmdl.elems),double(fmdl.nodes));
    voxel_element = pointLocation(tr,points);
    tank_mask = reshape(~isnan(voxel_element),c.grid_size);
end
img_ref = mk_image(fmdl,c.sigma_background);
save(fullfile(model_dir,'forward_model.mat'),'fmdl','vh','c', ...
    'elem_centres','x','y','z','voxel_element','tank_mask','protocol','-v7.3');
writematrix(vh.meas,fullfile(model_dir,'reference_voltage.csv'));
writetable(protocol,fullfile(model_dir,'measurement_protocol.csv'));
writematrix(centres,fullfile(model_dir,'electrode_centres_xyz.csv'));
write_npy_eit(fullfile(model_dir,'tank_mask.npy'),uint8(tank_mask));
write_json(fullfile(model_dir,'config.json'),c);
save(fullfile(model_dir,'grid.mat'),'x','y','z','-v7');
% Giai dien ap, ghi nhan va cap nhat manifest theo tung mau.
manifest = cell(sum(c.split_counts),6);
row = 0;
for s = 1:numel(c.split_names)
    split = c.split_names{s};
    mkdir(fullfile(c.output_root,split));
    for n = 1:c.split_counts(s)
        row = row + 1;
        sample_seed = c.seed + row;
        rng(sample_seed,'twister');
        sample_id = sprintf('sample_%06d',row);
        folder = fullfile(c.output_root,split,sample_id);
        files = {'metadata.json','measurements.mat','binary_model.npy', ...
            'ideal_model.npy','voltages_416.csv','voltages_clean_416.csv'};
        if completion_marker
            files{end+1} = 'raw_complete.json';
        end
        if resume && all(cellfun(@(name) isfile(fullfile(folder,name)),files))
            meta = jsondecode(fileread(fullfile(folder,'metadata.json')));
            assert(meta.seed==sample_seed && strcmp(meta.sample_id,sample_id) && ...
                strcmp(meta.split,split),'Resume metadata mismatch: %s',folder);
            manifest(row,:) = {split,sample_id,meta.geometry.kind,meta.fem_elements,meta.voxels,sample_seed};
            fprintf('Resume raw: %s/%s\n',split,sample_id);
            continue;
        end
        shape_id = 1 + mod(n-1,3);
        if rand < c.empty_probability
            shape_id = 0;
        end
        [g,inside,mask,ideal] = draw_valid_object(shape_id,c,elem_centres, ...
            points,voxel_element);
        img = img_ref;
        img.elem_data(inside) = g.sigma;
        %giai dien ap khi co vat the
        vi_clean = fwd_solve(img);
        dV_clean = vi_clean.meas - vh.meas;
        %them nhieu dien ap
        noise_std = c.voltage_noise_relative*abs(vh.meas) + ...
            c.voltage_noise_floor_fraction*max(abs(vh.meas));
        dV = dV_clean + noise_std.*randn(size(dV_clean));
        vi = vh.meas + dV;
        assert(numel(dV)==416 && all(isfinite(dV)));
        mkdir(folder);
        writematrix(dV,fullfile(folder,'voltages_416.csv'));
        writematrix(dV_clean,fullfile(folder,'voltages_clean_416.csv'));
        write_npy_eit(fullfile(folder,'binary_model.npy'),uint8(mask));
        write_npy_eit(fullfile(folder,'ideal_model.npy'),uint8(ideal));
        meta = struct('sample_id',sample_id,'split',split,'seed',sample_seed, ...
            'geometry',g,'fem_elements',nnz(inside),'voxels',nnz(mask), ...
            'axes','x,y,z','voltage_definition','vi_minus_vh_raw_volts', ...
            'label_definition','FEM piecewise-constant object sampled at voxel centres', ...
            'noise_std',noise_std,'mesh_shared_with_reconstruction',true);
        write_json(fullfile(folder,'metadata.json'),meta);
        save(fullfile(folder,'measurements.mat'),'dV','dV_clean','vi','-v7');
        if completion_marker
            write_json(fullfile(folder,'raw_complete.json'), ...
                struct('sample_id',sample_id,'seed',sample_seed,'complete',true));
        end
        manifest(row,:) = {split,sample_id,g.kind,nnz(inside),nnz(mask),sample_seed};
        fprintf('%s/%s: %-10s FEM=%d voxels=%d\n',split,sample_id, ...
            g.kind,nnz(inside),nnz(mask));
    end
end
t = cell2table(manifest,'VariableNames', ...
    {'split','sample_id','shape','fem_elements','voxels','seed'});
writetable(t,fullfile(c.output_root,'manifest.csv'));
fprintf('Raw dataset complete: %s\n',c.output_root);
end
% xacs dinh cacj bom dong va do dien ap
function [stim,t] = make_protocol(c)
base = mk_stim_patterns(16,1,'{ad}','{ad}', ...
    {'no_meas_current','no_rotate_meas','do_redundant'},c.current);
assert(numel(base)==16);
stim = repmat(base(1),32,1);
rows = zeros(416,7);
p = 0;
for r = 1:2
    offset = 16*(r-1);
    ids = offset+(1:16);
    for k = 1:16
        q = k+offset;
        assert(size(base(k).meas_pattern,1)==13);
        stim(q) = base(k);
        stim(q).stim_pattern = sparse(32,1);
        stim(q).stim_pattern(ids) = base(k).stim_pattern;
        stim(q).meas_pattern = sparse(13,32);
        stim(q).meas_pattern(:,ids) = base(k).meas_pattern;
        ia = find(stim(q).stim_pattern>0);
        ib = find(stim(q).stim_pattern<0);
        for j = 1:13
            ma = find(stim(q).meas_pattern(j,:)>0);
            mb = find(stim(q).meas_pattern(j,:)<0);
            assert(numel(ia)==1 && numel(ib)==1 && numel(ma)==1 && numel(mb)==1);
            assert(~ismember(ma,[ia,ib]) && ~ismember(mb,[ia,ib]));
            p = p+1;
            rows(p,:) = [p,r,q,ia,ib,ma,mb];
        end
    end
end
assert(p==416);
t = array2table(rows,'VariableNames', ...
    {'index','ring','stimulation','inject_plus','inject_minus','measure_plus','measure_minus'});
end
% sinh hinh dang
function [g,inside,mask,ideal] = draw_valid_object(shape_id,c,centres,points,voxel_element)
valid = ~isnan(voxel_element);
for attempt = 1:c.max_attempts
    g = struct('kind','empty','centre',[0,0,mean(c.ring_z)], ...
        'height',0,'radius',0,'side',0,'angle',0,'sigma',c.sigma_background);
    if shape_id > 0
        kinds = {'cylinder','square','triangle'};
        g.kind = kinds{shape_id};
        g.height = uniform(c.object_height_range);
        g.sigma = uniform(c.sigma_object_range);
        g.angle = 2*pi*rand;
        switch shape_id
            case 1
                g.radius = uniform(c.circle_radius_range);
                bound = g.radius;
            case 2
                g.side = uniform(c.square_side_range);
                bound = g.side/sqrt(2);
            case 3
                g.side = uniform(c.triangle_side_range);
                bound = g.side/sqrt(3);
        end
        max_r = c.radius-c.radial_margin-bound;
        assert(max_r>0);
        %gioi han vat the nam trong 2 khoang dien cuc
        r = max_r*sqrt(rand);
        phi = 2*pi*rand;
        zmin = c.ring_z(1)+c.ring_margin+g.height/2;
        zmax = c.ring_z(2)-c.ring_margin-g.height/2;
        assert(zmin<zmax);
        g.centre = [r*cos(phi),r*sin(phi),uniform([zmin,zmax])];
    end
    %tao ground truth
    inside = contains_object(centres,g);
    m = false(size(points,1),1);
    m(valid) = inside(voxel_element(valid));
    mask = reshape(m,c.grid_size);
    ideal = reshape(contains_object(points,g),c.grid_size);
    if shape_id==0 || (nnz(inside)>=c.min_fem_elements && nnz(mask)>=c.min_voxels)
        return;
    end
end
error('Could not place a resolved object. Refine mesh or increase object size.');
end
%xac dinh hinh dang vat the
function inside = contains_object(p,g)
if strcmp(g.kind,'empty')
    inside = false(size(p,1),1);
    return;
end
dx = p(:,1)-g.centre(1);
dy = p(:,2)-g.centre(2);
u = cos(g.angle)*dx + sin(g.angle)*dy;
v = -sin(g.angle)*dx + cos(g.angle)*dy;
in_z = abs(p(:,3)-g.centre(3)) <= g.height/2;
switch g.kind
    case 'cylinder'
        in_xy = u.^2+v.^2 <= g.radius^2;
    case 'square'
        in_xy = abs(u)<=g.side/2 & abs(v)<=g.side/2;
    case 'triangle'
        a = (0:2)'*2*pi/3;
        vertices = g.side/sqrt(3)*[cos(a),sin(a)];
        in_xy = inpolygon(u,v,vertices(:,1),vertices(:,2));
end
inside = in_xy & in_z;
end

function a = uniform(bounds)
a = bounds(1)+(bounds(2)-bounds(1))*rand;
end

function write_json(filename,value)
fid = fopen(filename,'w');
assert(fid>=0,'Cannot write %s',filename);
closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value));
end
