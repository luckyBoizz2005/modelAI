function generate_5000(eidors_startup_file, c)
% Tao du lieu FEM va anh JAC/GREIT theo eit_config (ten ham giu tuong thich).
% Sua eit_config.m de doi mac dinh, hoac truyen struct c cho mot lan chay.
% c.reference_model = [] tao FEM moi; c.build_stage1 dieu khien tai tao.

dataset_dir = fileparts(mfilename('fullpath'));
project_root = fileparts(dataset_dir);
addpath(dataset_dir, fullfile(project_root, 'stage1'));

% 1. Doc cau hinh. Seed, split_counts va output_root nam trong eit_config.m.
if nargin < 2
    c = eit_config();
end
c = eit_config(c);
if isfield(c,'subset_source') && ~isempty(c.subset_source)
    subset_eit_dataset(c.subset_source,c.output_root,c.protocol_id,c.build_stage1);
    return;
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

% 4. Stage 1 dung toan tu moi hoac toan tu tham chieu tuong thich.
if isfield(c,'build_stage1') && ~c.build_stage1
    return;
elseif isempty(c.reference_model)
    if isfield(c,'build_stage1') && c.build_stage1
        build_stage1(c.output_root);
    else
        fprintf('Raw data only. Run build_stage1 to create new reconstruction operators.\n');
    end
else
    reference_root = fileparts(fileparts(c.reference_model));
    if isfield(c,'protocol_id')
        build_stage1(c.output_root); % Never import operators from another protocol.
    else
        build_stage1(c.output_root, reference_root);
    end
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
    fields = {'protocol_id','meas_offsets','meas_angles','electrode_order', ...
        'experiment_label_order','n_measurements','n_stimulations', ...
        'include_inter_ring','size_policy','size_scales','large_scale_range','test_scales', ...
        'test_groups_per_shape','stage1_noise_relative_range', ...
        'stage1_noise_floor_fraction','stage1_noise_seed_offset', ...
        'channel_order_lower','channel_order_upper'};
    for k = 1:numel(fields)
        name = fields{k};
        assert(isfield(saved,name)==isfield(c,name),'Cannot resume with changed setting: %s',name);
        if isfield(c,name)
            assert(isequal(saved.(name)(:),c.(name)(:)), ...
                'Cannot resume with changed setting: %s',name);
        end
    end
end
assert(numel(c.split_names) == numel(c.split_counts));
assert(all(c.split_counts >= 1));
assert(c.object_height_range(2) < diff(c.ring_z) - 2*c.ring_margin);
if isfield(c,'size_policy') && strcmp(c.size_policy,'discrete_scales')
    assert(isvector(c.size_scales) && ~isempty(c.size_scales) && ...
        all(isfinite(c.size_scales)) && all(c.size_scales>0 & c.size_scales<=1) && ...
        all(diff(c.size_scales)>0), 'size_scales must be increasing values in (0,1].');
end
if isfield(c,'size_policy') && strcmp(c.size_policy,'large_train_multiscale_test')
    assert(numel(c.large_scale_range)==2 && all(diff(c.large_scale_range)>=0) && ...
        c.large_scale_range(1)>0 && c.large_scale_range(2)<=1);
    assert(all(c.test_scales>0 & c.test_scales<=1) && all(diff(c.test_scales)>0));
    assert(c.test_groups_per_shape>=1 && c.test_groups_per_shape==floor(c.test_groups_per_shape));
    assert(c.split_counts(strcmp(c.split_names,'test')) >= 3*c.test_groups_per_shape*numel(c.test_scales), ...
        'Test split must fit all shape/pose/scale combinations.');
end
rng(c.seed, 'twister');
mkdir(c.output_root);
model_dir = fullfile(c.output_root, 'model');
mkdir(model_dir);
% Tai su dung FEM tham chieu hoac tao luoi FEM moi.
if resume && isempty(c.reference_model) && isfile(fullfile(model_dir,'forward_model.mat'))
    c.reference_model = fullfile(model_dir,'forward_model.mat');
end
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
    centres = zeros(2*c.n_per_ring,3);
    for e = 1:2*c.n_per_ring
        centres(e,:) = mean(fmdl.nodes(fmdl.electrode(e).nodes,:),1);
    end
    [c,expected_stim,protocol,electrode_map] = eit_config(c,centres);
    % Reuse identical mesh, not old voltages/operators when protocol changes.
    same_protocol = isequal(fmdl.stimulation,expected_stim);
    fmdl.stimulation = expected_stim;
    if isfield(fmdl,'meas_select'), fmdl = rmfield(fmdl,'meas_select'); end
    if ~same_protocol
        vh = fwd_solve(mk_image(fmdl,c.sigma_background));
    end
    elem_centres = base.elem_centres;
    x = base.x; y = base.y; z = base.z;
    voxel_element = base.voxel_element; tank_mask = base.tank_mask;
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
    assert(numel(fmdl.electrode) == 2*c.n_per_ring, 'Unexpected electrode count.');
    centres = zeros(2*c.n_per_ring, 3);
    for e = 1:2*c.n_per_ring
        fmdl.electrode(e).z_contact = c.contact_impedance;
        centres(e,:) = mean(fmdl.nodes(fmdl.electrode(e).nodes,:), 1);
    end
    expected_z = [repmat(c.ring_z(1),c.n_per_ring,1); repmat(c.ring_z(2),c.n_per_ring,1)];
    assert(max(abs(centres(:,3)-expected_z)) < 0.03, 'Electrode ring ordering mismatch.');
    [c,stim,protocol,electrode_map] = eit_config(c,centres);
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
    assert(numel(vh.meas) == height(protocol), 'Voltage/protocol count mismatch.');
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
c.measurement_count = numel(vh.meas);
assert(c.measurement_count==height(protocol) && all(isfinite(vh.meas)));
if isfield(c,'n_measurements'), assert(c.measurement_count==c.n_measurements); end
voltage_file = sprintf('voltages_%d.csv',c.measurement_count);
clean_file = sprintf('voltages_clean_%d.csv',c.measurement_count);
save(fullfile(model_dir,'forward_model.mat'),'fmdl','vh','c', ...
    'elem_centres','x','y','z','voxel_element','tank_mask','protocol','-v7.3');
writematrix(vh.meas,fullfile(model_dir,'reference_voltage.csv'));
writetable(protocol,fullfile(model_dir,'measurement_protocol.csv'));
writematrix(centres,fullfile(model_dir,'electrode_centres_xyz.csv'));
writetable(electrode_map,fullfile(model_dir,'electrode_map.csv'));
write_npy_eit(fullfile(model_dir,'tank_mask.npy'),uint8(tank_mask));
write_json(fullfile(model_dir,'config.json'),c);
save(fullfile(model_dir,'grid.mat'),'x','y','z','-v7');
% Giai dien ap, ghi nhan va cap nhat manifest theo tung mau.
manifest = cell(sum(c.split_counts),9);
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
            'ideal_model.npy',voltage_file,clean_file};
        if completion_marker
            files{end+1} = 'raw_complete.json';
        end
        if resume && all(cellfun(@(name) isfile(fullfile(folder,name)),files))
            meta = jsondecode(fileread(fullfile(folder,'metadata.json')));
            if ~isfield(meta,'size_bin')
                meta.size_bin = 'legacy'; meta.size_scale = 1;
                meta.group_id = ['sample:',sample_id];
            end
            assert(meta.seed==sample_seed && strcmp(meta.sample_id,sample_id) && ...
                strcmp(meta.split,split),'Resume metadata mismatch: %s',folder);
            manifest(row,:) = {split,sample_id,meta.geometry.kind,meta.fem_elements,meta.voxels,sample_seed, ...
                meta.size_bin,meta.size_scale,meta.group_id};
            fprintf('Resume raw: %s/%s\n',split,sample_id);
            continue;
        end
        [g,inside,mask,ideal,size_scale,size_bin,group_id] = draw_eit_object( ...
            split,n,sample_id,c,elem_centres,points,voxel_element);
        rng(sample_seed+2000000,'twister'); % Independent per-sample voltage noise.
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
        assert(numel(dV)==c.measurement_count && all(isfinite(dV)));
        mkdir(folder);
        writematrix(dV,fullfile(folder,voltage_file));
        writematrix(dV_clean,fullfile(folder,clean_file));
        write_npy_eit(fullfile(folder,'binary_model.npy'),uint8(mask));
        write_npy_eit(fullfile(folder,'ideal_model.npy'),uint8(ideal));
        meta = struct('sample_id',sample_id,'split',split,'seed',sample_seed, ...
            'geometry',g,'fem_elements',nnz(inside),'voxels',nnz(mask), ...
            'axes','x,y,z','voltage_definition','vi_minus_vh_raw_volts', ...
            'label_definition','FEM piecewise-constant object sampled at voxel centres', ...
            'noise_std',noise_std,'mesh_shared_with_reconstruction',true, ...
            'size_scale',size_scale,'size_bin',size_bin,'group_id',group_id, ...
            'measurement_count',c.measurement_count);
        write_json(fullfile(folder,'metadata.json'),meta);
        save(fullfile(folder,'measurements.mat'),'dV','dV_clean','vi','-v7');
        if completion_marker
            write_json(fullfile(folder,'raw_complete.json'), ...
                struct('sample_id',sample_id,'seed',sample_seed,'complete',true));
        end
        manifest(row,:) = {split,sample_id,g.kind,nnz(inside),nnz(mask),sample_seed,size_bin,size_scale,group_id};
        fprintf('%s/%s: %-10s FEM=%d voxels=%d\n',split,sample_id, ...
            g.kind,nnz(inside),nnz(mask));
    end
end
t = cell2table(manifest,'VariableNames', ...
    {'split','sample_id','shape','fem_elements','voxels','seed','size_bin','size_scale','group_id'});
writetable(t,fullfile(c.output_root,'manifest.csv'));
fprintf('Raw dataset complete: %s\n',c.output_root);
end
function write_json(filename,value)
fid = fopen(filename,'w');
assert(fid>=0,'Cannot write %s',filename);
closer = onCleanup(@() fclose(fid));
fprintf(fid,'%s',jsonencode(value));
end

function subset_eit_dataset(source_root, output_root, protocol_id, build_images)
% Extract angle channels exactly; retain FEM, sample IDs, labels and geometry.
% Rebuild JAC/GREIT for the subset. Never slice reconstructed images.
if nargin<4, build_images = true; end
project = fileparts(fileparts(mfilename('fullpath')));
addpath(fullfile(project,'dataset'),fullfile(project,'stage1'));
assert(~isfolder(output_root),'Subset output must be a NEW directory.');
s = load(fullfile(source_root,'model','forward_model.mat'));
assert(isfield(s.c,'protocol_id') && ~strcmp(s.c.protocol_id,'BASELINE'), ...
    'Source must use inter-ring angle measurements.');
assert(~strcmp(protocol_id,'BASELINE'),'BASELINE contains intra-ring data; regenerate voltages.');
c = s.c;
c.protocol_id = protocol_id;
c = eit_config(c);
c.output_root = output_root;
c.reference_model = [];
c.build_stage1 = build_images;
[c,stim,protocol] = eit_config(c);
[~,~,source_protocol] = eit_config(s.c);
assert(isequal(s.protocol,source_protocol),'Source protocol manifest mismatch.');
columns = {'stimulation','inject_plus','inject_minus','measure_plus','measure_minus','offset'};
[present,selected] = ismember(protocol{:,columns},source_protocol{:,columns},'rows');
assert(all(present) && numel(unique(selected))==height(protocol), ...
    'Requested angles are not contained in source dataset.');
c.measurement_count = height(protocol);
c.subset_source = char(source_root);
c.subset_indices = selected'; % MATLAB 1-based source vector indices.
s.c = c;
s.fmdl.stimulation = stim;
if isfield(s.fmdl,'meas_select'), s.fmdl = rmfield(s.fmdl,'meas_select'); end
s.vh.meas = s.vh.meas(selected);
s.protocol = protocol;
model_dir = fullfile(output_root,'model');
mkdir(model_dir);
save(fullfile(model_dir,'forward_model.mat'),'-struct','s','-v7.3');
write_json(fullfile(model_dir,'config.json'),c);
writematrix(s.vh.meas,fullfile(model_dir,'reference_voltage.csv'));
writetable(protocol,fullfile(model_dir,'measurement_protocol.csv'));
for name = {'tank_mask.npy','grid.mat','electrode_centres_xyz.csv','electrode_map.csv'}
    copyfile(fullfile(source_root,'model',name{1}),fullfile(model_dir,name{1}));
end
manifest = readtable(fullfile(source_root,'manifest.csv'),'TextType','string', ...
    'ReadVariableNames',true,'Delimiter',',','VariableNamingRule','preserve');
source_count = height(source_protocol);
for i=1:height(manifest)
    relative = fullfile(char(manifest.split(i)),char(manifest.sample_id(i)));
    from = fullfile(source_root,relative);
    to = fullfile(output_root,relative);
    assert(isfile(fullfile(from,'raw_complete.json')),'Incomplete source raw sample: %s',from);
    mkdir(to);
    m = load(fullfile(from,'measurements.mat'));
    assert(numel(m.dV)==source_count && numel(m.dV_clean)==source_count && numel(m.vi)==source_count);
    dV = m.dV(selected); dV_clean = m.dV_clean(selected); vi = m.vi(selected);
    assert(all(isfinite([dV(:);dV_clean(:);vi(:)])));
    save(fullfile(to,'measurements.mat'),'dV','dV_clean','vi','-v7');
    writematrix(dV,fullfile(to,sprintf('voltages_%d.csv',c.measurement_count)));
    writematrix(dV_clean,fullfile(to,sprintf('voltages_clean_%d.csv',c.measurement_count)));
    for name = {'binary_model.npy','ideal_model.npy'}
        copyfile(fullfile(from,name{1}),fullfile(to,name{1}));
    end
    meta = jsondecode(fileread(fullfile(from,'metadata.json')));
    meta.measurement_count = c.measurement_count;
    meta.noise_std = meta.noise_std(selected);
    write_json(fullfile(to,'metadata.json'),meta);
    write_json(fullfile(to,'raw_complete.json'), ...
        struct('sample_id',meta.sample_id,'seed',meta.seed,'complete',true));
    fprintf('Subset raw: %d/%d %s\n',i,height(manifest),relative);
end
copyfile(fullfile(source_root,'manifest.csv'),fullfile(output_root,'manifest.csv'));
if build_images, build_stage1(output_root); end
end
