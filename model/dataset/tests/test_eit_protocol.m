function tests = test_eit_protocol
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
addpath(fileparts(fileparts(mfilename('fullpath'))));
testCase.TestData.c = eit_config();
end

function testAllNamedProtocols(testCase)
names = {'H_V0','H_D90','H_D180','H_V0_D90','H_V0_D180','H_D90_D180','H_MULTI','BASELINE'};
counts = [448,448,448,896,896,896,1344,864];
for id=1:numel(names)
    c = testCase.TestData.c;
    c.protocol_id = names{id};
    c = eit_config(c);
    [c,stim,t] = eit_config(c);
    verifyEqual(testCase,numel(stim),32);
    verifyEqual(testCase,height(t),counts(id));
    for k=1:32
        rows = t(t.stimulation==k,:);
        sp = stim(k).stim_pattern; mp = stim(k).meas_pattern;
        verifyTrue(testCase,issparse(sp) && issparse(mp));
        verifyEqual(testCase,size(sp),[32,1]);
        verifyEqual(testCase,size(mp),[counts(id)/32,32]);
        verifyEqual(testCase,nnz(sp),2);
        verifyEqual(testCase,full(sum(sp)),0,'AbsTol',1e-15);
        verifyEqual(testCase,full(sp(rows.inject_plus(1))),c.current);
        verifyEqual(testCase,full(sp(rows.inject_minus(1))),-c.current);
        verifyEqual(testCase,full(sum(mp~=0,2)),2*ones(height(rows),1));
        verifyEqual(testCase,full(sum(mp,2)),zeros(height(rows),1));
        verifyEqual(testCase,nnz(mp(:,[rows.inject_plus(1),rows.inject_minus(1)])),0);
        voltage = (1:32)'.^2;
        verifyEqual(testCase,mp*voltage,voltage(rows.measure_plus)-voltage(rows.measure_minus));
        verifyEqual(testCase,size(unique([rows.measure_plus,rows.measure_minus],'rows'),1),height(rows));
        if ~strcmp(names{id},'BASELINE')
            verifyTrue(testCase,all(rows.measure_plus>=17 & rows.measure_minus<=16));
            expected_angles = repelem(c.meas_angles(:),14);
            verifyEqual(testCase,rows.angle_deg,expected_angles(:));
            for a=c.meas_angles
                group = rows(rows.angle_deg==a,:);
                verifyEqual(testCase,height(group),14);
                verifyTrue(testCase,issorted(group.measure_plus));
            end
        end
    end
end
end

function testSignsAndRingMapping(testCase)
c = testCase.TestData.c;
[c,stim,t] = eit_config(c);
verifyEqual(testCase,t{1,{'inject_plus','inject_minus','measure_plus','measure_minus'}},[17,18,19,3]);
verifyEqual(testCase,t{15,{'measure_plus','measure_minus','angle_deg'}},[19,7,90]);
verifyEqual(testCase,t{29,{'measure_plus','measure_minus','angle_deg'}},[19,11,180]);
verifyEqual(testCase,full(stim(17).stim_pattern(1:2)),[c.current;-c.current]);
angles = repmat((0:15)'*2*pi/16,2,1);
centres = [c.radius*sin(angles),c.radius*cos(angles),repelem(c.ring_z(:),16)];
[~,~,~,map] = eit_config(c,centres);
verifyEqual(testCase,map.experiment_electrode(17),1);
verifyEqual(testCase,map.experiment_electrode(1),17);
verifyEqual(testCase,map.ring(17),"upper");
end

function testRefreshDerivedSettingsAndRejectInvalidOffsets(testCase)
c = testCase.TestData.c;
c.meas_offsets = [0,4];
c = eit_config(c);
verifyEqual(testCase,c.meas_offsets,[0,4,8]);
verifyEqual(testCase,c.n_measurements,1344);
c.protocol_id = 'H_V0';
[c,~,protocol] = eit_config(c);
verifyEqual(testCase,c.n_measurements,448);
verifyEqual(testCase,height(protocol),448);
c = testCase.TestData.c;
c.meas_offsets = [0,0];
c.protocol_id = 'CUSTOM';
verifyError(testCase,@() eit_config(c),'eit:InvalidOffsets');
end

function testSubsetPreservesSamplesAndSlicesRawVoltages(testCase)
root = tempname; mkdir(root);
cleanup = onCleanup(@() rmdir(root,'s'));
source = fullfile(root,'source'); target = fullfile(root,'subset');
mkdir(fullfile(source,'model'));
c = testCase.TestData.c;
c.split_counts = [1,1,1]; c.output_root = source;
c.measurement_count = c.n_measurements;
[c,stim,protocol] = eit_config(c);
fmdl = struct('stimulation',stim);
vh = struct('meas',(1:1344)');
save(fullfile(source,'model','forward_model.mat'),'c','fmdl','vh','protocol');
for name={'tank_mask.npy','grid.mat','electrode_centres_xyz.csv','electrode_map.csv'}
    fid=fopen(fullfile(source,'model',name{1}),'w'); fwrite(fid,1); fclose(fid);
end
manifest = table(string(c.split_names(:)),["sample_000001";"sample_000002";"sample_000003"], ...
    'VariableNames',{'split','sample_id'});
writetable(manifest,fullfile(source,'manifest.csv'));
for i=1:3
    folder=fullfile(source,manifest.split(i),manifest.sample_id(i)); mkdir(folder);
    dV=(1:1344)'+i; dV_clean=dV; vi=vh.meas+dV;
    save(fullfile(folder,'measurements.mat'),'dV','dV_clean','vi');
    meta=struct('sample_id',char(manifest.sample_id(i)),'split',char(manifest.split(i)), ...
        'seed',c.seed+i,'geometry',struct('kind','cylinder','radius',.17), ...
        'measurement_count',1344,'noise_std',zeros(1344,1));
    fid=fopen(fullfile(folder,'metadata.json'),'w'); fprintf(fid,'%s',jsonencode(meta)); fclose(fid);
    fid=fopen(fullfile(folder,'raw_complete.json'),'w'); fprintf(fid,'{}'); fclose(fid);
    write_npy_eit(fullfile(folder,'binary_model.npy'),uint8(ones(2,2,2)));
    write_npy_eit(fullfile(folder,'ideal_model.npy'),uint8(ones(2,2,2)));
end
c.subset_source = source;
c.output_root = target;
c.protocol_id = 'H_V0_D180';
c.build_stage1 = false;
generate_5000([],c);
out=load(fullfile(target,'model','forward_model.mat'));
verifyEqual(testCase,out.c.measurement_count,896);
verifyEqual(testCase,out.vh.meas,vh.meas(out.c.subset_indices));
verifyFalse(testCase,isfile(fullfile(target,'model','jac_stage1.mat')));
for i=1:3
    rel=fullfile(manifest.split(i),manifest.sample_id(i));
    src=load(fullfile(source,rel,'measurements.mat'));
    dst=load(fullfile(target,rel,'measurements.mat'));
    verifyEqual(testCase,dst.dV,src.dV(out.c.subset_indices));
    a=jsondecode(fileread(fullfile(source,rel,'metadata.json')));
    b=jsondecode(fileread(fullfile(target,rel,'metadata.json')));
    verifyEqual(testCase,a.geometry,b.geometry);
    verifyEqual(testCase,a.seed,b.seed);
    verifyEqual(testCase,b.measurement_count,896);
end
end

function testStep5FullProtocol(testCase)
c = eit_config();
c.protocol_id = 'STEP5_32';
c.ring_z = [.7, 1.3];
[c, stim, t] = eit_config(c);
verifyEqual(testCase, c.n_measurements, 928);
verifyEqual(testCase, height(t), 928);
verifyEqual(testCase, numel(stim), 32);
channel_to_fem = zeros(32, 1);
channel_to_fem([c.channel_order_lower, c.channel_order_upper]) = (1:32)';
keys = cell(928, 1);
for n = 1:32
    rows = t(t.inject_channel_plus == n, :);
    verifyEqual(testCase, height(rows), 29);
    verifyEqual(testCase, rows.inject_channel_minus, repmat(mod(n - 1 + 5, 32) + 1, 29, 1));
    expected = setdiff(1:32, [mod(n - 1 - 5, 32) + 1, n, mod(n - 1 + 5, 32) + 1]);
    verifyEqual(testCase, rows.measure_channel_plus, expected');
    verifyEqual(testCase, rows.measure_channel_minus, mod(expected' - 1 + 5, 32) + 1);
    verifyEqual(testCase, full(stim(n).stim_pattern(channel_to_fem(n))), c.current);
    verifyEqual(testCase, full(stim(n).stim_pattern(channel_to_fem(mod(n - 1 + 5, 32) + 1))), -c.current);
    verifyEqual(testCase, nnz(stim(n).meas_pattern(:, [rows.inject_plus(1), rows.inject_minus(1)])), 0);
    values = (1:32)'.^2;
    verifyEqual(testCase, stim(n).meas_pattern * values, values(rows.measure_plus) - values(rows.measure_minus));
    for j = 1:29
        a = [rows.inject_channel_plus(j), rows.inject_channel_minus(j)];
        b = [rows.measure_channel_plus(j), rows.measure_channel_minus(j)];
        pair = sortrows([a; b]);
        keys{rows.index(j)} = sprintf('%d,%d;%d,%d', pair');
    end
end
verifyEqual(testCase, numel(unique(keys)), 464);
end
