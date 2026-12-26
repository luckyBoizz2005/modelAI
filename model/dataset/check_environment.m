%check moi truong eidors
function check_environment(startup_file)
c = eit_config();
if nargin>0, c.eidors_startup = startup_file; end
disp(version);
disp(matlabroot);
assert(isfile(c.eidors_startup), 'EIDORS startup not found.');
run(c.eidors_startup);
required = {'ng_mk_cyl_models','mk_stim_patterns','calc_jacobian', ...
    'GREIT3D_distribution','mk_GREIT_model','triangulation', ...
    'pointLocation','griddedInterpolant'};
for i = 1:numel(required)
    location = which(required{i});
    if isempty(location) && strcmp(required{i},'pointLocation')
        location = which('triangulation/pointLocation');
    end
    assert(~isempty(location),'Missing function: %s',required{i});
    fprintf('%s: %s\n',required{i},location);
end
[c,stim,protocol] = eit_config(c);
assert(numel(stim)==32 && height(protocol)==1344);
fprintf('H_MULTI protocol: 32 stimulations, 42 measurements/drive, 1344 total.\n');
fprintf('Run the isolated --smoke pipeline to verify Netgen/FEM/JAC/GREIT on this machine.\n');
end
