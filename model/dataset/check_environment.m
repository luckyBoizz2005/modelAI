%check moi truong eidors
function check_environment()
c = eit_config();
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
end
