function [noisy,info] = stage1_noisy_voltage(dV,reference,settings,sample_seed)
% Independent, repeatable additive Gaussian noise, in raw voltage units.
bounds = settings.relative_range(:);
assert(numel(bounds)==2 && all(isfinite(bounds)) && all(bounds>=0) && bounds(2)>=bounds(1));
assert(isfinite(settings.floor_fraction) && settings.floor_fraction>=0);
assert(isequal(size(dV),size(reference)) && all(isfinite(dV(:))) && all(isfinite(reference(:))));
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
