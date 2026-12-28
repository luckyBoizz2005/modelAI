function [stim, protocol] = make_step5_protocol(c)
% Physical FEM order: 16 lower electrodes then 16 upper electrodes.
% Channel order lists describe consecutive positions around each ring.
channels = [c.channel_order_lower(:); c.channel_order_upper(:)];
assert(numel(channels)==32 && isequal(sort(channels),(1:32)'));
assert(isfinite(c.current) && c.current>0);
channel_to_fem = zeros(32,1);
channel_to_fem(channels) = (1:32)';
stim = repmat(struct('stimulation','Amp','stim_pattern',[], 'meas_pattern',[]),32,1);
rows = zeros(928,11);
cursor = 0;
for n = 1:32
    drive_minus = mod(n-1+5,32)+1;
    excluded = [mod(n-1-5,32)+1, n, drive_minus];
    m = (1:32)'; m(ismember(m,excluded)) = [];
    measure_minus = mod(m-1+5,32)+1;
    assert(numel(m)==29);
    plus_fem = channel_to_fem(n); minus_fem = channel_to_fem(drive_minus);
    a = channel_to_fem(m); b = channel_to_fem(measure_minus);
    stim(n).stim_pattern = sparse([plus_fem; minus_fem],[1;1], ...
        [c.current;-c.current],32,1);
    stim(n).meas_pattern = sparse([(1:29)';(1:29)'],[a;b], ...
        [ones(29,1);-ones(29,1)],29,32);
    indices = cursor+(1:29);
    rows(indices,:) = [indices', repmat(n,29,1), repmat(n,29,1), repmat(drive_minus,29,1), ...
        m, measure_minus, repmat(plus_fem,29,1), repmat(minus_fem,29,1), ...
        a, b, (1:29)'];
    cursor = cursor+29;
end
protocol = array2table(rows,'VariableNames',{'index','stimulation','inject_channel_plus', ...
    'inject_channel_minus','measure_channel_plus','measure_channel_minus', ...
    'inject_plus','inject_minus','measure_plus','measure_minus','measurement_in_stimulation'});
end
