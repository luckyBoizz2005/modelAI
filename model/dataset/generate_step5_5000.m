function generate_step5_5000(startup_file, smoke)
% Generate an independent 928-measurement STEP5 dataset; never run Stage 1.
% 1 model length unit = 10 cm, so the 20 cm tank has height 2.0.
if nargin < 2, smoke = false; end
c = eit_config();
c.protocol_id = 'STEP5_32';
c.channel_order_lower = [1,4,5,8,9,12,13,16,17,20,21,24,25,28,29,32];
c.channel_order_upper = [2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31];
c.ring_z = [0.7,1.3];
c.length_unit = '10 cm';
c.build_stage1 = false;
c.reference_model = [];
root = fileparts(mfilename('fullpath'));
if smoke
    c.split_counts = [3,1,1];
    c.output_root = fullfile(root,'dataset_eit_STEP5_smoke');
else
    c.output_root = fullfile(root,'dataset_eit_STEP5_5000');
end
generate_5000(startup_file,c);
end
