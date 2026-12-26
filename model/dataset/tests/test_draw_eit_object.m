function tests = test_draw_eit_object
% Geometry regression checks on a synthetic grid; no EIDORS solve required.
tests = functiontests(localfunctions);
end

function setupOnce(testCase)
addpath(fileparts(fileparts(mfilename('fullpath'))));
c = eit_config();
c.grid_size = [32,32,32];
c.min_fem_elements = 1;
c.min_voxels = 1;
c.empty_probability = 0;
[x,y,z] = ndgrid(linspace(-c.radius,c.radius,32), ...
    linspace(-c.radius,c.radius,32),linspace(0,c.height,32));
testCase.TestData.c = c;
testCase.TestData.points = [x(:),y(:),z(:)];
end

function testAllSplitsShapesAndSizes(testCase)
c = testCase.TestData.c;
p = testCase.TestData.points;
kinds = {'cylinder','square','triangle'};
for split = c.split_names
    for scale = c.size_scales
        fixed = c;
        fixed.size_scales = scale;
        for shape = 1:3
            rng(100+shape,'twister');
            [g,inside,mask,ideal,actual,bin] = draw_eit_object( ...
                split{1},shape,'sample_test',fixed,p,p,(1:size(p,1))');
            verifyEqual(testCase,g.kind,kinds{shape});
            verifyEqual(testCase,actual,scale);
            verifyEqual(testCase,bin,sprintf('scale_%03d',round(100*scale)));
            verifyEqual(testCase,g.height,.48*scale,'AbsTol',1e-12);
            if shape == 1
                verifyEqual(testCase,g.radius,.17*scale,'AbsTol',1e-12);
            elseif shape == 2
                verifyEqual(testCase,g.side,.30*scale,'AbsTol',1e-12);
            else
                verifyEqual(testCase,g.side,.38*scale,'AbsTol',1e-12);
            end
            verifyGreaterThan(testCase,nnz(inside),0);
            verifyEqual(testCase,mask,ideal);
        end
    end
end
end

function testSizeCoverageAndRepeatability(testCase)
c = testCase.TestData.c;
p = testCase.TestData.points;
for s = 1:3
    scales = zeros(1,45);
    for n = 1:numel(scales)
        rng(c.seed+100*s+n,'twister');
        [g,~,mask,~,scales(n),~,group] = draw_eit_object( ...
            c.split_names{s},n,'sample_test',c,p,p,(1:size(p,1))');
        rng(c.seed+100*s+n,'twister');
        [again,~,mask_again,~,scale_again,~,group_again] = draw_eit_object( ...
            c.split_names{s},n,'sample_test',c,p,p,(1:size(p,1))');
        verifyEqual(testCase,again,g);
        verifyEqual(testCase,mask_again,mask);
        verifyEqual(testCase,scale_again,scales(n));
        verifyEqual(testCase,group_again,group);
    end
    verifyEqual(testCase,unique(scales),c.size_scales);
end
end

function testEmptySamplesInEverySplit(testCase)
c = testCase.TestData.c;
c.empty_probability = 1;
p = testCase.TestData.points;
for split = c.split_names
    [g,inside,mask,ideal,scale,bin] = draw_eit_object( ...
        split{1},1,'sample_empty',c,p,p,(1:size(p,1))');
    verifyEqual(testCase,g.kind,'empty');
    verifyEqual(testCase,scale,0);
    verifyEqual(testCase,bin,'empty');
    verifyFalse(testCase,any(inside(:) | mask(:) | ideal(:)));
end
end
