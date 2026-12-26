function [g,inside,mask,ideal,scale,bin,group] = draw_eit_object(split,n,sid,c,centres,points,voxel_element)
scale = 1; bin = 'legacy'; group = ['sample:',sid];
shape = 1+mod(n-1,3);
modern = isfield(c,'size_policy') && strcmp(c.size_policy,'large_train_multiscale_test');
discrete = isfield(c,'size_policy') && strcmp(c.size_policy,'discrete_scales');
if modern && strcmp(split,'test')
    count = numel(c.test_scales);
    families = 3*c.test_groups_per_shape;
    family = floor((n-1)/count)+1;
    if family <= families
        shape = 1+mod(family-1,3);
        scale = c.test_scales(1+mod(n-1,count));
        bin = sprintf('scale_%03d',round(100*scale));
        group = sprintf('test_seed_%d_family_%04d',c.seed,family);
        % Every scale replays the same accepted largest object and pose.
        rng(c.seed+1000000+family,'twister');
        largest = c;
        for name = {'object_height_range','circle_radius_range','square_side_range','triangle_side_range'}
            largest.(name{1}) = repmat(c.(name{1})(2),1,2);
        end
        for attempt = 1:c.max_attempts
            [base,~,~,~] = draw_valid_object(shape,largest,centres,points,voxel_element);
            small = scale_object(base,min(c.test_scales));
            [small_inside,small_mask,~] = object_labels(small,c,centres,points,voxel_element);
            % Nested objects: if the smallest is resolved, all larger ones are.
            if nnz(small_inside)>=c.min_fem_elements && nnz(small_mask)>=c.min_voxels
                g = scale_object(base,scale);
                [inside,mask,ideal] = object_labels(g,c,centres,points,voxel_element);
                return;
            end
        end
        error('Smallest test size is unresolved. Refine FEM/grid or increase test_scales.');
    end
    shape = 0;
elseif rand < c.empty_probability
    shape = 0;
end
if (modern || discrete) && shape > 0
    if discrete
        % Independent geometry in every split; each size is equally likely.
        scale = c.size_scales(randi(numel(c.size_scales)));
        bin = sprintf('scale_%03d',round(100*scale));
    else
        scale = uniform(c.large_scale_range);
        bin = 'large';
    end
    for name = {'object_height_range','circle_radius_range','square_side_range','triangle_side_range'}
        c.(name{1}) = repmat(scale*c.(name{1})(2),1,2);
    end
end
[g,inside,mask,ideal] = draw_valid_object(shape,c,centres,points,voxel_element);
if shape == 0
    scale = 0; bin = 'empty';
else
    group = ['geometry:',jsonencode(g)];
end
end

function g = scale_object(g,scale)
g.height = g.height*scale;
g.radius = g.radius*scale;
g.side = g.side*scale;
end

function [inside,mask,ideal] = object_labels(g,c,centres,points,voxel_element)
inside = contains_object(centres,g);
valid = ~isnan(voxel_element);
m = false(size(points,1),1);
m(valid) = inside(voxel_element(valid));
mask = reshape(m,c.grid_size);
ideal = reshape(contains_object(points,g),c.grid_size);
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

