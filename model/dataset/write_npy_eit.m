%giúp MATLAB ghi mảng sang định dạng .npy để Python đọc bằng np.load() va dung trong generate 5000, build stage1 va apply stage1 cachsed
function write_npy_eit(filename, a)
if islogical(a)
    a = uint8(a);
end
switch class(a)
    case 'uint8'
        descr = '|u1';
    case 'single'
        descr = '<f4';
    case 'double'
        descr = '<f8';
    otherwise
        error('Unsupported NumPy dtype: %s', class(a));
end
shape = sprintf('%d, ', size(a));
header = sprintf('{''descr'': ''%s'', ''fortran_order'': True, ''shape'': (%s), }', descr, shape);
padding = mod(-(10 + numel(header) + 1), 64);
header = [header, repmat(' ', 1, padding), char(10)];
assert(numel(header) < 65536, 'NumPy header is too long.');
fid = fopen(filename, 'w', 'ieee-le');
assert(fid >= 0, 'Cannot write %s', filename);
closer = onCleanup(@() fclose(fid));
fwrite(fid, [147, double('NUMPY'), 1, 0], 'uint8');
fwrite(fid, numel(header), 'uint16');
fwrite(fid, header, 'char');
count = fwrite(fid, a(:), class(a));
assert(count == numel(a), 'Incomplete file: %s', filename);
end
