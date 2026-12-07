function run_create_group_mask
% Create the intersection mask used by second-level RSA analyses.
%
% Inputs:
%   <derivatives>/sub-XXX/glm_model/glm_000_mvpa/mask.nii
%
% Outputs:
%   glm_000_mvpa/group_mask.nii
%   glm_000_mvpa/group_mask_manifest.csv
%   glm_000_mvpa/group_mask_settings.mat

close all
clc

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';

script_dir = fileparts(mfilename('fullpath'));
output_dir = fullfile(script_dir, glm_name);
output_mask_fn = fullfile(output_dir, 'group_mask.nii');

assert(exist('spm_vol', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)
if ~isfolder(output_dir), mkdir(output_dir); end

num_subjects = numel(subjects);
input_mask_files = strings(num_subjects, 1);
subject_mask_voxels = zeros(num_subjects, 1);
group_mask = [];
V_reference = [];

for subject_index = 1:num_subjects
    subject = subjects{subject_index};
    input_mask_fn = fullfile(derivatives_dir, ['sub-', subject], ...
        'glm_model', glm_name, 'mask.nii');
    assert(isfile(input_mask_fn), ...
        'Subject mask not found: %s', input_mask_fn)

    V = spm_vol(input_mask_fn);
    Y = spm_read_vols(V);
    subject_mask = isfinite(Y) & Y > 0;

    if subject_index == 1
        V_reference = V;
        group_mask = subject_mask;
    else
        assert_same_geometry(V_reference, V, input_mask_fn)
        group_mask = group_mask & subject_mask;
    end

    input_mask_files(subject_index) = string(input_mask_fn);
    subject_mask_voxels(subject_index) = nnz(subject_mask);
end

assert(any(group_mask(:)), 'The intersection group mask is empty.')
V_output = V_reference;
V_output.fname = output_mask_fn;
V_output.dt = [spm_type('uint8') spm_platform('bigend')];
V_output.descrip = sprintf( ...
    'Intersection mask across %d subjects', num_subjects);
spm_write_vol(V_output, uint8(group_mask));

subject = string(subjects(:));
mask_manifest = table(subject, input_mask_files, subject_mask_voxels);
writetable(mask_manifest, fullfile(output_dir, ...
    'group_mask_manifest.csv'));

group_mask_voxels = nnz(group_mask);
save(fullfile(output_dir, 'group_mask_settings.mat'), ...
    'subjects', 'glm_name', 'derivatives_dir', 'input_mask_files', ...
    'subject_mask_voxels', 'group_mask_voxels', 'output_mask_fn');

fprintf('Group mask: %s\n', output_mask_fn)
fprintf('Intersection voxels: %d across %d subjects\n', ...
    group_mask_voxels, num_subjects)

end

function assert_same_geometry(V_reference, V_other, other_fn)

same_dimensions = isequal(V_reference.dim, V_other.dim);
same_affine = max(abs(V_reference.mat(:) - V_other.mat(:))) < 1e-4;
assert(same_dimensions && same_affine, ...
    'Image geometry does not match the reference mask: %s', other_fn)

end
