function run_model_RFX_001_CONV_partialCLIP
% Second-level one-sample RFX for ConvNeXt controlling for CLIP.
%
% Run this after completing run_mvpa_rsa001_CONV_CLIP for sub-001--031.
% The input maps are Fisher-z-transformed partial Spearman correlations:
%
%   <derivatives>/sub-XXX/glm_model/glm_000_mvpa/
%     rsa_001_CONV_partialCLIP/searchlight_beta_1.nii
%
% Missing 4-mm FWHM smoothed maps are generated automatically. The group
% model contains positive and negative one-sample t-contrasts. Both are
% exported at p < 0.05, voxel-level FWE corrected, with k = 10 voxels.

close all
clc

%% Settings

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
model_name = 'glm_000_mvpa';
analysis_name = 'rsa_001_CONV_partialCLIP';
result_label = 'CONV_partialCLIP';
smooth_fwhm_mm = [4 4 4];
extent_threshold_voxels = 10;

% Set true only after reviewing an existing group model. When false, the
% script stops rather than silently replacing previous RFX output.
overwrite_existing = false;

script_dir = fileparts(mfilename('fullpath'));
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';
group_model_dir = fullfile(script_dir, model_name);
group_analysis_dir = fullfile(group_model_dir, analysis_name);
output_dir = fullfile(group_analysis_dir, '1');
group_mask_file = fullfile(group_model_dir, 'group_mask.nii');

assert(exist('spm', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(exist('spm_jobman', 'file') == 2, ...
    'SPM job manager is not on the MATLAB path.')
assert(exist('spm_smooth', 'file') == 2, ...
    'SPM smoothing function is not on the MATLAB path.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)
assert(isfile(group_mask_file), ...
    'Group mask not found: %s', group_mask_file)

spm('Defaults', 'fMRI');
spm_jobman('initcfg');
group_mask_header = spm_vol(group_mask_file);

if ~isfolder(group_analysis_dir), mkdir(group_analysis_dir); end
prepare_output_directory(output_dir, overwrite_existing)

%% Validate, smooth, and collect subject maps

num_subjects = numel(subjects);
source_files = strings(num_subjects, 1);
smoothed_files = strings(num_subjects, 1);
scans = cell(num_subjects, 1);

for subject_index = 1:num_subjects
    subject = subjects{subject_index};
    subject_analysis_dir = fullfile(derivatives_dir, ...
        ['sub-', subject], 'glm_model', model_name, analysis_name);
    manifest_file = fullfile(subject_analysis_dir, 'model_manifest.csv');
    source_file = fullfile(subject_analysis_dir, ...
        'searchlight_beta_1.nii');
    smoothed_file = fullfile(subject_analysis_dir, ...
        's_searchlight_beta_1.nii');

    assert(isfile(manifest_file), ...
        ['Model manifest not found: %s\n', ...
        'Run run_mvpa_rsa001_CONV_CLIP for all subjects first.'], ...
        manifest_file)
    manifest = readtable(manifest_file, 'TextType', 'string', ...
        'Delimiter', ',', 'VariableNamingRule', 'preserve');
    required_variables = {'output_index','result_label','output_file'};
    assert(height(manifest) == 1 && all(ismember(required_variables, ...
        manifest.Properties.VariableNames)), ...
        'Invalid model manifest: %s', manifest_file)
    assert(manifest.output_index(1) == 1 && ...
        manifest.result_label(1) == string(result_label) && ...
        manifest.output_file(1) == string(source_file), ...
        'Model manifest does not match the expected output: %s', ...
        manifest_file)
    assert(isfile(source_file), 'Searchlight map not found: %s', source_file)

    if ~isfile(smoothed_file)
        fprintf('Smoothing sub-%s, %s\n', subject, analysis_name)
        spm_smooth(source_file, smoothed_file, smooth_fwhm_mm);
    end
    assert(isfile(smoothed_file), ...
        'Smoothed map was not created: %s', smoothed_file)
    assert_same_geometry(group_mask_header, ...
        spm_vol(smoothed_file), smoothed_file)

    source_files(subject_index) = string(source_file);
    smoothed_files(subject_index) = string(smoothed_file);
    scans{subject_index} = [smoothed_file, ',1'];
end

%% Specify, estimate, and contrast the one-sample model

clear matlabbatch
matlabbatch{1}.spm.stats.factorial_design.dir = {output_dir};
matlabbatch{1}.spm.stats.factorial_design.des.t1.scans = scans;
matlabbatch{1}.spm.stats.factorial_design.cov = ...
    struct('c', {}, 'cname', {}, 'iCFI', {}, 'iCC', {});
matlabbatch{1}.spm.stats.factorial_design.multi_cov = ...
    struct('files', {}, 'iCFI', {}, 'iCC', {});
matlabbatch{1}.spm.stats.factorial_design.masking.tm.tm_none = 1;
matlabbatch{1}.spm.stats.factorial_design.masking.im = 1;
matlabbatch{1}.spm.stats.factorial_design.masking.em = ...
    {[group_mask_file, ',1']};
matlabbatch{1}.spm.stats.factorial_design.globalc.g_omit = 1;
matlabbatch{1}.spm.stats.factorial_design.globalm.gmsca.gmsca_no = 1;
matlabbatch{1}.spm.stats.factorial_design.globalm.glonorm = 1;

spm_mat_file = fullfile(output_dir, 'SPM.mat');
matlabbatch{2}.spm.stats.fmri_est.spmmat = {spm_mat_file};
matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

matlabbatch{3}.spm.stats.con.spmmat = {spm_mat_file};
matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = ...
    [result_label, ' > 0'];
matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = ...
    [result_label, ' < 0'];
matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';
matlabbatch{3}.spm.stats.con.delete = 1;

fprintf('\nRunning RFX: %s (%d subjects)\n', ...
    analysis_name, num_subjects)
spm_jobman('run', matlabbatch);

%% Save provenance and create thresholded NIfTI maps

save(fullfile(output_dir, 'RFX_settings.mat'), ...
    'subjects', 'model_name', 'analysis_name', 'result_label', ...
    'source_files', 'smoothed_files', 'scans', 'smooth_fwhm_mm', ...
    'group_mask_file', 'extent_threshold_voxels');

regressor_manifest = table(1, string(result_label), string(output_dir), ...
    'VariableNames', {'regressor_index','regressor_name', ...
    'group_output_dir'});
writetable(regressor_manifest, fullfile(group_analysis_dir, ...
    'RFX_regressor_manifest.csv'));

threshold_manifest = run_threshold_RFX( ...
    group_analysis_dir, extent_threshold_voxels);

fprintf('\nCompleted RFX for %s.\n', result_label)
fprintf('Group model: %s\n', output_dir)
fprintf('Thresholded maps: %s\n', group_analysis_dir)
disp(threshold_manifest)

end

function prepare_output_directory(output_dir, overwrite_existing)

if isfolder(output_dir)
    contents = dir(output_dir);
    contents = contents(~ismember({contents.name}, {'.','..'}));
    if ~isempty(contents)
        assert(overwrite_existing, [ ...
            'RFX output directory is not empty: %s\n', ...
            'Review it before setting overwrite_existing=true.'], ...
            output_dir)
        rmdir(output_dir, 's');
        mkdir(output_dir);
    end
else
    mkdir(output_dir);
end

end

function assert_same_geometry(reference_header, other_header, other_file)

same_dimensions = isequal(reference_header.dim, other_header.dim);
same_affine = max(abs(reference_header.mat(:) - ...
    other_header.mat(:))) < 1e-4;
assert(same_dimensions && same_affine, ...
    'Image geometry does not match the group mask: %s', other_file)

end
