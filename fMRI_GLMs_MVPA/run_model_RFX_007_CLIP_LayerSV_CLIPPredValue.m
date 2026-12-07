function run_model_RFX_007_CLIP_LayerSV_CLIPPredValue
% Second-level one-sample t-tests for the five GLM-RSA coefficient maps.
%
% This function analyses the outputs from
% run_mvpa_rsa007_CLIP_LayerSV_CLIPPredValue:
%   1: CLIP trunk_stem
%   2: CLIP trunk_stages_2
%   3: CLIP finalFeatures_norm
%   4: observed subjective value
%   5: CLIP-predicted subjective value (out-of-fold)
%
% Missing smoothed maps are generated from searchlight_beta_*.nii with a
% 4-mm FWHM kernel. Existing second-level models are not replaced unless
% overwrite_existing is explicitly set to true. Positive and negative
% contrasts are exported at voxel-level FWE p < 0.05, k = 10.

close all; clc;

%% Settings

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
analysis_name = 'rsa_007_CLIP_LayerSV_CLIPPredValue';
regressor_names = { ...
    'CLIP_trunk_stem', ...
    'CLIP_trunk_stages_2', ...
    'CLIP_finalFeatures_norm', ...
    'subjective_value', ...
    'CLIP_predicted_subjective_value'};

smooth_fwhm_mm = [4 4 4];
create_smoothed_if_missing = true;
overwrite_existing = false;

%% Paths and dependencies

script_dir = fileparts(mfilename('fullpath'));
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';
group_model_dir = fullfile(script_dir, glm_name);
group_mask_file = fullfile(group_model_dir, 'group_mask.nii');
group_analysis_dir = fullfile(group_model_dir, analysis_name);

assert(exist('spm', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(exist('spm_jobman', 'file') == 2, ...
    'SPM job manager is not on the MATLAB path.')
assert(exist('spm_smooth', 'file') == 2, ...
    'SPM smoothing function is not on the MATLAB path.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)
assert(isfile(group_mask_file), ...
    'Group mask not found: %s', group_mask_file)

if ~isfolder(group_analysis_dir), mkdir(group_analysis_dir); end

spm('Defaults', 'fMRI');
spm_jobman('initcfg');
group_mask_header = spm_vol(group_mask_file);

%% One second-level model per GLM-RSA coefficient

for regressor_index = 1:numel(regressor_names)
    regressor_name = regressor_names{regressor_index};
    fprintf('\n========== %d/%d: %s ==========\n', ...
        regressor_index, numel(regressor_names), regressor_name)

    output_dir = fullfile(group_analysis_dir, ...
        num2str(regressor_index));
    prepare_output_directory(output_dir, overwrite_existing);

    scans = cell(numel(subjects), 1);
    source_files = cell(numel(subjects), 1);
    smoothed_files = cell(numel(subjects), 1);

    for subject_index = 1:numel(subjects)
        subject = subjects{subject_index};
        subject_analysis_dir = fullfile(derivatives_dir, ...
            ['sub-', subject], 'glm_model', glm_name, analysis_name);
        assert(isfolder(subject_analysis_dir), ...
            'Subject RSA directory not found: %s', subject_analysis_dir)

        source_file = fullfile(subject_analysis_dir, ...
            sprintf('searchlight_beta_%d.nii', regressor_index));
        smoothed_file = fullfile(subject_analysis_dir, ...
            sprintf('s_searchlight_beta_%d.nii', regressor_index));
        assert(isfile(source_file), ...
            'Searchlight image not found for sub-%s: %s', ...
            subject, source_file)

        if ~isfile(smoothed_file)
            assert(create_smoothed_if_missing, [ ...
                'Smoothed image not found for sub-%s: %s\n', ...
                'Run smoothing first or set ', ...
                'create_smoothed_if_missing=true.'], ...
                subject, smoothed_file)
            fprintf('Smoothing sub-%s: %s\n', subject, source_file)
            spm_smooth(source_file, smoothed_file, smooth_fwhm_mm);
            assert(isfile(smoothed_file), ...
                'SPM did not create the expected image: %s', ...
                smoothed_file)
        end

        assert_same_geometry(group_mask_header, ...
            spm_vol(smoothed_file), smoothed_file)

        source_files{subject_index} = source_file;
        smoothed_files{subject_index} = smoothed_file;
        scans{subject_index} = [smoothed_file, ',1'];
    end

    assert(numel(scans) == numel(subjects) && ...
        all(cellfun(@(x) ~isempty(x), scans)), ...
        'The second-level scan list is incomplete for regressor %d.', ...
        regressor_index)

    %% Model specification, estimation, and contrasts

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
        [regressor_name, ' > 0'];
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = ...
        [regressor_name, ' < 0'];
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.delete = 1;

    fprintf('Running RFX with %d subjects. Output: %s\n', ...
        numel(scans), output_dir)
    spm_jobman('run', matlabbatch);

    %% Reproducibility record

    settings_file = fullfile(output_dir, 'RFX_settings.mat');
    save(settings_file, 'subjects', 'glm_name', 'analysis_name', ...
        'regressor_name', 'regressor_index', 'source_files', ...
        'smoothed_files', 'scans', 'smooth_fwhm_mm', ...
        'group_mask_file', 'create_smoothed_if_missing');
end

%% Group manifest and corrected threshold images

fprintf('\nCompleted %d second-level RFX models in:\n%s\n', ...
    numel(regressor_names), group_analysis_dir)

regressor_index = (1:numel(regressor_names))';
regressor_name = string(regressor_names(:));
group_output_dir = arrayfun(@(x) string(fullfile( ...
    group_analysis_dir, num2str(x))), regressor_index);
rfx_manifest = table(regressor_index, regressor_name, group_output_dir);
writetable(rfx_manifest, fullfile(group_analysis_dir, ...
    'RFX_regressor_manifest.csv'));

run_threshold_RFX(group_analysis_dir, 10);

end

function prepare_output_directory(output_dir, overwrite_existing)

if isfolder(output_dir)
    contents = dir(output_dir);
    contents = contents(~ismember({contents.name}, {'.','..'}));
    if ~isempty(contents)
        assert(overwrite_existing, [ ...
            'RFX output directory is not empty: %s\n', ...
            'To replace it, review the directory and set ', ...
            'overwrite_existing=true explicitly.'], output_dir)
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
