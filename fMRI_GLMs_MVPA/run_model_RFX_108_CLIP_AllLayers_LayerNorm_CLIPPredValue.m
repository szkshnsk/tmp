function run_model_RFX_108_CLIP_AllLayers_LayerNorm_CLIPPredValue
% Second-level one-sample RFX analyses for
% run_mvpa_rsa008_CLIP_AllLayers_CLIPPredValue.
%
% Subject-level input mapping:
%   1: trunk_stem
%   2: trunk_stages_0
%   3: trunk_stages_1
%   4: trunk_stages_2
%   5: trunk_stages_3
%   6: finalFeatures_norm
%   7: CLIP-predicted subjective value (participant-specific out-of-fold)
%
% Each target is analysed with a second-level one-sample t-test. Missing
% smoothed maps are generated with a 4-mm FWHM kernel. Positive and
% negative contrasts are exported at p < 0.05, voxel-level FWE corrected,
% with an extent threshold of k = 10 voxels.

close all; clc;

%% Settings

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
analysis_name = 'rsa_108_CLIP_AllLayers_LayerNorm_CLIPPredValue';
result_labels = { ...
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm', ...
    'CLIP_predicted_subjective_value'};
model_types = [repmat("CLIP_layer", 6, 1); ...
    "predicted_subjective_value"];

smooth_fwhm_mm = [4 4 4];
create_smoothed_if_missing = true;
overwrite_existing = false;
resume_completed_models = true;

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
assert(exist('run_threshold_RFX', 'file') == 2, ...
    'run_threshold_RFX.m is not on the MATLAB path.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)
assert(isfile(group_mask_file), ...
    'Group mask not found: %s', group_mask_file)

if ~isfolder(group_analysis_dir), mkdir(group_analysis_dir); end

spm('Defaults', 'fMRI');
spm_jobman('initcfg');
group_mask_header = spm_vol(group_mask_file);

%% One second-level model per RSA target

num_targets = numel(result_labels);
group_output_dirs = cell(num_targets, 1);

for target_index = 1:num_targets
    result_label = result_labels{target_index};
    fprintf('\n========== Target %d/%d: %s ==========\n', ...
        target_index, num_targets, result_label)

    output_dir = fullfile(group_analysis_dir, num2str(target_index));
    group_output_dirs{target_index} = output_dir;

    if resume_completed_models && rfx_model_is_complete(output_dir)
        fprintf('Completed RFX model already exists; skipping estimation.\n')
        continue
    end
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

        validate_subject_output(subject_analysis_dir, target_index, ...
            result_label, model_types(target_index), num_targets, subject);

        source_file = fullfile(subject_analysis_dir, ...
            sprintf('searchlight_beta_%d.nii', target_index));
        smoothed_file = fullfile(subject_analysis_dir, ...
            sprintf('s_searchlight_beta_%d.nii', target_index));
        assert(isfile(source_file), ...
            'Searchlight image not found for sub-%s: %s', ...
            subject, source_file)

        if ~isfile(smoothed_file)
            assert(create_smoothed_if_missing, [ ...
                'Smoothed image not found for sub-%s: %s\n', ...
                'Run smoothing first or set ', ...
                'create_smoothed_if_missing=true.'], ...
                subject, smoothed_file)
            fprintf('Smoothing sub-%s, target %d: %s\n', ...
                subject, target_index, source_file)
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
        'The second-level scan list is incomplete for target %d.', ...
        target_index)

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

    contrast_prefix = result_label;
    if target_index <= 6
        contrast_prefix = ['CLIP_', result_label];
    end
    matlabbatch{3}.spm.stats.con.spmmat = {spm_mat_file};
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = ...
        [contrast_prefix, ' > 0'];
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = ...
        [contrast_prefix, ' < 0'];
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.delete = 1;

    fprintf('Running RFX with %d subjects. Output: %s\n', ...
        numel(scans), output_dir)
    spm_jobman('run', matlabbatch);

    %% Reproducibility record

    settings_file = fullfile(output_dir, 'RFX_settings.mat');
    model_type = model_types(target_index);
    save(settings_file, 'subjects', 'glm_name', 'analysis_name', ...
        'result_label', 'model_type', 'target_index', 'source_files', ...
        'smoothed_files', 'scans', 'smooth_fwhm_mm', ...
        'group_mask_file', 'create_smoothed_if_missing', ...
        'overwrite_existing', 'resume_completed_models');
end

%% Group manifest and corrected threshold images

target_index = (1:num_targets)';
result_label = string(result_labels(:));
model_type = model_types;
group_output_dir = string(group_output_dirs);
rfx_manifest = table(target_index, result_label, model_type, ...
    group_output_dir);
writetable(rfx_manifest, fullfile(group_analysis_dir, ...
    'RFX_model_manifest.csv'));

% run_threshold_RFX uses the standard regressor-manifest schema.
regressor_index = target_index;
regressor_name = result_label;
rfx_regressor_manifest = table(regressor_index, regressor_name, ...
    group_output_dir);
writetable(rfx_regressor_manifest, fullfile(group_analysis_dir, ...
    'RFX_regressor_manifest.csv'));

run_threshold_RFX(group_analysis_dir, 10);

fprintf('\nCompleted %d second-level RFX models in:\n%s\n', ...
    num_targets, group_analysis_dir)

end

function complete = rfx_model_is_complete(output_dir)

required_files = { ...
    'SPM.mat', ...
    'RFX_settings.mat', ...
    'con_0001.nii', ...
    'con_0002.nii', ...
    'spmT_0001.nii', ...
    'spmT_0002.nii'};
complete = isfolder(output_dir) && all(cellfun(@(name) ...
    isfile(fullfile(output_dir, name)), required_files));
if ~complete
    return
end

try
    loaded = load(fullfile(output_dir, 'SPM.mat'), 'SPM');
    complete = isfield(loaded, 'SPM') && ...
        isfield(loaded.SPM, 'xX') && ...
        isfield(loaded.SPM.xX, 'erdf') && loaded.SPM.xX.erdf > 0 && ...
        isfield(loaded.SPM, 'xCon') && numel(loaded.SPM.xCon) == 2;
catch
    complete = false;
end

end

function validate_subject_output(subject_analysis_dir, target_index, ...
        expected_label, expected_type, expected_num_targets, subject)

manifest_file = fullfile(subject_analysis_dir, 'model_manifest.csv');
settings_file = fullfile(subject_analysis_dir, 'RSA_settings.mat');
assert(isfile(manifest_file), ...
    'Model manifest not found for sub-%s: %s', subject, manifest_file)
assert(isfile(settings_file), ...
    'RSA settings not found for sub-%s: %s', subject, settings_file)

manifest = readtable(manifest_file, 'TextType', 'string', ...
    'Delimiter', ',', 'VariableNamingRule', 'preserve');
required_variables = {'output_index','result_label','model_type', ...
    'output_file'};
assert(all(ismember(required_variables, ...
    manifest.Properties.VariableNames)), ...
    'Required columns are missing from %s', manifest_file)
assert(height(manifest) == expected_num_targets, ...
    'Expected %d targets in %s, but found %d.', ...
    expected_num_targets, manifest_file, height(manifest))

row = manifest(manifest.output_index == target_index, :);
assert(height(row) == 1, ...
    'Target index %d is missing or duplicated in %s.', ...
    target_index, manifest_file)
assert(row.result_label == string(expected_label), ...
    ['Target %d mismatch for sub-%s. Expected %s, ', ...
    'but manifest contains %s.'], ...
    target_index, subject, expected_label, row.result_label)
assert(row.model_type == string(expected_type), ...
    ['Model type mismatch for target %d in sub-%s. Expected %s, ', ...
    'but manifest contains %s.'], ...
    target_index, subject, expected_type, row.model_type)

saved = load(settings_file, 'analysis_settings', ...
    'target_names', 'target_types', 'output_files');
required_fields = {'analysis_settings','target_names', ...
    'target_types','output_files'};
assert(all(isfield(saved, required_fields)), ...
    'Required variables are missing from %s.', settings_file)
assert(numel(saved.target_names) == expected_num_targets && ...
    numel(saved.target_types) == expected_num_targets && ...
    numel(saved.output_files) == expected_num_targets, ...
    'Unexpected target count in %s.', settings_file)
assert(string(saved.target_names(target_index)) == ...
    string(expected_label), ...
    'Target name mismatch in %s.', settings_file)
assert(string(saved.target_types(target_index)) == ...
    string(expected_type), ...
    'Target type mismatch in %s.', settings_file)
assert(isfield(saved.analysis_settings, 'fisher_z') && ...
    saved.analysis_settings.fisher_z, ...
    'Subject map is not documented as Fisher-z transformed: %s', ...
    settings_file)

expected_output = string(fullfile(subject_analysis_dir, ...
    sprintf('searchlight_beta_%d.nii', target_index)));
assert(string(row.output_file) == expected_output && ...
    string(saved.output_files(target_index)) == expected_output, ...
    'Output path mismatch for target %d in sub-%s.', ...
    target_index, subject)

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
