function run_model_RFX_104_CLIP_AllLayers_LayerNorm
% RFX analyses for run_mvpa_rsa104_CLIP_AllLayers_LayerNorm.
%
% Subject-level input mapping:
%   1: trunk_stem
%   2: trunk_stages_0
%   3: trunk_stages_1
%   4: trunk_stages_2
%   5: trunk_stages_3
%   6: finalFeatures_norm
%
% For each layer, this script:
%   1. validates the subject-level layer manifest and searchlight map;
%   2. creates a 4-mm FWHM smoothed map when it is missing;
%   3. specifies and estimates a second-level one-sample t-test;
%   4. creates positive and negative group-level t-contrasts;
%   5. exports maps thresholded at p < 0.05, voxel-level FWE corrected,
%      with an extent threshold of k = 10 voxels.
%
% Output:
%   <script_dir>/glm_000_mvpa/rsa_004_CLIP_AllLayers/1 ... /6

%% Settings

subs_list = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);

model_name = 'glm_000_mvpa';
analysis_name = 'rsa_104_CLIP_AllLayers_LayerNorm';
layer_names = { ...
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm'};

smooth_fwhm_mm = [4 4 4];
create_smoothed_if_missing = true;
overwrite_existing = false;

script_dir = fileparts(mfilename('fullpath'));
fmri_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';
group_model_dir = fullfile(script_dir, model_name);
group_mask_fn = fullfile(group_model_dir, 'group_mask.nii');
group_analysis_dir = fullfile(group_model_dir, analysis_name);

%% Validate software and shared inputs

assert(exist('spm', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(exist('spm_jobman', 'file') == 2, ...
    'SPM job manager is not on the MATLAB path.')
assert(exist('spm_smooth', 'file') == 2, ...
    'SPM smoothing function is not on the MATLAB path.')
assert(isfolder(fmri_dir), 'Derivatives directory not found: %s', fmri_dir)
assert(isfile(group_mask_fn), 'Group mask not found: %s', group_mask_fn)

if ~exist(group_analysis_dir, 'dir'), mkdir(group_analysis_dir); end

spm('Defaults', 'fMRI');
spm_jobman('initcfg');
V_group_mask = spm_vol(group_mask_fn);

%% Run one second-level model for each CLIP layer

num_layers = numel(layer_names);
group_output_dirs = cell(num_layers, 1);

for layer_index = 1:num_layers
    layer_name = layer_names{layer_index};
    fprintf('\n========== Layer %d/%d: %s ==========\n', ...
        layer_index, num_layers, layer_name)

    output_dir = fullfile(group_analysis_dir, num2str(layer_index));
    prepare_output_directory(output_dir, overwrite_existing);
    group_output_dirs{layer_index} = output_dir;

    source_files = cell(numel(subs_list), 1);
    smoothed_files = cell(numel(subs_list), 1);
    scans = cell(numel(subs_list), 1);

    for subject_index = 1:numel(subs_list)
        subject = subs_list{subject_index};
        subject_analysis_dir = fullfile(fmri_dir, ['sub-', subject], ...
            'glm_model', model_name, analysis_name);
        assert(isfolder(subject_analysis_dir), ...
            'Subject RSA directory not found: %s', subject_analysis_dir)

        validate_layer_manifest(subject_analysis_dir, ...
            layer_index, layer_name, num_layers, subject)

        source_fn = fullfile(subject_analysis_dir, ...
            sprintf('searchlight_beta_%d.nii', layer_index));
        smoothed_fn = fullfile(subject_analysis_dir, ...
            sprintf('s_searchlight_beta_%d.nii', layer_index));
        assert(isfile(source_fn), ...
            'Searchlight image not found for sub-%s: %s', ...
            subject, source_fn)

        if ~isfile(smoothed_fn)
            assert(create_smoothed_if_missing, [ ...
                'Smoothed image not found for sub-%s: %s\n', ...
                'Run smoothing first or set ', ...
                'create_smoothed_if_missing=true.'], ...
                subject, smoothed_fn)
            fprintf('Smoothing sub-%s, layer %d: %s\n', ...
                subject, layer_index, source_fn)
            spm_smooth(source_fn, smoothed_fn, smooth_fwhm_mm);
            assert(isfile(smoothed_fn), ...
                'SPM did not create the expected image: %s', smoothed_fn)
        end

        assert_same_geometry(V_group_mask, spm_vol(smoothed_fn), smoothed_fn)

        source_files{subject_index} = source_fn;
        smoothed_files{subject_index} = smoothed_fn;
        scans{subject_index} = [smoothed_fn, ',1'];
    end

    assert(numel(scans) == numel(subs_list) && ...
        all(cellfun(@(x) ~isempty(x), scans)), ...
        'The second-level scan list is incomplete for layer %d.', ...
        layer_index)

    %% Model specification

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
        {[group_mask_fn, ',1']};
    matlabbatch{1}.spm.stats.factorial_design.globalc.g_omit = 1;
    matlabbatch{1}.spm.stats.factorial_design.globalm.gmsca.gmsca_no = 1;
    matlabbatch{1}.spm.stats.factorial_design.globalm.glonorm = 1;

    %% Model estimation

    spm_mat_fn = fullfile(output_dir, 'SPM.mat');
    matlabbatch{2}.spm.stats.fmri_est.spmmat = {spm_mat_fn};
    matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
    matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

    %% Positive and negative group effects

    contrast_prefix = ['CLIP_', layer_name];
    matlabbatch{3}.spm.stats.con.spmmat = {spm_mat_fn};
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

    %% Save exact inputs and settings

    settings_fn = fullfile(output_dir, 'RFX_settings.mat');
    save(settings_fn, 'subs_list', 'model_name', 'analysis_name', ...
        'layer_name', 'layer_index', 'source_files', 'smoothed_files', ...
        'scans', 'smooth_fwhm_mm', 'group_mask_fn', ...
        'create_smoothed_if_missing', 'overwrite_existing');
end

%% Save group-level layer mapping

layer_index = (1:num_layers)';
layer_name = string(layer_names(:));
group_output_dir = string(group_output_dirs);
group_manifest = table(layer_index, layer_name, group_output_dir);
writetable(group_manifest, fullfile(group_analysis_dir, ...
    'RFX_layer_manifest.csv'));

% Export thresholded positive and negative SPM{t} images for all layers.
run_threshold_RFX(group_analysis_dir, 10)

fprintf('\nCompleted %d second-level RFX models in:\n%s\n', ...
    num_layers, group_analysis_dir)

end

function validate_layer_manifest(subject_analysis_dir, layer_index, ...
    expected_layer_name, expected_num_layers, subject)

manifest_fn = fullfile(subject_analysis_dir, 'layer_manifest.csv');
assert(isfile(manifest_fn), ...
    'Layer manifest not found for sub-%s: %s', subject, manifest_fn)

% Delimiter must be explicit because output_file contains many '/' symbols,
% which can confuse MATLAB's automatic delimiter detection.
manifest = readtable(manifest_fn, 'TextType', 'string', ...
    'Delimiter', ',', 'VariableNamingRule', 'preserve');
required_vars = {'layer_index','layer_name'};
assert(all(ismember(required_vars, manifest.Properties.VariableNames)), ...
    'Required columns are missing from %s', manifest_fn)
assert(height(manifest) == expected_num_layers, ...
    'Unexpected number of layers in %s', manifest_fn)

row = manifest(manifest.layer_index == layer_index, :);
assert(height(row) == 1, ...
    'Layer index %d is missing or duplicated in %s', ...
    layer_index, manifest_fn)
assert(row.layer_name == string(expected_layer_name), ...
    ['Layer %d mismatch for sub-%s. Expected %s, ', ...
    'but manifest contains %s.'], ...
    layer_index, subject, expected_layer_name, row.layer_name)

end

function prepare_output_directory(output_dir, overwrite_existing)

if isfolder(output_dir)
    contents = dir(output_dir);
    contents = contents(~ismember({contents.name}, {'.','..'}));
    if ~isempty(contents)
        assert(overwrite_existing, [ ...
            'RFX output directory is not empty: %s\n', ...
            'To replace it, inspect the directory and set ', ...
            'overwrite_existing=true explicitly.'], output_dir)
        rmdir(output_dir, 's');
        mkdir(output_dir);
    end
else
    mkdir(output_dir);
end

end

function assert_same_geometry(V_reference, V_other, other_fn)

same_dimensions = isequal(V_reference.dim, V_other.dim);
same_affine = max(abs(V_reference.mat(:) - V_other.mat(:))) < 1e-4;
assert(same_dimensions && same_affine, ...
    'Image geometry does not match the group mask: %s', other_fn)

end
