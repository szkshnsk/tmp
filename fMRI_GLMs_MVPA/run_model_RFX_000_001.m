function run_model_RFX_000_001
% Second-level one-sample RFX analyses for single-map RSA outputs.
%
% Run this after the four corresponding subject-level analyses:
%   rsa_000_SV
%   rsa_001_CLIP
%   rsa_001_CONV
%   rsa_001_CLIP_partialCONV
%
% Missing 4-mm FWHM smoothed maps are generated automatically. Each group
% model contains positive and negative one-sample t-contrasts. Both
% contrasts are exported at p < 0.05, voxel-level FWE corrected, k = 10.

close all
clc

%% Settings

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
model_name = 'glm_000_mvpa';
analyses = struct( ...
    'name', { ...
        'rsa_000_SV', ...
        'rsa_001_CLIP', ...
        'rsa_001_CONV', ...
        'rsa_001_CLIP_partialCONV'}, ...
    'result_label', { ...
        'SV', ...
        'CLIP', ...
        'CONV', ...
        'CLIP_partialCONV'});

smooth_fwhm_mm = [4 4 4];
overwrite_existing = false;
resume_completed_models = true;

script_dir = fileparts(mfilename('fullpath'));
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';
group_model_dir = fullfile(script_dir, model_name);
group_mask_fn = fullfile(group_model_dir, 'group_mask.nii');

assert(exist('spm', 'file') == 2, 'SPM is not on the MATLAB path.')
assert(exist('spm_jobman', 'file') == 2, ...
    'SPM job manager is not on the MATLAB path.')
assert(exist('spm_smooth', 'file') == 2, ...
    'SPM smoothing function is not on the MATLAB path.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)
assert(isfile(group_mask_fn), 'Group mask not found: %s', group_mask_fn)

spm('Defaults', 'fMRI');
spm_jobman('initcfg');
V_group_mask = spm_vol(group_mask_fn);

%% One group model for each analysis

analysis_name_col = strings(numel(analyses), 1);
result_label_col = strings(numel(analyses), 1);
group_output_dir_col = strings(numel(analyses), 1);

for analysis_index = 1:numel(analyses)
    analysis_name = analyses(analysis_index).name;
    result_label = analyses(analysis_index).result_label;
    group_analysis_dir = fullfile(group_model_dir, analysis_name);
    output_dir = fullfile(group_analysis_dir, '1');
    if ~isfolder(group_analysis_dir), mkdir(group_analysis_dir); end

    % Preserve reviewed RFX models that are already complete. This allows
    % the combined entry point to resume at a missing later analysis (for
    % example, newly recomputed CONV and CLIP_partialCONV) without
    % overwriting the unaffected SV and CLIP group models.
    if resume_completed_models && rfx_model_is_complete( ...
            output_dir, analysis_name, result_label)
        fprintf('RFX already complete; skipping: %s\n', analysis_name)
        analysis_name_col(analysis_index) = string(analysis_name);
        result_label_col(analysis_index) = string(result_label);
        group_output_dir_col(analysis_index) = string(output_dir);
        manifest = table(1, string(result_label), string(output_dir), ...
            'VariableNames', {'regressor_index','regressor_name', ...
            'group_output_dir'});
        writetable(manifest, fullfile(group_analysis_dir, ...
            'RFX_regressor_manifest.csv'));
        continue
    end

    prepare_output_directory(output_dir, overwrite_existing)

    source_files = strings(numel(subjects), 1);
    smoothed_files = strings(numel(subjects), 1);
    scans = cell(numel(subjects), 1);

    for subject_index = 1:numel(subjects)
        subject = subjects{subject_index};
        subject_analysis_dir = fullfile(derivatives_dir, ...
            ['sub-', subject], 'glm_model', model_name, analysis_name);
        manifest_fn = fullfile(subject_analysis_dir, 'model_manifest.csv');
        source_fn = fullfile(subject_analysis_dir, ...
            'searchlight_beta_1.nii');
        smoothed_fn = fullfile(subject_analysis_dir, ...
            's_searchlight_beta_1.nii');

        assert(isfile(manifest_fn), ...
            'Model manifest not found: %s', manifest_fn)
        manifest = readtable(manifest_fn, 'TextType', 'string', ...
            'Delimiter', ',', 'VariableNamingRule', 'preserve');
        required_vars = {'output_index','result_label','output_file'};
        assert(height(manifest) == 1 && all(ismember(required_vars, ...
            manifest.Properties.VariableNames)), ...
            'Invalid model manifest: %s', manifest_fn)
        assert(manifest.output_index(1) == 1 && ...
            manifest.result_label(1) == string(result_label) && ...
            manifest.output_file(1) == string(source_fn), ...
            'Model manifest does not match the expected output: %s', ...
            manifest_fn)
        assert(isfile(source_fn), 'Searchlight map not found: %s', source_fn)

        if ~isfile(smoothed_fn)
            fprintf('Smoothing sub-%s, %s\n', subject, analysis_name)
            spm_smooth(source_fn, smoothed_fn, smooth_fwhm_mm);
        end
        assert(isfile(smoothed_fn), ...
            'Smoothed map was not created: %s', smoothed_fn)
        assert_same_geometry(V_group_mask, spm_vol(smoothed_fn), smoothed_fn)

        source_files(subject_index) = string(source_fn);
        smoothed_files(subject_index) = string(smoothed_fn);
        scans{subject_index} = [smoothed_fn, ',1'];
    end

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

    spm_mat_fn = fullfile(output_dir, 'SPM.mat');
    matlabbatch{2}.spm.stats.fmri_est.spmmat = {spm_mat_fn};
    matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
    matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

    matlabbatch{3}.spm.stats.con.spmmat = {spm_mat_fn};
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
        analysis_name, numel(subjects))
    spm_jobman('run', matlabbatch);

    save(fullfile(output_dir, 'RFX_settings.mat'), ...
        'subjects', 'model_name', 'analysis_name', 'result_label', ...
        'source_files', 'smoothed_files', 'scans', ...
        'smooth_fwhm_mm', 'group_mask_fn');

    analysis_name_col(analysis_index) = string(analysis_name);
    result_label_col(analysis_index) = string(result_label);
    group_output_dir_col(analysis_index) = string(output_dir);
    manifest = table(1, string(result_label), string(output_dir), ...
        'VariableNames', {'regressor_index','regressor_name', ...
        'group_output_dir'});
    writetable(manifest, fullfile(group_analysis_dir, ...
        'RFX_regressor_manifest.csv'));
    run_threshold_RFX(group_analysis_dir, 10);
end

RFX_analysis_manifest = table(analysis_name_col, result_label_col, ...
    group_output_dir_col, 'VariableNames', ...
    {'analysis_name','result_label','group_output_dir'});
writetable(RFX_analysis_manifest, fullfile(group_model_dir, ...
    'RFX_000_001_manifest.csv'));

fprintf('\nCompleted %d RFX analyses.\n', numel(analyses))

end

function complete = rfx_model_is_complete(output_dir, analysis_name, ...
        result_label)

required_files = { ...
    'SPM.mat', ...
    'RFX_settings.mat', ...
    'beta_0001.nii', ...
    'con_0001.nii', ...
    'con_0002.nii', ...
    'spmT_0001.nii', ...
    'spmT_0002.nii', ...
    'spmT_0001_voxelFWE_p05_k10.nii', ...
    'spmT_0002_voxelFWE_p05_k10.nii'};
complete = isfolder(output_dir) && all(cellfun(@(name) ...
    isfile(fullfile(output_dir, name)), required_files));
if ~complete
    return
end

try
    settings = load(fullfile(output_dir, 'RFX_settings.mat'), ...
        'analysis_name', 'result_label');
    complete = isfield(settings, 'analysis_name') && ...
        isfield(settings, 'result_label') && ...
        string(settings.analysis_name) == string(analysis_name) && ...
        string(settings.result_label) == string(result_label);

    if complete
        loaded_spm = load(fullfile(output_dir, 'SPM.mat'), 'SPM');
        contrast_names = string({loaded_spm.SPM.xCon.name});
        complete = numel(contrast_names) >= 2 && ...
            contrast_names(1) == string(result_label) + " > 0" && ...
            contrast_names(2) == string(result_label) + " < 0";
    end
catch
    complete = false;
end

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

function assert_same_geometry(V_reference, V_other, other_fn)

same_dimensions = isequal(V_reference.dim, V_other.dim);
same_affine = max(abs(V_reference.mat(:) - V_other.mat(:))) < 1e-4;
assert(same_dimensions && same_affine, ...
    'Image geometry does not match the group mask: %s', other_fn)

end
