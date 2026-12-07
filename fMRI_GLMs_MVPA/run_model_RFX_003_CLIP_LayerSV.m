function run_model_RFX_003_CLIP_LayerSV
% Second-level one-sample t-tests for searchlight RSA maps.
%
% This configuration analyses the four outputs from
% run_mvpa_rsa003_CLIP_LayerSV:
%   1: CLIP trunk_stem
%   2: CLIP trunk_stages_2
%   3: CLIP finalFeatures_norm
%   4: subjective value
%
% Missing smoothed maps are generated from searchlight_beta_*.nii using a
% 4-mm FWHM kernel. Existing second-level models are never deleted unless
% overwrite_existing is explicitly changed to true below. Positive and
% negative contrasts are exported at voxel-level FWE p < 0.05, k = 10.

close all; clc;

%%%%% Settings %%%%%
subs_list = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);

model_name = 'glm_000_mvpa';
analysis_name = 'rsa_003_CLIP_LayerSV';
regressor_names = { ...
    'CLIP_trunk_stem', ...
    'CLIP_trunk_stages_2', ...
    'CLIP_finalFeatures_norm', ...
    'subjective_value'};

smooth_fwhm_mm = [4 4 4];
create_smoothed_if_missing = true;
overwrite_existing = false;

script_dir = fileparts(mfilename('fullpath'));
fmri_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';
group_model_dir = fullfile(script_dir, model_name);
group_mask_fn = fullfile(group_model_dir, 'group_mask.nii');
group_analysis_dir = fullfile(group_model_dir, analysis_name);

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

%%%%% One second-level model per RSA regressor %%%%%
for v = 1:numel(regressor_names)
    fprintf('\n========== %d/%d: %s ==========\n', ...
        v, numel(regressor_names), regressor_names{v})

    output_dir = fullfile(group_analysis_dir, num2str(v));
    prepare_output_directory(output_dir, overwrite_existing);

    scans_store = cell(numel(subs_list), 1);
    source_files = cell(numel(subs_list), 1);
    smoothed_files = cell(numel(subs_list), 1);

    for i = 1:numel(subs_list)
        subs = subs_list{i};
        subject_analysis_dir = fullfile(fmri_dir, ['sub-', subs], ...
            'glm_model', model_name, analysis_name);
        assert(isfolder(subject_analysis_dir), ...
            'Subject RSA directory not found: %s', subject_analysis_dir)

        source_fn = fullfile(subject_analysis_dir, ...
            sprintf('searchlight_beta_%d.nii', v));
        smoothed_fn = fullfile(subject_analysis_dir, ...
            sprintf('s_searchlight_beta_%d.nii', v));

        assert(isfile(source_fn), ...
            'Searchlight image not found for sub-%s: %s', subs, source_fn)

        if ~isfile(smoothed_fn)
            assert(create_smoothed_if_missing, [ ...
                'Smoothed image not found for sub-%s: %s\n', ...
                'Run smoothing first or set create_smoothed_if_missing=true.'], ...
                subs, smoothed_fn)
            fprintf('Smoothing sub-%s: %s\n', subs, source_fn)
            spm_smooth(source_fn, smoothed_fn, smooth_fwhm_mm);
            assert(isfile(smoothed_fn), ...
                'SPM did not create the expected image: %s', smoothed_fn)
        end

        assert_same_geometry(V_group_mask, spm_vol(smoothed_fn), smoothed_fn)

        source_files{i} = source_fn;
        smoothed_files{i} = smoothed_fn;
        scans_store{i} = [smoothed_fn, ',1'];
    end

    assert(numel(scans_store) == numel(subs_list) && ...
        all(cellfun(@(x) ~isempty(x), scans_store)), ...
        'The second-level scan list is incomplete for regressor %d.', v)

    %%%%% Model specification %%%%%
    clear matlabbatch
    matlabbatch{1}.spm.stats.factorial_design.dir = {output_dir};
    matlabbatch{1}.spm.stats.factorial_design.des.t1.scans = scans_store;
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

    %%%%% Model estimation %%%%%
    spm_mat_fn = fullfile(output_dir, 'SPM.mat');
    matlabbatch{2}.spm.stats.fmri_est.spmmat = {spm_mat_fn};
    matlabbatch{2}.spm.stats.fmri_est.write_residuals = 0;
    matlabbatch{2}.spm.stats.fmri_est.method.Classical = 1;

    %%%%% Positive and negative group effects %%%%%
    matlabbatch{3}.spm.stats.con.spmmat = {spm_mat_fn};
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.name = ...
        [regressor_names{v}, ' > 0'];
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.weights = 1;
    matlabbatch{3}.spm.stats.con.consess{1}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.name = ...
        [regressor_names{v}, ' < 0'];
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.weights = -1;
    matlabbatch{3}.spm.stats.con.consess{2}.tcon.sessrep = 'none';
    matlabbatch{3}.spm.stats.con.delete = 1;

    fprintf('Running RFX with %d subjects. Output: %s\n', ...
        numel(scans_store), output_dir)
    spm_jobman('run', matlabbatch);

    % Save the exact inputs and settings used for reproducibility.
    settings_fn = fullfile(output_dir, 'RFX_settings.mat');
    regressor_name = regressor_names{v};
    regressor_index = v;
    save(settings_fn, 'subs_list', 'model_name', 'analysis_name', ...
        'regressor_name', 'regressor_index', 'source_files', ...
        'smoothed_files', 'scans_store', 'smooth_fwhm_mm', ...
        'group_mask_fn');
end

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

function assert_same_geometry(V_ref, V_other, other_fn)

same_dim = isequal(V_ref.dim, V_other.dim);
same_mat = max(abs(V_ref.mat(:) - V_other.mat(:))) < 1e-4;
assert(same_dim && same_mat, ...
    'Image geometry does not match the group mask: %s', other_fn)

end
