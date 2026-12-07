function run_mvpa_rsa000_SV_ROIs
% Subjective-value RSA within the recommended anatomical ROIs.
%
% Run run00_define_recommended_rois first. This script uses the retained
% ROIs in atlas/roi_recommended/roi_manifest.csv, intersects them with the
% subject GLM mask through the CoSMoMVPA dataset, and estimates a Spearman
% correlation between neural and subjective-value DSMs using cross-run
% trial pairs only.
%
% Subject-level outputs:
%   <derivatives>/sub-XXX/glm_model/glm_000_mvpa/rsa_000_SV_ROIs/
%       roi_rsa_SV_Spearman.csv
%       roi_rsa_SV_Spearman.mat
%
% Group-ready combined output:
%   results_000_SV_ROIs/roi_rsa_SV_all_subjects.csv/.mat

close all; clc;

%%%%% Settings %%%%%
subs_list = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
rsa_name = '000_SV_ROIs';

script_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(script_dir);
behavior_dir = fullfile(project_dir, 'data_behav');
fmri_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';

roi_dir = fullfile(script_dir, 'atlas', 'roi_recommended');
roi_manifest_fn = fullfile(roi_dir, 'roi_manifest.csv');
roi_settings_fn = fullfile(roi_dir, 'roi_settings.mat');
roi_mask_dir = fullfile(roi_dir, 'common_masks');

group_output_dir = fullfile(script_dir, 'results_000_SV_ROIs');
if ~exist(group_output_dir, 'dir'), mkdir(group_output_dir); end

assert(exist('spm_vol', 'file') == 2, ...
    'SPM is not on the MATLAB path.')
assert(exist('cosmo_fmri_dataset', 'file') == 2, ...
    'CoSMoMVPA is not on the MATLAB path.')
assert(exist('cosmo_target_dsm_corr_measure', 'file') == 2, ...
    'CoSMoMVPA RSA functions are not on the MATLAB path.')
assert(exist('pdist', 'file') == 2, ...
    'Statistics and Machine Learning Toolbox is required for pdist.')

assert(isfile(roi_manifest_fn), ...
    'ROI manifest not found: %s\nRun run00_define_recommended_rois first.', ...
    roi_manifest_fn)
assert(isfile(roi_settings_fn), ...
    'ROI settings not found: %s\nRun run00_define_recommended_rois first.', ...
    roi_settings_fn)

roi_manifest = readtable(roi_manifest_fn, 'TextType', 'string');
required_vars = {'roi_index','roi','atlas','family','hemisphere', ...
    'stage','nvox_common'};
assert(all(ismember(required_vars, roi_manifest.Properties.VariableNames)), ...
    'ROI manifest does not contain all required columns: %s', roi_manifest_fn)

roi_settings = load(roi_settings_fn, 'min_voxels', 'min_coverage');
assert(all(isfield(roi_settings, {'min_voxels','min_coverage'})), ...
    'min_voxels or min_coverage is missing from %s', roi_settings_fn)
min_voxels = roi_settings.min_voxels;
min_coverage = roi_settings.min_coverage;

% The first version of the ROI-definition script retained tiny Wang ROIs.
% Refuse that stale manifest rather than silently analysing invalid masks.
bad_manifest = roi_manifest.nvox_common < min_voxels;
assert(~any(bad_manifest), [ ...
    'The ROI manifest contains %d ROI(s) below min_voxels=%d. ', ...
    'Rerun the updated run00_define_recommended_rois, then rerun this script.'], ...
    nnz(bad_manifest), min_voxels)

num_roi = height(roi_manifest);
roi_mask_fns = strings(num_roi, 1);
for i = 1:num_roi
    roi_mask_fns(i) = fullfile(roi_mask_dir, roi_manifest.roi(i) + ".nii");
end
assert(all(isfile(roi_mask_fns)), ...
    'One or more ROI mask files listed by the manifest are missing.')

%%%%% RSA measure: same settings as run_mvpa_rsa000_SV %%%%%
measure = @cosmo_target_dsm_corr_measure;
measure_args = struct();
measure_args.metric = 'correlation';
measure_args.type = 'Spearman';
measure_args.center_data = true;

analysis_settings = struct( ...
    'neural_dsm_metric', measure_args.metric, ...
    'model_correlation', measure_args.type, ...
    'center_data', measure_args.center_data, ...
    'pair_selection', 'cross-run only', ...
    'model_dsm', 'Euclidean distance in subjective value', ...
    'fisher_z', true);

all_results = table();

%%%%% Run ROI RSA within each subject %%%%%
for s = 1:numel(subs_list)
    subs = subs_list{s};
    fprintf('\n********** sub-%s **********\n', subs)

    dir_sub = fullfile(fmri_dir, ['sub-', subs], ...
        'glm_model', glm_name);
    dir_save = fullfile(dir_sub, ['rsa_', rsa_name]);
    if ~exist(dir_save, 'dir'), mkdir(dir_save); end

    spm_fn = fullfile(dir_sub, 'SPM.mat');
    mask_fn = fullfile(dir_sub, 'mask.nii');
    assert(isfile(spm_fn), 'SPM.mat not found: %s', spm_fn)
    assert(isfile(mask_fn), 'Subject mask not found: %s', mask_fn)

    spm_data = load(spm_fn, 'SPM');
    SPM = spm_data.SPM;
    num_runs = numel(SPM.Sess);

    % Select only the trial-wise image regressors and resolve beta paths
    % from the actual subject directory (SPM.swd may point to an old disk).
    idx_beta = ~cellfun('isempty', regexp(SPM.xX.name, ...
        'Sn\(\d+\)\s+Image_.*\*bf\(1\)$'));
    beta_fns = fullfile(dir_sub, {SPM.Vbeta(idx_beta).fname})';
    assert(~isempty(beta_fns), 'No image beta files found in %s', spm_fn)
    assert(all(isfile(beta_fns)), ...
        'One or more image beta files are missing for sub-%s.', subs)

    % Read subjective value and run labels in the same order as the GLM
    % image regressors.
    target_SV = [];
    chunks = [];
    for r = 1:num_runs
        behavior_fn = fullfile(behavior_dir, ['sub_', subs], ...
            ['sub_', subs, '_run_', num2str(r), '.csv']);
        assert(isfile(behavior_fn), ...
            'Behavior file not found: %s', behavior_fn)
        behavior = readtable(behavior_fn);
        assert(ismember('RatingValue', behavior.Properties.VariableNames), ...
            'RatingValue is missing from %s', behavior_fn)

        target_SV = [target_SV; behavior.RatingValue]; %#ok<AGROW>
        chunks = [chunks; r * ones(height(behavior), 1)]; %#ok<AGROW>
    end

    assert(numel(beta_fns) == numel(target_SV), [ ...
        'Number of image beta files (%d) does not match behavioral ', ...
        'trials (%d) for sub-%s.'], ...
        numel(beta_fns), numel(target_SV), subs)

    % A zero rating is the missing-value convention used by the original
    % script; also reject non-finite values explicitly.
    idx_missing = target_SV == 0 | ~isfinite(target_SV);
    idx_valid = ~idx_missing;
    beta_fns = beta_fns(idx_valid);
    target_SV = target_SV(idx_valid);
    chunks = chunks(idx_valid);
    assert(numel(target_SV) >= 3, ...
        'Too few valid trials remain for sub-%s.', subs)
    assert(numel(unique(chunks)) >= 2, ...
        'At least two runs are required for cross-run RSA in sub-%s.', subs)

    % Load the subject dataset once, then slice its feature dimension for
    % every ROI. This is substantially faster than rereading every beta for
    % every ROI.
    ds_cell = cell(numel(beta_fns), 1);
    for k = 1:numel(beta_fns)
        ds_cell{k} = cosmo_fmri_dataset(beta_fns{k}, 'mask', mask_fn);
    end
    ds = cosmo_stack(ds_cell, 1);
    ds.sa.targets = (1:numel(beta_fns))';
    ds.sa.chunks = chunks;
    ds = cosmo_remove_useless_data(ds);
    cosmo_check_dataset(ds);

    assert(all(isfield(ds.fa, {'i','j','k'})), ...
        'Dataset does not contain voxel indices ds.fa.i/j/k.')
    V_subject_mask = spm_vol(mask_fn);
    assert(all(ds.fa.i >= 1 & ds.fa.i <= V_subject_mask.dim(1)) && ...
        all(ds.fa.j >= 1 & ds.fa.j <= V_subject_mask.dim(2)) && ...
        all(ds.fa.k >= 1 & ds.fa.k <= V_subject_mask.dim(3)), ...
        'Dataset voxel indices fall outside the subject-mask dimensions.')
    ds_linear_idx = sub2ind(V_subject_mask.dim, ...
        ds.fa.i, ds.fa.j, ds.fa.k);

    % Target DSM: Euclidean subjective-value distance, excluding all
    % within-run pairs exactly as in run_mvpa_rsa000_SV.
    run_mat = squareform(pdist(chunks(:), 'hamming'));
    n_trials = size(run_mat, 1);
    target_dsm = squareform(pdist(target_SV(:), 'euclidean'));
    target_dsm(run_mat == 0) = NaN;
    target_dsm(1:n_trials+1:end) = 0;
    measure_args.target_dsm = target_dsm;

    roi_result = roi_manifest(:, required_vars);
    roi_result.subject = repmat(string(subs), num_roi, 1);
    roi_result = roi_result(:, [end, 1:end-1]);
    roi_result.nvox_subject = zeros(num_roi, 1);
    roi_result.coverage = zeros(num_roi, 1);
    roi_result.usable = false(num_roi, 1);
    roi_result.rho_SV_Spearman = NaN(num_roi, 1);
    roi_result.z_SV_Spearman = NaN(num_roi, 1);

    for roi_i = 1:num_roi
        roi_mask_fn = char(roi_mask_fns(roi_i));
        V_roi = spm_vol(roi_mask_fn);
        assert_same_geometry(V_subject_mask, V_roi, roi_mask_fn)
        Y_roi = spm_read_vols(V_roi) > 0;
        feature_selector = Y_roi(ds_linear_idx);
        nvox_subject = nnz(feature_selector);
        roi_result.nvox_subject(roi_i) = nvox_subject;
        roi_result.coverage(roi_i) = ...
            nvox_subject / roi_manifest.nvox_common(roi_i);

        fprintf('ROI %3d/%3d %-35s: %d voxels', ...
            roi_i, num_roi, char(roi_manifest.roi(roi_i)), nvox_subject)

        if nvox_subject < min_voxels || ...
                roi_result.coverage(roi_i) < min_coverage
            fprintf(' -- skipped (minimum %d voxels and %.0f%% coverage)\n', ...
                min_voxels, 100 * min_coverage)
            continue
        end

        ds_roi = cosmo_slice(ds, find(feature_selector), 2);
        cosmo_check_dataset(ds_roi);
        ds_rsa = measure(ds_roi, measure_args);
        rho = ds_rsa.samples(1);

        roi_result.usable(roi_i) = isfinite(rho);
        roi_result.rho_SV_Spearman(roi_i) = rho;
        if isfinite(rho)
            rho_clipped = max(min(rho, 1-eps), -1+eps);
            roi_result.z_SV_Spearman(roi_i) = atanh(rho_clipped);
            fprintf(', rho = %.4f, z = %.4f\n', ...
                rho, roi_result.z_SV_Spearman(roi_i))
        else
            fprintf(', rho is not finite -- marked unusable\n')
        end
    end

    subject_csv = fullfile(dir_save, 'roi_rsa_SV_Spearman.csv');
    subject_mat = fullfile(dir_save, 'roi_rsa_SV_Spearman.mat');
    writetable(roi_result, subject_csv);
    save(subject_mat, 'roi_result', 'target_dsm', 'target_SV', ...
        'chunks', 'measure_args', 'roi_manifest_fn', 'roi_settings_fn', ...
        'min_voxels', 'min_coverage', 'analysis_settings');

    if isempty(all_results)
        all_results = roi_result;
    else
        all_results = [all_results; roi_result]; %#ok<AGROW>
    end
end

%%%%% Save one group-ready long-format table %%%%%
group_csv = fullfile(group_output_dir, ...
    'roi_rsa_SV_all_subjects.csv');
group_mat = fullfile(group_output_dir, ...
    'roi_rsa_SV_all_subjects.mat');
writetable(all_results, group_csv);
save(group_mat, 'all_results', 'roi_manifest', 'subs_list', ...
    'glm_name', 'rsa_name', 'min_voxels', 'min_coverage', ...
    'analysis_settings');

fprintf('\nCompleted ROI RSA for %d subjects and %d ROIs.\n', ...
    numel(subs_list), num_roi)
fprintf('Combined results: %s\n', group_csv)

end

function assert_same_geometry(V_ref, V_other, other_fn)

same_dim = isequal(V_ref.dim, V_other.dim);
same_mat = max(abs(V_ref.mat(:) - V_other.mat(:))) < 1e-4;
assert(same_dim && same_mat, ...
    'ROI geometry does not match the subject mask: %s', other_fn)

end
