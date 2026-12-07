function run_mvpa_rsa001_model_ROIs(model_key)
% Shared ROI-RSA engine for CLIP, ConvNeXt, and partial CLIP RSA.
%
% MODEL_KEY:
%   'CLIP'              CLIP final-feature DSM
%   'CONV'              ConvNeXt final-feature DSM
%   'CLIP_partialCONV'  CLIP DSM controlling for the ConvNeXt DSM
%
% Run run00_define_recommended_rois before calling this function.

close all; clc;

%%%%% Analysis specification %%%%%
spec = make_model_spec(model_key);
subs_list = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';

script_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(script_dir);
feature_dir = fullfile(project_dir, 'behav_DNN', ...
    'results_002_extractActivation');
behavior_dir = fullfile(project_dir, 'data_behav');
fmri_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';

roi_dir = fullfile(script_dir, 'atlas', 'roi_recommended');
roi_manifest_fn = fullfile(roi_dir, 'roi_manifest.csv');
roi_settings_fn = fullfile(roi_dir, 'roi_settings.mat');
roi_mask_dir = fullfile(roi_dir, 'common_masks');

group_output_dir = fullfile(script_dir, ['results_', spec.rsa_name]);
if ~exist(group_output_dir, 'dir'), mkdir(group_output_dir); end

assert(exist('spm_vol', 'file') == 2, ...
    'SPM is not on the MATLAB path.')
assert(exist('cosmo_fmri_dataset', 'file') == 2, ...
    'CoSMoMVPA is not on the MATLAB path.')
assert(exist('cosmo_target_dsm_corr_measure', 'file') == 2, ...
    'CoSMoMVPA RSA functions are not on the MATLAB path.')
assert(exist('pdist', 'file') == 2, ...
    'Statistics and Machine Learning Toolbox is required for pdist.')

%%%%% Recommended ROI definition %%%%%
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

bad_manifest = roi_manifest.nvox_common < min_voxels;
assert(~any(bad_manifest), [ ...
    'The ROI manifest contains %d ROI(s) below min_voxels=%d. ', ...
    'Rerun the updated run00_define_recommended_rois first.'], ...
    nnz(bad_manifest), min_voxels)

num_roi = height(roi_manifest);
roi_mask_fns = strings(num_roi, 1);
for i = 1:num_roi
    roi_mask_fns(i) = fullfile(roi_mask_dir, roi_manifest.roi(i) + ".nii");
end
assert(all(isfile(roi_mask_fns)), ...
    'One or more recommended ROI masks are missing.')

%%%%% Model feature matrices %%%%%
num_models = numel(spec.feature_files);
feature_data = cell(num_models, 1);
for q = 1:num_models
    feature_fn = fullfile(feature_dir, spec.feature_files{q});
    assert(isfile(feature_fn), 'Feature file not found: %s', feature_fn)
    fprintf('Loading model features: %s\n', feature_fn)
    feature_table = readtable(feature_fn);
    feature_data{q} = table2array(feature_table);
    assert(isnumeric(feature_data{q}) && ~isempty(feature_data{q}), ...
        'Feature file must contain a nonempty numeric matrix: %s', feature_fn)
    assert(all(isfinite(feature_data{q}(:))), ...
        'Feature file contains NaN or Inf values: %s', feature_fn)
end

num_images = size(feature_data{1}, 1);
assert(all(cellfun(@(x) size(x,1) == num_images, feature_data)), ...
    'Model feature files contain different numbers of images.')

%%%%% RSA measure %%%%%
measure = @cosmo_target_dsm_corr_measure;
base_measure_args = struct();
base_measure_args.metric = 'correlation';
base_measure_args.type = 'Spearman';
base_measure_args.center_data = true;

analysis_settings = struct( ...
    'primary_model', spec.primary_model, ...
    'nuisance_model', spec.nuisance_model, ...
    'neural_dsm_metric', base_measure_args.metric, ...
    'model_correlation', base_measure_args.type, ...
    'center_data', base_measure_args.center_data, ...
    'pair_selection', 'cross-run only', ...
    'model_dsm_metric', 'correlation distance', ...
    'fisher_z', true);

rho_var = matlab.lang.makeValidName( ...
    ['rho_', spec.result_label, '_Spearman']);
z_var = matlab.lang.makeValidName( ...
    ['z_', spec.result_label, '_Spearman']);
all_results = table();

%%%%% Subject-level ROI RSA %%%%%
for s = 1:numel(subs_list)
    subs = subs_list{s};
    fprintf('\n********** sub-%s: %s **********\n', ...
        subs, spec.result_label)

    dir_sub = fullfile(fmri_dir, ['sub-', subs], ...
        'glm_model', glm_name);
    dir_save = fullfile(dir_sub, ['rsa_', spec.rsa_name]);
    if ~exist(dir_save, 'dir'), mkdir(dir_save); end

    spm_fn = fullfile(dir_sub, 'SPM.mat');
    mask_fn = fullfile(dir_sub, 'mask.nii');
    assert(isfile(spm_fn), 'SPM.mat not found: %s', spm_fn)
    assert(isfile(mask_fn), 'Subject mask not found: %s', mask_fn)

    spm_data = load(spm_fn, 'SPM');
    SPM = spm_data.SPM;
    num_runs = numel(SPM.Sess);

    idx_beta = ~cellfun('isempty', regexp(SPM.xX.name, ...
        'Sn\(\d+\)\s+Image_.*\*bf\(1\)$'));
    beta_fns = fullfile(dir_sub, {SPM.Vbeta(idx_beta).fname})';
    assert(~isempty(beta_fns), 'No image beta files found in %s', spm_fn)
    assert(all(isfile(beta_fns)), ...
        'One or more image beta files are missing for sub-%s.', subs)

    target_SV = [];
    chunks = [];
    model_patterns = cell(num_models, 1);
    for r = 1:num_runs
        behavior_fn = fullfile(behavior_dir, ['sub_', subs], ...
            ['sub_', subs, '_run_', num2str(r), '.csv']);
        assert(isfile(behavior_fn), ...
            'Behavior file not found: %s', behavior_fn)
        behavior = readtable(behavior_fn);
        required_behavior_vars = {'RatingValue','ImageName'};
        assert(all(ismember(required_behavior_vars, ...
            behavior.Properties.VariableNames)), ...
            'RatingValue or ImageName is missing from %s', behavior_fn)

        image_list = behavior.ImageName;
        assert(isnumeric(image_list) && ...
            all(image_list == round(image_list)) && ...
            all(image_list >= 1 & image_list <= num_images), ...
            'Invalid ImageName indices in %s', behavior_fn)

        target_SV = [target_SV; behavior.RatingValue]; %#ok<AGROW>
        chunks = [chunks; r * ones(height(behavior), 1)]; %#ok<AGROW>
        for q = 1:num_models
            model_patterns{q} = [model_patterns{q}; ...
                feature_data{q}(image_list, :)];
        end
    end

    assert(numel(beta_fns) == numel(target_SV), [ ...
        'Number of image beta files (%d) does not match behavioral ', ...
        'trials (%d) for sub-%s.'], ...
        numel(beta_fns), numel(target_SV), subs)
    assert(all(cellfun(@(x) size(x,1) == numel(beta_fns), model_patterns)), ...
        'Model-pattern and beta-file counts do not match for sub-%s.', subs)

    % Preserve the missing-rating exclusion used in the source scripts.
    idx_valid = target_SV ~= 0 & isfinite(target_SV);
    beta_fns = beta_fns(idx_valid);
    target_SV = target_SV(idx_valid);
    chunks = chunks(idx_valid);
    for q = 1:num_models
        model_patterns{q} = model_patterns{q}(idx_valid, :);
    end
    assert(numel(target_SV) >= 3, ...
        'Too few valid trials remain for sub-%s.', subs)
    assert(numel(unique(chunks)) >= 2, ...
        'At least two runs are required for cross-run RSA in sub-%s.', subs)

    % Load the fMRI data once per subject and slice features for each ROI.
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

    % Model DSMs with all within-run pairs excluded.
    run_mat = squareform(pdist(chunks(:), 'hamming'));
    n_trials = size(run_mat, 1);
    model_dsms = cell(num_models, 1);
    for q = 1:num_models
        model_dsms{q} = squareform(pdist( ...
            model_patterns{q}, 'correlation'));
        model_dsms{q}(run_mat == 0) = NaN;
        model_dsms{q}(1:n_trials+1:end) = 0;
    end

    measure_args = base_measure_args;
    measure_args.target_dsm = model_dsms{1};
    if num_models > 1
        measure_args.regress_dsm = model_dsms(2:end);
    end

    roi_result = roi_manifest(:, required_vars);
    roi_result.subject = repmat(string(subs), num_roi, 1);
    roi_result.analysis = repmat(string(spec.result_label), num_roi, 1);
    roi_result = roi_result(:, [end-1:end, 1:end-2]);
    roi_result.nvox_subject = zeros(num_roi, 1);
    roi_result.coverage = zeros(num_roi, 1);
    roi_result.usable = false(num_roi, 1);
    roi_result.(rho_var) = NaN(num_roi, 1);
    roi_result.(z_var) = NaN(num_roi, 1);

    for roi_i = 1:num_roi
        roi_mask_fn = char(roi_mask_fns(roi_i));
        V_roi = spm_vol(roi_mask_fn);
        assert_same_geometry(V_subject_mask, V_roi, roi_mask_fn)
        Y_roi = spm_read_vols(V_roi) > 0;
        feature_selector = Y_roi(ds_linear_idx);
        nvox_subject = nnz(feature_selector);
        coverage = nvox_subject / roi_manifest.nvox_common(roi_i);
        roi_result.nvox_subject(roi_i) = nvox_subject;
        roi_result.coverage(roi_i) = coverage;

        fprintf('ROI %3d/%3d %-35s: %d voxels', ...
            roi_i, num_roi, char(roi_manifest.roi(roi_i)), nvox_subject)

        if nvox_subject < min_voxels || coverage < min_coverage
            fprintf(' -- skipped (minimum %d voxels and %.0f%% coverage)\n', ...
                min_voxels, 100 * min_coverage)
            continue
        end

        ds_roi = cosmo_slice(ds, find(feature_selector), 2);
        cosmo_check_dataset(ds_roi);
        ds_rsa = measure(ds_roi, measure_args);
        rho = ds_rsa.samples(1);

        roi_result.usable(roi_i) = isfinite(rho);
        roi_result.(rho_var)(roi_i) = rho;
        if isfinite(rho)
            rho_clipped = max(min(rho, 1-eps), -1+eps);
            roi_result.(z_var)(roi_i) = atanh(rho_clipped);
            fprintf(', rho = %.4f, z = %.4f\n', ...
                rho, roi_result.(z_var)(roi_i))
        else
            fprintf(', rho is not finite -- marked unusable\n')
        end
    end

    result_stem = ['roi_rsa_', spec.result_label, '_Spearman'];
    subject_csv = fullfile(dir_save, [result_stem, '.csv']);
    subject_mat = fullfile(dir_save, [result_stem, '.mat']);
    writetable(roi_result, subject_csv);
    save(subject_mat, 'roi_result', 'model_dsms', 'model_patterns', ...
        'target_SV', 'chunks', 'measure_args', 'analysis_settings', ...
        'roi_manifest_fn', 'roi_settings_fn', 'min_voxels', ...
        'min_coverage', 'spec');

    if isempty(all_results)
        all_results = roi_result;
    else
        all_results = [all_results; roi_result]; %#ok<AGROW>
    end
end

%%%%% Group-ready long-format output %%%%%
group_stem = ['roi_rsa_', spec.result_label, '_all_subjects'];
group_csv = fullfile(group_output_dir, [group_stem, '.csv']);
group_mat = fullfile(group_output_dir, [group_stem, '.mat']);
writetable(all_results, group_csv);
save(group_mat, 'all_results', 'roi_manifest', 'subs_list', ...
    'glm_name', 'spec', 'min_voxels', 'min_coverage', ...
    'analysis_settings');

fprintf('\nCompleted %s ROI RSA for %d subjects and %d ROIs.\n', ...
    spec.result_label, numel(subs_list), num_roi)
fprintf('Combined results: %s\n', group_csv)

end

function spec = make_model_spec(model_key)

switch upper(model_key)
    case 'CLIP'
        spec.rsa_name = '001_CLIP_ROIs';
        spec.result_label = 'CLIP';
        spec.primary_model = 'CLIP_finalFeatures_norm';
        spec.nuisance_model = '';
        spec.feature_files = {'CLIP_finalFeatures_norm.csv'};

    case 'CONV'
        spec.rsa_name = '001_CONV_ROIs';
        spec.result_label = 'CONV';
        spec.primary_model = 'CONV_finalFeatures_norm';
        spec.nuisance_model = '';
        spec.feature_files = {'CONV_finalFeatures_norm.csv'};

    case 'CLIP_PARTIALCONV'
        spec.rsa_name = '001_CLIP_partialCONV_ROIs';
        spec.result_label = 'CLIP_partialCONV';
        spec.primary_model = 'CLIP_finalFeatures_norm';
        spec.nuisance_model = 'CONV_finalFeatures_norm';
        spec.feature_files = { ...
            'CLIP_finalFeatures_norm.csv', ...
            'CONV_finalFeatures_norm.csv'};

    otherwise
        error('Unknown model_key: %s', model_key)
end

end

function assert_same_geometry(V_ref, V_other, other_fn)

same_dim = isequal(V_ref.dim, V_other.dim);
same_mat = max(abs(V_ref.mat(:) - V_other.mat(:))) < 1e-4;
assert(same_dim && same_mat, ...
    'ROI geometry does not match the subject mask: %s', other_fn)

end
