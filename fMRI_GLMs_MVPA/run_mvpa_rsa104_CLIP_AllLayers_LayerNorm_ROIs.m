function run_mvpa_rsa104_CLIP_AllLayers_LayerNorm_ROIs(include_predicted_value)
% ROI RSA for six native post-LayerNorm CLIP features.
%
% This is the ROI counterpart of run_mvpa_rsa004_CLIP_AllLayers. Each
% layer is analysed independently using zero-order Spearman RSA. Only
% between-run trial pairs are used, and correlations are Fisher-z
% transformed before group analysis.
%
% Run run00_define_recommended_rois before calling this function.
%
% Subject-level output:
%   <derivatives>/sub-XXX/glm_model/glm_000_mvpa/
%     rsa_004_CLIP_AllLayers_ROIs/
%       roi_rsa_CLIP_AllLayers_Spearman.csv
%       roi_rsa_CLIP_AllLayers_Spearman.mat
%       layer_manifest.csv
%
% Combined output:
%   results_004_CLIP_AllLayers_ROIs/
%     roi_rsa_CLIP_AllLayers_all_subjects.csv
%     roi_rsa_CLIP_AllLayers_all_subjects.mat
%     layer_manifest.csv

if nargin < 1
    include_predicted_value = false;
end

close all; clc;

%% Analysis specification

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
if include_predicted_value
    rsa_name = '108_CLIP_AllLayers_LayerNorm_CLIPPredValue_ROIs';
    analysis_label = 'CLIP_AllLayers_LayerNorm_CLIPPredValue';
else
    rsa_name = '104_CLIP_AllLayers_LayerNorm_ROIs';
    analysis_label = 'CLIP_AllLayers_LayerNorm';
end

prediction_num_folds = 5;
prediction_ridge_alpha = 1;
prediction_random_seed = 0;

layer_names = { ...
    'trunk_stem', ...
    'trunk_stages_0', ...
    'trunk_stages_1', ...
    'trunk_stages_2', ...
    'trunk_stages_3', ...
    'finalFeatures_norm'};
feature_files = strcat('CLIP_', layer_names, '.csv');
num_layers = numel(layer_names);
target_names = string(layer_names(:));
target_source_files = string(feature_files(:));
target_types = repmat("CLIP layer", num_layers, 1);
if include_predicted_value
    target_names(end+1,1) = "CLIP_predicted_subjective_value";
    target_source_files(end+1,1) = "subject-specific OOF ridge";
    target_types(end+1,1) = "predicted subjective value";
end
num_targets = numel(target_names);

script_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(script_dir);
feature_dir = fullfile(project_dir, 'behav_DNN', ...
    'results_004_extractCLIPLayerNormActivation');
behavior_dir = fullfile(project_dir, 'data_behav');
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';

roi_dir = fullfile(script_dir, 'atlas', 'roi_recommended');
roi_manifest_file = fullfile(roi_dir, 'roi_manifest.csv');
roi_settings_file = fullfile(roi_dir, 'roi_settings.mat');
roi_mask_dir = fullfile(roi_dir, 'common_masks');

group_output_dir = fullfile(script_dir, ['results_', rsa_name]);
if ~isfolder(group_output_dir), mkdir(group_output_dir); end

assert(exist('spm_vol', 'file') == 2, ...
    'SPM is not on the MATLAB path.')
assert(exist('cosmo_fmri_dataset', 'file') == 2, ...
    'CoSMoMVPA is not on the MATLAB path.')
assert(exist('cosmo_target_dsm_corr_measure', 'file') == 2, ...
    'CoSMoMVPA RSA functions are not on the MATLAB path.')
assert(exist('pdist', 'file') == 2, ...
    'Statistics and Machine Learning Toolbox is required for pdist.')
if include_predicted_value
    assert(exist('cvpartition', 'file') == 2, ...
        'Statistics and Machine Learning Toolbox is required for cvpartition.')
end
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)

%% Recommended ROI definition

assert(isfile(roi_manifest_file), ...
    'ROI manifest not found: %s\nRun run00_define_recommended_rois first.', ...
    roi_manifest_file)
assert(isfile(roi_settings_file), ...
    'ROI settings not found: %s\nRun run00_define_recommended_rois first.', ...
    roi_settings_file)

roi_manifest = readtable(roi_manifest_file, 'TextType', 'string');
roi_variables = {'roi_index','roi','atlas','family','hemisphere', ...
    'stage','nvox_common'};
assert(all(ismember(roi_variables, ...
    roi_manifest.Properties.VariableNames)), ...
    'ROI manifest does not contain all required columns: %s', ...
    roi_manifest_file)

% These subcortical/value-related ROIs are outside the cortical ROI set
% used for the AllLayers analysis and its multiple-comparison family.
excluded_roi_bases = ["BN_Value_NAcc"; "BN_Value_Insula"; ...
    "BN_Value_Amygdala"];
roi_base_names = regexprep(roi_manifest.roi, '_[LR]$', '');
roi_manifest = roi_manifest(~ismember(roi_base_names, ...
    excluded_roi_bases), :);

roi_settings = load(roi_settings_file, 'min_voxels', 'min_coverage');
assert(all(isfield(roi_settings, {'min_voxels','min_coverage'})), ...
    'min_voxels or min_coverage is missing from %s', roi_settings_file)
min_voxels = roi_settings.min_voxels;
min_coverage = roi_settings.min_coverage;

assert(~any(roi_manifest.nvox_common < min_voxels), [ ...
    'The ROI manifest contains ROI(s) below min_voxels=%d. ', ...
    'Rerun the updated run00_define_recommended_rois first.'], ...
    min_voxels)

num_rois = height(roi_manifest);
roi_mask_files = strings(num_rois, 1);
for roi_index = 1:num_rois
    roi_mask_files(roi_index) = fullfile(roi_mask_dir, ...
        roi_manifest.roi(roi_index) + ".nii");
end
assert(all(isfile(roi_mask_files)), ...
    'One or more recommended ROI masks are missing.')

%% CLIP features and layer manifest

feature_data = cell(num_layers, 1);
for layer_index = 1:num_layers
    feature_file = fullfile(feature_dir, feature_files{layer_index});
    assert(isfile(feature_file), ...
        'Feature file not found: %s', feature_file)

    feature_table = readtable(feature_file);
    feature_data{layer_index} = table2array(feature_table);
    assert(isnumeric(feature_data{layer_index}) && ...
        ~isempty(feature_data{layer_index}) && ...
        all(isfinite(feature_data{layer_index}(:))), ...
        'Feature file must contain a nonempty finite numeric matrix: %s', ...
        feature_file)

    fprintf('%d: %s (%d images x %d features)\n', ...
        layer_index, layer_names{layer_index}, ...
        size(feature_data{layer_index}, 1), ...
        size(feature_data{layer_index}, 2))
end

num_images = size(feature_data{1}, 1);
assert(all(cellfun(@(x) size(x, 1) == num_images, feature_data)), ...
    'CLIP feature files contain different numbers of images.')

layer_manifest = table((1:num_targets)', target_names, ...
    target_source_files, target_types, 'VariableNames', ...
    {'layer_index','layer_name','feature_file','series_type'});
writetable(layer_manifest, ...
    fullfile(group_output_dir, 'layer_manifest.csv'));

%% RSA settings shared by subjects and layers

measure = @cosmo_target_dsm_corr_measure;
measure_template = struct();
measure_template.metric = 'correlation';
measure_template.type = 'Spearman';
measure_template.center_data = true;

analysis_settings = struct( ...
    'analysis', analysis_label, ...
    'neural_dsm_metric', measure_template.metric, ...
    'model_correlation', measure_template.type, ...
    'center_data', measure_template.center_data, ...
    'pair_selection', 'cross-run only', ...
    'model_dsm_metric', 'correlation distance', ...
    'fisher_z', true, ...
    'include_predicted_value', include_predicted_value, ...
    'prediction_num_folds', prediction_num_folds, ...
    'prediction_ridge_alpha', prediction_ridge_alpha, ...
    'prediction_random_seed', prediction_random_seed);

all_results = table();

%% Subject-level ROI RSA

for subject_index = 1:numel(subjects)
    subject = subjects{subject_index};
    fprintf('\n********** sub-%s: CLIP all layers ROI RSA **********\n', ...
        subject)

    subject_model_dir = fullfile(derivatives_dir, ['sub-', subject], ...
        'glm_model', glm_name);
    subject_output_dir = fullfile(subject_model_dir, ['rsa_', rsa_name]);
    if ~isfolder(subject_output_dir), mkdir(subject_output_dir); end

    spm_file = fullfile(subject_model_dir, 'SPM.mat');
    subject_mask_file = fullfile(subject_model_dir, 'mask.nii');
    assert(isfile(spm_file), 'SPM.mat not found: %s', spm_file)
    assert(isfile(subject_mask_file), ...
        'Subject mask not found: %s', subject_mask_file)

    spm_data = load(spm_file, 'SPM');
    SPM = spm_data.SPM;
    num_runs = numel(SPM.Sess);

    is_image_beta = ~cellfun('isempty', regexp(SPM.xX.name, ...
        'Sn\(\d+\)\s+Image_.*\*bf\(1\)$', 'once'));
    beta_files = fullfile(subject_model_dir, ...
        {SPM.Vbeta(is_image_beta).fname})';
    assert(~isempty(beta_files), ...
        'No image beta files found in %s', spm_file)
    assert(all(isfile(beta_files)), ...
        'One or more image beta files are missing for sub-%s.', subject)

    rating_values = [];
    image_indices_all = [];
    chunks = [];
    trial_features = cell(num_layers, 1);
    for run_index = 1:num_runs
        behavior_file = fullfile(behavior_dir, ['sub_', subject], ...
            sprintf('sub_%s_run_%d.csv', subject, run_index));
        assert(isfile(behavior_file), ...
            'Behavior file not found: %s', behavior_file)

        behavior = readtable(behavior_file);
        assert(all(ismember({'RatingValue','ImageName'}, ...
            behavior.Properties.VariableNames)), ...
            'RatingValue or ImageName is missing from %s', behavior_file)

        image_indices = behavior.ImageName;
        assert(isnumeric(image_indices) && all(isfinite(image_indices)) && ...
            all(image_indices == round(image_indices)) && ...
            all(image_indices >= 1 & image_indices <= num_images), ...
            'Invalid ImageName indices in %s', behavior_file)

        rating_values = [rating_values; behavior.RatingValue]; %#ok<AGROW>
        image_indices_all = [image_indices_all; image_indices]; %#ok<AGROW>
        chunks = [chunks; ...
            repmat(run_index, height(behavior), 1)]; %#ok<AGROW>
        for layer_index = 1:num_layers
            trial_features{layer_index} = [ ...
                trial_features{layer_index}; ...
                feature_data{layer_index}(image_indices, :)];
        end
    end

    assert(numel(beta_files) == numel(rating_values), [ ...
        'Number of image beta files (%d) does not match behavioral ', ...
        'trials (%d) for sub-%s.'], ...
        numel(beta_files), numel(rating_values), subject)

    % Match the whole-brain AllLayers analysis: exclude trials lacking a
    % valid subjective-value response even though rating is not a model.
    valid_trial = isfinite(rating_values) & rating_values ~= 0;
    beta_files = beta_files(valid_trial);
    rating_values = rating_values(valid_trial);
    image_indices_all = image_indices_all(valid_trial);
    chunks = chunks(valid_trial);
    for layer_index = 1:num_layers
        trial_features{layer_index} = ...
            trial_features{layer_index}(valid_trial, :);
    end
    assert(numel(beta_files) >= 3, ...
        'Too few valid trials remain for sub-%s.', subject)
    assert(numel(unique(chunks)) >= 2, ...
        'At least two runs are required for cross-run RSA in sub-%s.', ...
        subject)

    predicted_value = [];
    prediction_table = table();
    fold_table = table();
    if include_predicted_value
        [predicted_value, prediction_table, fold_table] = ...
            clip_predict_subjective_value_oof( ...
            feature_data{end}, image_indices_all, rating_values, ...
            prediction_num_folds, prediction_ridge_alpha, ...
            prediction_random_seed);
        prediction_r = corr(predicted_value, rating_values, ...
            'Type', 'Pearson');
        prediction_rmse = sqrt(mean((predicted_value-rating_values).^2));
        fprintf('OOF CLIP value prediction: r = %.4f, RMSE = %.4f\n', ...
            prediction_r, prediction_rmse)
        writetable(prediction_table, fullfile(subject_output_dir, ...
            'CLIP_predicted_subjective_value.csv'));
        writetable(fold_table, fullfile(subject_output_dir, ...
            'CLIP_prediction_fold_metrics.csv'));
    end

    % Load all valid trial betas once. ROI masks select feature columns.
    dataset_parts = cell(numel(beta_files), 1);
    for beta_index = 1:numel(beta_files)
        dataset_parts{beta_index} = cosmo_fmri_dataset( ...
            beta_files{beta_index}, 'mask', subject_mask_file);
    end
    dataset = cosmo_stack(dataset_parts, 1);
    dataset.sa.targets = (1:numel(beta_files))';
    dataset.sa.chunks = chunks;
    dataset = cosmo_remove_useless_data(dataset);
    cosmo_check_dataset(dataset);

    assert(all(isfield(dataset.fa, {'i','j','k'})), ...
        'Dataset does not contain voxel indices ds.fa.i/j/k.')
    subject_mask_header = spm_vol(subject_mask_file);
    assert(all(dataset.fa.i >= 1 & ...
        dataset.fa.i <= subject_mask_header.dim(1)) && ...
        all(dataset.fa.j >= 1 & ...
        dataset.fa.j <= subject_mask_header.dim(2)) && ...
        all(dataset.fa.k >= 1 & ...
        dataset.fa.k <= subject_mask_header.dim(3)), ...
        'Dataset voxel indices fall outside subject-mask dimensions.')
    dataset_linear_indices = sub2ind(subject_mask_header.dim, ...
        dataset.fa.i, dataset.fa.j, dataset.fa.k);

    fprintf('Valid trials: %d; mask voxels: %d\n', ...
        size(dataset.samples, 1), size(dataset.samples, 2))

    % Create one target DSM per series and exclude all within-run pairs.
    run_dsm = squareform(pdist(chunks(:), 'hamming'));
    num_trials = size(run_dsm, 1);
    layer_dsms = cell(num_targets, 1);
    for layer_index = 1:num_layers
        layer_dsms{layer_index} = squareform(pdist( ...
            trial_features{layer_index}, 'correlation'));
    end
    if include_predicted_value
        layer_dsms{end} = squareform(pdist( ...
            predicted_value(:), 'euclidean'));
    end
    for layer_index = 1:num_targets
        layer_dsms{layer_index}(run_dsm == 0) = NaN;
        layer_dsms{layer_index}(1:num_trials+1:end) = 0;
    end

    % Long format: a complete ROI block for each target series.
    num_rows = num_rois * num_targets;
    roi_result = repmat(roi_manifest(:, roi_variables), num_targets, 1);
    result_subject = repmat(string(subject), num_rows, 1);
    result_analysis = repmat(string(analysis_label), num_rows, 1);
    result_layer_index = repelem((1:num_targets)', num_rois);
    result_layer_name = repelem(target_names, num_rois);
    result_feature_file = repelem(target_source_files, num_rois);
    roi_result = addvars(roi_result, result_subject, result_analysis, ...
        result_layer_index, result_layer_name, result_feature_file, ...
        'Before', 1, 'NewVariableNames', ...
        {'subject','analysis','layer_index','layer_name','feature_file'});
    roi_result.nvox_subject = zeros(num_rows, 1);
    roi_result.coverage = zeros(num_rows, 1);
    roi_result.usable = false(num_rows, 1);
    roi_result.rho_CLIP_Spearman = NaN(num_rows, 1);
    roi_result.z_CLIP_Spearman = NaN(num_rows, 1);

    for roi_index = 1:num_rois
        roi_mask_file = char(roi_mask_files(roi_index));
        roi_header = spm_vol(roi_mask_file);
        assert_same_geometry(subject_mask_header, roi_header, roi_mask_file)
        roi_volume = spm_read_vols(roi_header) > 0;
        feature_selector = roi_volume(dataset_linear_indices);
        subject_voxels = nnz(feature_selector);
        coverage = subject_voxels / roi_manifest.nvox_common(roi_index);

        row_indices = roi_index + (0:num_targets-1) * num_rois;
        roi_result.nvox_subject(row_indices) = subject_voxels;
        roi_result.coverage(row_indices) = coverage;

        fprintf('ROI %3d/%3d %-35s: %d voxels', ...
            roi_index, num_rois, ...
            char(roi_manifest.roi(roi_index)), subject_voxels)

        if subject_voxels < min_voxels || coverage < min_coverage
            fprintf(' -- skipped (minimum %d voxels and %.0f%% coverage)\n', ...
                min_voxels, 100 * min_coverage)
            continue
        end

        roi_dataset = cosmo_slice(dataset, find(feature_selector), 2);
        cosmo_check_dataset(roi_dataset);
        fprintf('\n')

        for layer_index = 1:num_targets
            row_index = roi_index + (layer_index - 1) * num_rois;
            measure_args = measure_template;
            measure_args.target_dsm = layer_dsms{layer_index};
            rsa_dataset = measure(roi_dataset, measure_args);
            rho = rsa_dataset.samples(1);

            roi_result.rho_CLIP_Spearman(row_index) = rho;
            if isfinite(rho)
                clipped_rho = max(min(rho, 1-eps), -1+eps);
                fisher_z = atanh(clipped_rho);
                roi_result.z_CLIP_Spearman(row_index) = fisher_z;
                roi_result.usable(row_index) = true;
                fprintf('  layer %d %-20s rho = %.4f, z = %.4f\n', ...
                    layer_index, char(target_names(layer_index)), ...
                    rho, fisher_z)
            else
                fprintf('  layer %d %-20s rho is not finite\n', ...
                    layer_index, char(target_names(layer_index)))
            end
        end
    end

    if include_predicted_value
        result_stem = ...
            'roi_rsa_CLIP_AllLayers_LayerNorm_CLIPPredValue_Spearman';
    else
        result_stem = 'roi_rsa_CLIP_AllLayers_LayerNorm_Spearman';
    end
    subject_csv = fullfile(subject_output_dir, [result_stem, '.csv']);
    subject_mat = fullfile(subject_output_dir, [result_stem, '.mat']);
    writetable(roi_result, subject_csv);
    writetable(layer_manifest, ...
        fullfile(subject_output_dir, 'layer_manifest.csv'));
    save(subject_mat, 'roi_result', 'layer_dsms', 'rating_values', ...
        'chunks', 'predicted_value', 'prediction_table', 'fold_table', ...
        'analysis_settings', 'layer_manifest', ...
        'roi_manifest_file', 'roi_settings_file', 'min_voxels', ...
        'min_coverage', 'glm_name', 'rsa_name');

    if isempty(all_results)
        all_results = roi_result;
    else
        all_results = [all_results; roi_result]; %#ok<AGROW>
    end
end

%% Group-ready combined output

if include_predicted_value
    group_stem = ...
        'roi_rsa_CLIP_AllLayers_LayerNorm_CLIPPredValue_all_subjects';
else
    group_stem = 'roi_rsa_CLIP_AllLayers_LayerNorm_all_subjects';
end
group_csv = fullfile(group_output_dir, [group_stem, '.csv']);
group_mat = fullfile(group_output_dir, [group_stem, '.mat']);
writetable(all_results, group_csv);
save(group_mat, 'all_results', 'roi_manifest', 'layer_manifest', ...
    'subjects', 'glm_name', 'rsa_name', 'min_voxels', ...
    'min_coverage', 'analysis_settings');

fprintf('\nCompleted CLIP AllLayers ROI RSA for %d subjects, ', ...
    numel(subjects))
fprintf('%d target series, and %d ROIs.\n', num_targets, num_rois)
fprintf('Combined results: %s\n', group_csv)

end

function assert_same_geometry(reference_header, other_header, other_file)

same_dimensions = isequal(reference_header.dim, other_header.dim);
same_affine = max(abs(reference_header.mat(:) - ...
    other_header.mat(:))) < 1e-4;
assert(same_dimensions && same_affine, ...
    'ROI geometry does not match the subject mask: %s', other_file)

end
