function run_mvpa_rsa007_CLIP_LayerSV_CLIPPredValue
% GLM-based RSA for three CLIP layers, subjective value, and CLIP-predicted value.
%
% This extends run_mvpa_rsa003_CLIP_LayerSV by adding a fifth RDM derived
% from subjective values predicted from the final CLIP image embedding.
% Predicted values are out-of-fold predictions from participant-specific
% five-fold ridge regression (alpha = 1). Fold assignment is performed at
% the unique-image level, preventing repeated presentations of the same
% image from appearing in both training and validation data.
%
% All five RDMs enter one multiple-regression RSA model simultaneously:
%   1: CLIP trunk_stem
%   2: CLIP trunk_stages_2
%   3: CLIP finalFeatures_norm
%   4: observed subjective value
%   5: CLIP-predicted subjective value (out-of-fold)
%
% Outputs are standardized regression coefficients from CoSMoMVPA's
% GLM-based RSA. They are not correlations and are not Fisher transformed.

close all
clc

%% Settings and paths

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
analysis_name = '007_CLIP_LayerSV_CLIPPredValue';
searchlight_radius_voxels = 3;

prediction_num_folds = 5;
prediction_ridge_alpha = 1;
prediction_random_seed = 0;

regressor_names = { ...
    'CLIP_trunk_stem', ...
    'CLIP_trunk_stages_2', ...
    'CLIP_finalFeatures_norm', ...
    'subjective_value', ...
    'CLIP_predicted_subjective_value'};
feature_files = { ...
    'CLIP_trunk_stem.csv', ...
    'CLIP_trunk_stages_2.csv', ...
    'CLIP_finalFeatures_norm.csv'};

script_dir = fileparts(mfilename('fullpath'));
project_dir = fileparts(script_dir);
feature_dir = fullfile(project_dir, 'behav_DNN', ...
    'results_002_extractActivation');
behavior_dir = fullfile(project_dir, 'data_behav');
derivatives_dir = '/Volumes/mri_suzuki7/FOOD_MRI/derivatives';

assert(exist('cosmo_fmri_dataset', 'file') == 2, ...
    'CoSMoMVPA is not on the MATLAB path.')
assert(exist('cosmo_target_dsm_corr_measure', 'file') == 2, ...
    'CoSMoMVPA RSA functions are not on the MATLAB path.')
assert(exist('pdist', 'file') == 2 && exist('cvpartition', 'file') == 2, ...
    'Statistics and Machine Learning Toolbox is required.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)

%% CLIP feature matrices

num_clip_models = numel(feature_files);
feature_data = cell(num_clip_models, 1);
for model_index = 1:num_clip_models
    feature_file = fullfile(feature_dir, feature_files{model_index});
    assert(isfile(feature_file), ...
        'Feature file not found: %s', feature_file)
    feature_data{model_index} = table2array(readtable(feature_file));
    assert(isnumeric(feature_data{model_index}) && ...
        ~isempty(feature_data{model_index}) && ...
        all(isfinite(feature_data{model_index}(:))), ...
        'Feature file must contain a finite numeric matrix: %s', ...
        feature_file)
end
num_images = size(feature_data{1}, 1);
assert(all(cellfun(@(x) size(x,1) == num_images, feature_data)), ...
    'CLIP feature files contain different numbers of images.')

% The final embedding is the predictor matrix for value prediction.
final_clip_features = feature_data{3};

%% Subject-level multiple-regression RSA

for subject_index = 1:numel(subjects)
    subject = subjects{subject_index};
    fprintf('\n========== sub-%s: CLIP layers + SV + predicted SV ==========\n', ...
        subject)

    subject_model_dir = fullfile(derivatives_dir, ['sub-', subject], ...
        'glm_model', glm_name);
    subject_output_dir = fullfile(subject_model_dir, ...
        ['rsa_', analysis_name]);
    if ~isfolder(subject_output_dir), mkdir(subject_output_dir); end

    spm_file = fullfile(subject_model_dir, 'SPM.mat');
    mask_file = fullfile(subject_model_dir, 'mask.nii');
    assert(isfile(spm_file), 'SPM.mat not found: %s', spm_file)
    assert(isfile(mask_file), 'Mask image not found: %s', mask_file)

    loaded = load(spm_file, 'SPM');
    SPM = loaded.SPM;
    num_runs = numel(SPM.Sess);
    is_image_beta = ~cellfun('isempty', regexp(SPM.xX.name, ...
        'Sn\(\d+\)\s+Image_.*\*bf\(1\)$', 'once'));
    beta_files = fullfile(subject_model_dir, ...
        {SPM.Vbeta(is_image_beta).fname})';
    assert(~isempty(beta_files) && all(isfile(beta_files)), ...
        'Image beta files are missing for sub-%s.', subject)

    rating_by_run = cell(num_runs, 1);
    image_by_run = cell(num_runs, 1);
    chunks_by_run = cell(num_runs, 1);
    patterns_by_run = cell(num_clip_models, num_runs);
    for run_index = 1:num_runs
        behavior_file = fullfile(behavior_dir, ['sub_', subject], ...
            sprintf('sub_%s_run_%d.csv', subject, run_index));
        assert(isfile(behavior_file), ...
            'Behavior file not found: %s', behavior_file)
        behavior = readtable(behavior_file);
        assert(all(ismember({'RatingValue','ImageName'}, ...
            behavior.Properties.VariableNames)), ...
            'RatingValue or ImageName is missing from %s', behavior_file)

        image_index = behavior.ImageName;
        assert(isnumeric(image_index) && all(isfinite(image_index)) && ...
            all(image_index == round(image_index)) && ...
            all(image_index >= 1 & image_index <= num_images), ...
            'Invalid ImageName in %s', behavior_file)

        rating_by_run{run_index} = behavior.RatingValue;
        image_by_run{run_index} = image_index;
        chunks_by_run{run_index} = repmat(run_index, height(behavior), 1);
        for model_index = 1:num_clip_models
            patterns_by_run{model_index, run_index} = ...
                feature_data{model_index}(image_index, :);
        end
    end

    rating_value = vertcat(rating_by_run{:});
    image_index = vertcat(image_by_run{:});
    chunks = vertcat(chunks_by_run{:});
    trial_patterns = cell(num_clip_models, 1);
    for model_index = 1:num_clip_models
        trial_patterns{model_index} = vertcat( ...
            patterns_by_run{model_index, :});
    end
    assert(numel(beta_files) == numel(rating_value), ...
        ['Image beta count (%d) does not match behavioral trial count ', ...
        '(%d) for sub-%s.'], ...
        numel(beta_files), numel(rating_value), subject)

    keep_trial = isfinite(rating_value) & rating_value ~= 0;
    beta_files = beta_files(keep_trial);
    rating_value = rating_value(keep_trial);
    image_index = image_index(keep_trial);
    chunks = chunks(keep_trial);
    for model_index = 1:num_clip_models
        trial_patterns{model_index} = ...
            trial_patterns{model_index}(keep_trial, :);
    end
    assert(numel(beta_files) >= 3 && numel(unique(chunks)) >= 2, ...
        'Too few valid cross-run trials remain for sub-%s.', subject)

    %% Out-of-fold CLIP prediction of subjective value

    [predicted_value, prediction_table, fold_table] = ...
        clip_predict_subjective_value_oof( ...
        final_clip_features, image_index, ...
        rating_value, prediction_num_folds, prediction_ridge_alpha, ...
        prediction_random_seed);
    prediction_r = corr(predicted_value, rating_value, 'Type', 'Pearson');
    prediction_rmse = sqrt(mean((predicted_value - rating_value).^2));
    fprintf('OOF CLIP value prediction: r = %.4f, RMSE = %.4f\n', ...
        prediction_r, prediction_rmse)
    writetable(prediction_table, fullfile(subject_output_dir, ...
        'CLIP_predicted_subjective_value.csv'));
    writetable(fold_table, fullfile(subject_output_dir, ...
        'CLIP_prediction_fold_metrics.csv'));

    %% Load fMRI beta images

    dataset_parts = cell(numel(beta_files), 1);
    for beta_index = 1:numel(beta_files)
        dataset_parts{beta_index} = cosmo_fmri_dataset( ...
            beta_files{beta_index}, 'mask', mask_file);
    end
    dataset = cosmo_stack(dataset_parts, 1);
    dataset.sa.targets = (1:numel(beta_files))';
    dataset.sa.chunks = chunks;
    dataset = cosmo_remove_useless_data(dataset);
    cosmo_check_dataset(dataset);

    %% Construct five target RDMs with identical cross-run masking

    run_dsm = squareform(pdist(chunks(:), 'hamming'));
    num_trials = size(run_dsm, 1);
    target_dsms = cell(numel(regressor_names), 1);
    for model_index = 1:num_clip_models
        target_dsms{model_index} = squareform(pdist( ...
            trial_patterns{model_index}, 'correlation'));
    end
    target_dsms{4} = squareform(pdist(rating_value(:), 'euclidean'));
    target_dsms{5} = squareform(pdist(predicted_value(:), 'euclidean'));

    for regressor_index = 1:numel(target_dsms)
        target_dsms{regressor_index}(run_dsm == 0) = NaN;
        target_dsms{regressor_index}(1:num_trials+1:end) = 0;
    end

    %% RDM collinearity diagnostics

    upper_mask = triu(true(num_trials), 1) & run_dsm ~= 0;
    design_vectors = NaN(nnz(upper_mask), numel(target_dsms));
    for regressor_index = 1:numel(target_dsms)
        design_vectors(:,regressor_index) = ...
            target_dsms{regressor_index}(upper_mask);
    end
    rdm_correlation = corr(design_vectors, 'Type', 'Pearson');
    vif = calculate_vif(rdm_correlation);
    if any(vif > 10)
        warning(['High RDM collinearity for sub-%s. Maximum VIF = %.3f. ', ...
            'Interpret individual GLM-RSA coefficients cautiously.'], ...
            subject, max(vif))
    end
    write_diagnostic_tables(subject_output_dir, regressor_names, ...
        rdm_correlation, vif);

    %% GLM-based searchlight RSA

    measure_args = struct( ...
        'glm_dsm', {target_dsms}, ...
        'metric', 'correlation', ...
        'type', 'Pearson', ...
        'center_data', true);
    neighborhood = cosmo_spherical_neighborhood(dataset, ...
        'radius', searchlight_radius_voxels);
    searchlight_result = cosmo_searchlight(dataset, neighborhood, ...
        @cosmo_target_dsm_corr_measure, measure_args);
    assert(size(searchlight_result.samples,1) == numel(regressor_names), ...
        'Unexpected number of GLM-RSA outputs for sub-%s.', subject)

    output_files = strings(numel(regressor_names), 1);
    for regressor_index = 1:numel(regressor_names)
        output_files(regressor_index) = fullfile(subject_output_dir, ...
            sprintf('searchlight_beta_%d.nii', regressor_index));
        regressor_dataset = cosmo_slice( ...
            searchlight_result, regressor_index, 1);
        cosmo_map2fmri(regressor_dataset, ...
            char(output_files(regressor_index)));
    end

    regressor_index = (1:numel(regressor_names))';
    regressor_name = string(regressor_names(:));
    output_file = output_files;
    model_manifest = table(regressor_index, regressor_name, output_file);
    writetable(model_manifest, fullfile(subject_output_dir, ...
        'model_manifest.csv'));

    analysis_settings = struct( ...
        'analysis_name', analysis_name, ...
        'glm_name', glm_name, ...
        'subject', subject, ...
        'searchlight_radius_voxels', searchlight_radius_voxels, ...
        'neural_dsm_metric', 'correlation distance', ...
        'pair_selection', 'cross-run only', ...
        'center_data', true, ...
        'output_is_fisher_z', false, ...
        'prediction_type', 'participant-specific out-of-fold ridge', ...
        'prediction_num_folds', prediction_num_folds, ...
        'prediction_ridge_alpha', prediction_ridge_alpha, ...
        'prediction_random_seed', prediction_random_seed, ...
        'prediction_folds_grouped_by_unique_image', true);
    save(fullfile(subject_output_dir, 'RSA_settings.mat'), ...
        'analysis_settings', 'regressor_names', 'feature_files', ...
        'beta_files', 'rating_value', 'predicted_value', 'image_index', ...
        'chunks', 'target_dsms', 'output_files', 'prediction_table', ...
        'fold_table', 'rdm_correlation', 'vif');
end

end

function vif = calculate_vif(correlation_matrix)
if rcond(correlation_matrix) < 1e-12
    vif = inf(size(correlation_matrix,1),1);
else
    inverse_correlation = inv(correlation_matrix);
    vif = diag(inverse_correlation);
end
end

function write_diagnostic_tables(output_dir, names, correlation_matrix, vif)
valid_names = matlab.lang.makeValidName(names);
correlation_table = array2table(correlation_matrix, ...
    'VariableNames', valid_names, 'RowNames', names);
writetable(correlation_table, fullfile(output_dir, ...
    'RDM_regressor_correlation.csv'), 'WriteRowNames', true);
vif_table = table(string(names(:)), vif(:), ...
    'VariableNames', {'regressor','variance_inflation_factor'});
writetable(vif_table, fullfile(output_dir, 'RDM_regressor_VIF.csv'));
end
