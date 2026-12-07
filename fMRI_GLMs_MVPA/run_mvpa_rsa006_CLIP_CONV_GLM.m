function run_mvpa_rsa006_CLIP_CONV_GLM
% Whole-brain GLM-based RSA with CLIP and ConvNeXt in one model.
%
% Both model RDMs are entered simultaneously into a multiple-regression
% RSA. CoSMoMVPA z-scores the neural and model dissimilarity vectors before
% fitting, so the two output beta maps are standardized coefficients that
% quantify each model's unique correspondence with the neural RDM.
%
% Subject-level effects:
%   1: CLIP_unique          beta_CLIP in [CLIP, ConvNeXt] RSA GLM
%   2: CONV_unique          beta_ConvNeXt in the same RSA GLM
%   3: CLIP_minus_CONV      beta_CLIP - beta_ConvNeXt
%
% The difference map is a within-subject contrast of coefficients from the
% same standardized RSA model. Its positive group contrast tests CLIP >
% ConvNeXt, and its negative group contrast tests ConvNeXt > CLIP.

close all
clc

%% Settings and paths

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
analysis_name = '006_CLIP_CONV_GLM';
searchlight_radius_voxels = 3;
resume_completed_subjects = true;

regressor_names = {'CLIP', 'CONV'};
feature_files = {'CLIP_finalFeatures_norm.csv', ...
    'CONV_finalFeatures_norm.csv'};
effect_names = {'CLIP_unique', 'CONV_unique', 'CLIP_minus_CONV'};
effect_types = {'standardized_beta', 'standardized_beta', ...
    'within_subject_beta_difference'};
contrast_weights = {[1 0], [0 1], [1 -1]};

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
assert(exist('pdist', 'file') == 2, ...
    'Statistics and Machine Learning Toolbox is required for pdist.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)

%% Model feature matrices

num_regressors = numel(regressor_names);
feature_data = cell(num_regressors, 1);
for regressor_index = 1:num_regressors
    feature_file = fullfile(feature_dir, feature_files{regressor_index});
    assert(isfile(feature_file), 'Feature file not found: %s', feature_file)
    feature_data{regressor_index} = table2array(readtable(feature_file));
    assert(isnumeric(feature_data{regressor_index}) && ...
        ~isempty(feature_data{regressor_index}) && ...
        all(isfinite(feature_data{regressor_index}(:))), ...
        'Feature file must contain a finite numeric matrix: %s', ...
        feature_file)
end
num_images = size(feature_data{1}, 1);
assert(all(cellfun(@(x) size(x,1) == num_images, feature_data)), ...
    'CLIP and ConvNeXt feature files contain different image counts.')

%% Subject-level searchlight RSA

for subject_index = 1:numel(subjects)
    subject = subjects{subject_index};
    fprintf('\n========== sub-%s: CLIP + ConvNeXt RSA GLM ==========\n', ...
        subject)

    subject_model_dir = fullfile(derivatives_dir, ['sub-', subject], ...
        'glm_model', glm_name);
    subject_output_dir = fullfile(subject_model_dir, ...
        ['rsa_', analysis_name]);
    if ~isfolder(subject_output_dir), mkdir(subject_output_dir); end

    if resume_completed_subjects && subject_output_is_complete( ...
            subject_output_dir, effect_names, analysis_name, ...
            searchlight_radius_voxels)
        fprintf('sub-%s is complete; skipping.\n', subject)
        continue
    end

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
    chunks_by_run = cell(num_runs, 1);
    patterns_by_run = cell(num_regressors, num_runs);
    for run_index = 1:num_runs
        behavior_file = fullfile(behavior_dir, ['sub_', subject], ...
            sprintf('sub_%s_run_%d.csv', subject, run_index));
        assert(isfile(behavior_file), ...
            'Behavior file not found: %s', behavior_file)
        behavior = read_behavior_table(behavior_file);

        image_index = behavior.ImageName;
        assert(isnumeric(image_index) && all(isfinite(image_index)) && ...
            all(image_index == round(image_index)) && ...
            all(image_index >= 1 & image_index <= num_images), ...
            'Invalid ImageName in %s', behavior_file)

        rating_by_run{run_index} = behavior.RatingValue;
        chunks_by_run{run_index} = repmat(run_index, height(behavior), 1);
        for regressor_index = 1:num_regressors
            patterns_by_run{regressor_index, run_index} = ...
                feature_data{regressor_index}(image_index, :);
        end
    end

    rating_value = vertcat(rating_by_run{:});
    chunks = vertcat(chunks_by_run{:});
    trial_patterns = cell(num_regressors, 1);
    for regressor_index = 1:num_regressors
        trial_patterns{regressor_index} = vertcat( ...
            patterns_by_run{regressor_index, :});
    end
    assert(numel(beta_files) == numel(rating_value), ...
        ['Image beta count (%d) does not match behavioral trial count ', ...
        '(%d) for sub-%s.'], ...
        numel(beta_files), numel(rating_value), subject)

    % Preserve the exclusion convention used by the current RSA pipeline.
    keep_trial = isfinite(rating_value) & rating_value ~= 0;
    beta_files = beta_files(keep_trial);
    rating_value = rating_value(keep_trial);
    chunks = chunks(keep_trial);
    for regressor_index = 1:num_regressors
        trial_patterns{regressor_index} = ...
            trial_patterns{regressor_index}(keep_trial, :);
    end
    assert(numel(beta_files) >= 3 && numel(unique(chunks)) >= 2, ...
        'Too few valid cross-run trials remain for sub-%s.', subject)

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

    %% Target RDMs and collinearity diagnostics

    run_dsm = squareform(pdist(chunks(:), 'hamming'));
    num_trials = size(run_dsm, 1);
    target_dsms = cell(num_regressors, 1);
    for regressor_index = 1:num_regressors
        target_dsms{regressor_index} = squareform(pdist( ...
            trial_patterns{regressor_index}, 'correlation'));
        target_dsms{regressor_index}(run_dsm == 0) = NaN;
        target_dsms{regressor_index}(1:num_trials+1:end) = 0;
    end

    upper_mask = triu(true(num_trials), 1) & run_dsm ~= 0;
    clip_vector = target_dsms{1}(upper_mask);
    conv_vector = target_dsms{2}(upper_mask);
    model_rdm_pearson_r = corr(clip_vector, conv_vector, 'Type', 'Pearson');
    model_rdm_spearman_rho = corr(clip_vector, conv_vector, ...
        'Type', 'Spearman');
    variance_inflation_factor = 1 / (1 - model_rdm_pearson_r^2);
    assert(isfinite(variance_inflation_factor), ...
        'The CLIP and ConvNeXt RDMs are perfectly collinear for sub-%s.', ...
        subject)
    if variance_inflation_factor > 10
        warning(['High CLIP/ConvNeXt RDM collinearity for sub-%s: ', ...
            'VIF = %.3f. Interpret unique beta and difference maps ', ...
            'cautiously.'], subject, variance_inflation_factor)
    end
    fprintf(['Cross-run RDM association: Pearson r = %.4f, ', ...
        'Spearman rho = %.4f, VIF = %.3f\n'], ...
        model_rdm_pearson_r, model_rdm_spearman_rho, ...
        variance_inflation_factor)

    %% Multiple-regression searchlight RSA

    measure_args = struct( ...
        'glm_dsm', {target_dsms}, ...
        'metric', 'correlation', ...
        'type', 'Pearson', ...
        'center_data', true);
    neighborhood = cosmo_spherical_neighborhood(dataset, ...
        'radius', searchlight_radius_voxels);
    searchlight_result = cosmo_searchlight(dataset, neighborhood, ...
        @cosmo_target_dsm_corr_measure, measure_args);
    assert(size(searchlight_result.samples,1) == num_regressors, ...
        'Unexpected number of GLM-RSA beta maps for sub-%s.', subject)

    effect_datasets = cell(numel(effect_names), 1);
    effect_datasets{1} = cosmo_slice(searchlight_result, 1, 1);
    effect_datasets{2} = cosmo_slice(searchlight_result, 2, 1);
    effect_datasets{3} = effect_datasets{1};
    effect_datasets{3}.samples = searchlight_result.samples(1,:) - ...
        searchlight_result.samples(2,:);

    output_files = strings(numel(effect_names), 1);
    for effect_index = 1:numel(effect_names)
        output_files(effect_index) = fullfile(subject_output_dir, ...
            sprintf('searchlight_effect_%d.nii', effect_index));
        cosmo_map2fmri(effect_datasets{effect_index}, ...
            char(output_files(effect_index)));
    end

    effect_index = (1:numel(effect_names))';
    effect_name = string(effect_names(:));
    effect_type = string(effect_types(:));
    weights = string(cellfun(@(x) mat2str(x), ...
        contrast_weights(:), 'UniformOutput', false));
    output_file = output_files;
    effect_manifest = table(effect_index, effect_name, effect_type, ...
        weights, output_file, 'VariableNames', {'effect_index', ...
        'effect_name','effect_type','contrast_weights','output_file'});
    writetable(effect_manifest, fullfile(subject_output_dir, ...
        'effect_manifest.csv'));

    diagnostic_table = table(string(subject), numel(beta_files), ...
        nnz(upper_mask), model_rdm_pearson_r, model_rdm_spearman_rho, ...
        variance_inflation_factor, 'VariableNames', {'subject', ...
        'n_trials','n_cross_run_pairs','model_rdm_pearson_r', ...
        'model_rdm_spearman_rho','variance_inflation_factor'});
    writetable(diagnostic_table, fullfile(subject_output_dir, ...
        'model_diagnostics.csv'));

    analysis_settings = struct( ...
        'analysis_name', analysis_name, ...
        'glm_name', glm_name, ...
        'subject', subject, ...
        'searchlight_radius_voxels', searchlight_radius_voxels, ...
        'neural_dsm_metric', 'correlation distance', ...
        'model_dsm_metric', 'correlation distance', ...
        'pair_selection', 'cross-run only', ...
        'center_data', true, ...
        'model_and_neural_dsm_zscored_by_cosmo', true, ...
        'output_is_fisher_z', false);
    save(fullfile(subject_output_dir, 'RSA_settings.mat'), ...
        'analysis_settings', 'regressor_names', 'effect_names', ...
        'effect_types', 'contrast_weights', 'feature_files', ...
        'beta_files', 'rating_value', 'chunks', 'target_dsms', ...
        'output_files', 'diagnostic_table');
end

end

function behavior = read_behavior_table(behavior_file)
% Read once normally, then retry with preserved names. The retry helps with
% occasional cloud-file/import-option inconsistencies while retaining a
% diagnostic that reports the names MATLAB actually detected.

behavior = readtable(behavior_file);
required = {'RatingValue','ImageName'};
if ~all(ismember(required, behavior.Properties.VariableNames))
    behavior = readtable(behavior_file, ...
        'VariableNamingRule', 'preserve');
end
if ~all(ismember(required, behavior.Properties.VariableNames))
    detected = strjoin(behavior.Properties.VariableNames, ', ');
    error(['Required columns RatingValue and ImageName are missing from ', ...
        '%s. MATLAB detected: %s'], behavior_file, detected)
end

end

function complete = subject_output_is_complete(output_dir, effect_names, ...
        analysis_name, searchlight_radius_voxels)

complete = false;
manifest_file = fullfile(output_dir, 'effect_manifest.csv');
settings_file = fullfile(output_dir, 'RSA_settings.mat');
diagnostic_file = fullfile(output_dir, 'model_diagnostics.csv');
if ~isfile(manifest_file) || ~isfile(settings_file) || ...
        ~isfile(diagnostic_file)
    return
end

try
    manifest = readtable(manifest_file, 'TextType', 'string', ...
        'Delimiter', ',', 'VariableNamingRule', 'preserve');
    required = {'effect_index','effect_name','output_file'};
    if height(manifest) ~= numel(effect_names) || ...
            ~all(ismember(required, manifest.Properties.VariableNames)) || ...
            ~isequal(manifest.effect_index, (1:numel(effect_names))') || ...
            ~isequal(manifest.effect_name, string(effect_names(:))) || ...
            ~all(isfile(manifest.output_file))
        return
    end

    saved = load(settings_file, 'analysis_settings');
    if ~isfield(saved, 'analysis_settings') || ...
            ~strcmp(saved.analysis_settings.analysis_name, analysis_name) || ...
            saved.analysis_settings.searchlight_radius_voxels ~= ...
            searchlight_radius_voxels
        return
    end
catch
    return
end
complete = true;

end
