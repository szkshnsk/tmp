function run_mvpa_rsa003_CLIP_LayerSV
% Multiple-regression searchlight RSA for three CLIP layers and value.
%
% Output order:
%   1: CLIP trunk_stem
%   2: CLIP trunk_stages_2
%   3: CLIP finalFeatures_norm
%   4: subjective value
%
% The four outputs are regression coefficients from a single RSA model;
% they are not Fisher-z-transformed correlations.

close all
clc

%% Settings and paths

subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
analysis_name = '003_CLIP_LayerSV';
searchlight_radius_voxels = 3;

regressor_names = { ...
    'CLIP_trunk_stem', ...
    'CLIP_trunk_stages_2', ...
    'CLIP_finalFeatures_norm', ...
    'subjective_value'};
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
assert(exist('pdist', 'file') == 2, ...
    'Statistics and Machine Learning Toolbox is required for pdist.')
assert(isfolder(derivatives_dir), ...
    'Derivatives directory not found: %s', derivatives_dir)

%% CLIP feature matrices

num_clip_models = numel(feature_files);
feature_data = cell(num_clip_models, 1);
for model_index = 1:num_clip_models
    feature_fn = fullfile(feature_dir, feature_files{model_index});
    assert(isfile(feature_fn), 'Feature file not found: %s', feature_fn)
    feature_table = readtable(feature_fn);
    feature_data{model_index} = table2array(feature_table);
    assert(isnumeric(feature_data{model_index}) && ...
        ~isempty(feature_data{model_index}) && ...
        all(isfinite(feature_data{model_index}(:))), ...
        'Feature file must contain a nonempty finite numeric matrix: %s', ...
        feature_fn)
end
num_images = size(feature_data{1}, 1);
assert(all(cellfun(@(x) size(x, 1) == num_images, feature_data)), ...
    'CLIP feature files contain different numbers of images.')

%% Subject-level multiple-regression RSA

for subject_index = 1:numel(subjects)
    subject = subjects{subject_index};
    fprintf('\n========== sub-%s ==========\n', subject)

    subject_model_dir = fullfile(derivatives_dir, ['sub-', subject], ...
        'glm_model', glm_name);
    subject_output_dir = fullfile(subject_model_dir, ...
        ['rsa_', analysis_name]);
    if ~isfolder(subject_output_dir), mkdir(subject_output_dir); end

    spm_fn = fullfile(subject_model_dir, 'SPM.mat');
    mask_fn = fullfile(subject_model_dir, 'mask.nii');
    assert(isfile(spm_fn), 'SPM.mat not found: %s', spm_fn)
    assert(isfile(mask_fn), 'Mask image not found: %s', mask_fn)

    loaded = load(spm_fn, 'SPM');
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
    patterns_by_run = cell(num_clip_models, num_runs);
    for run_index = 1:num_runs
        behavior_fn = fullfile(behavior_dir, ['sub_', subject], ...
            sprintf('sub_%s_run_%d.csv', subject, run_index));
        assert(isfile(behavior_fn), ...
            'Behavior file not found: %s', behavior_fn)
        behavior = readtable(behavior_fn);
        assert(all(ismember({'RatingValue','ImageName'}, ...
            behavior.Properties.VariableNames)), ...
            'RatingValue or ImageName is missing from %s', behavior_fn)

        image_index = behavior.ImageName;
        assert(isnumeric(image_index) && all(isfinite(image_index)) && ...
            all(image_index == round(image_index)) && ...
            all(image_index >= 1 & image_index <= num_images), ...
            'Invalid ImageName in %s', behavior_fn)

        rating_by_run{run_index} = behavior.RatingValue;
        chunks_by_run{run_index} = repmat(run_index, height(behavior), 1);
        for model_index = 1:num_clip_models
            patterns_by_run{model_index, run_index} = ...
                feature_data{model_index}(image_index, :);
        end
    end

    rating_value = vertcat(rating_by_run{:});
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
    chunks = chunks(keep_trial);
    for model_index = 1:num_clip_models
        trial_patterns{model_index} = ...
            trial_patterns{model_index}(keep_trial, :);
    end
    assert(numel(beta_files) >= 3 && numel(unique(chunks)) >= 2, ...
        'Too few valid cross-run trials remain for sub-%s.', subject)

    dataset_parts = cell(numel(beta_files), 1);
    for beta_index = 1:numel(beta_files)
        dataset_parts{beta_index} = cosmo_fmri_dataset( ...
            beta_files{beta_index}, 'mask', mask_fn);
    end
    ds = cosmo_stack(dataset_parts, 1);
    ds.sa.targets = (1:numel(beta_files))';
    ds.sa.chunks = chunks;
    ds = cosmo_remove_useless_data(ds);
    cosmo_check_dataset(ds);

    run_dsm = squareform(pdist(chunks(:), 'hamming'));
    num_trials = size(run_dsm, 1);
    target_dsms = cell(numel(regressor_names), 1);
    for model_index = 1:num_clip_models
        target_dsms{model_index} = squareform(pdist( ...
            trial_patterns{model_index}, 'correlation'));
    end
    target_dsms{end} = squareform(pdist(rating_value(:), 'euclidean'));

    for regressor_index = 1:numel(target_dsms)
        target_dsms{regressor_index}(run_dsm == 0) = NaN;
        target_dsms{regressor_index}(1:num_trials+1:end) = 0;
    end

    measure_args = struct( ...
        'glm_dsm', {target_dsms}, ...
        'metric', 'correlation', ...
        'center_data', true);
    neighborhood = cosmo_spherical_neighborhood(ds, ...
        'radius', searchlight_radius_voxels);
    ds_searchlight = cosmo_searchlight(ds, neighborhood, ...
        @cosmo_target_dsm_corr_measure, measure_args);

    output_files = strings(numel(regressor_names), 1);
    for regressor_index = 1:numel(regressor_names)
        output_files(regressor_index) = fullfile(subject_output_dir, ...
            sprintf('searchlight_beta_%d.nii', regressor_index));
        ds_regressor = cosmo_slice(ds_searchlight, regressor_index, 1);
        cosmo_map2fmri(ds_regressor, char(output_files(regressor_index)));
    end

    regressor_index = (1:numel(regressor_names))';
    regressor_name = string(regressor_names(:));
    output_file = output_files;
    output_manifest = table(regressor_index, regressor_name, output_file);
    writetable(output_manifest, fullfile(subject_output_dir, ...
        'model_manifest.csv'));

    analysis_settings = struct( ...
        'analysis_name', analysis_name, ...
        'glm_name', glm_name, ...
        'subject', subject, ...
        'searchlight_radius_voxels', searchlight_radius_voxels, ...
        'neural_dsm_metric', 'correlation distance', ...
        'pair_selection', 'cross-run only', ...
        'output_is_fisher_z', false);
    save(fullfile(subject_output_dir, 'RSA_settings.mat'), ...
        'analysis_settings', 'regressor_names', 'feature_files', ...
        'beta_files', 'rating_value', 'chunks', 'target_dsms', ...
        'output_files');
end

end
