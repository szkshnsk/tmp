function run_mvpa_rsa_wholebrain(analysis_key)
% Shared whole-brain searchlight RSA engine.
%
% ANALYSIS_KEY:
%   'SV'                subjective-value DSM
%   'CLIP'              CLIP final-feature DSM
%   'CONV'              ConvNeXt final-feature DSM
%   'CLIP_partialCONV'  CLIP DSM controlling for the ConvNeXt DSM
%   'CONV_partialCLIP'  ConvNeXt DSM controlling for the CLIP DSM
%
% Subject-level output:
%   <derivatives>/sub-XXX/glm_model/glm_000_mvpa/rsa_<analysis>/
%       searchlight_beta_1.nii
%       model_manifest.csv
%       RSA_settings.mat

close all
clc

%% Analysis specification and paths

spec = make_analysis_spec(analysis_key);
subjects = arrayfun(@(x) sprintf('%03d', x), 1:31, ...
    'UniformOutput', false);
glm_name = 'glm_000_mvpa';
searchlight_radius_voxels = 3;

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

%% Load model features

num_feature_models = numel(spec.feature_files);
feature_data = cell(num_feature_models, 1);
for model_index = 1:num_feature_models
    feature_fn = fullfile(feature_dir, spec.feature_files{model_index});
    assert(isfile(feature_fn), 'Feature file not found: %s', feature_fn)
    feature_table = readtable(feature_fn);
    feature_data{model_index} = table2array(feature_table);
    assert(isnumeric(feature_data{model_index}) && ...
        ~isempty(feature_data{model_index}) && ...
        all(isfinite(feature_data{model_index}(:))), ...
        'Feature file must contain a nonempty finite numeric matrix: %s', ...
        feature_fn)
end

if num_feature_models > 0
    num_images = size(feature_data{1}, 1);
    assert(all(cellfun(@(x) size(x, 1) == num_images, feature_data)), ...
        'Feature files contain different numbers of images.')
else
    num_images = NaN;
end

%% Subject-level RSA

for subject_index = 1:numel(subjects)
    subject = subjects{subject_index};
    fprintf('\n========== sub-%s: %s ==========\n', ...
        subject, spec.result_label)

    subject_model_dir = fullfile(derivatives_dir, ['sub-', subject], ...
        'glm_model', glm_name);
    subject_output_dir = fullfile(subject_model_dir, ...
        ['rsa_', spec.analysis_name]);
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
    assert(~isempty(beta_files), 'No image beta files found in %s', spm_fn)
    assert(all(isfile(beta_files)), ...
        'One or more image beta files are missing for sub-%s.', subject)

    [rating_value, chunks, trial_patterns] = load_trial_information( ...
        behavior_dir, subject, num_runs, feature_data, num_images);

    assert(numel(beta_files) == numel(rating_value), ...
        ['Image beta count (%d) does not match behavioral trial count ', ...
        '(%d) for sub-%s.'], ...
        numel(beta_files), numel(rating_value), subject)

    % Zero is the missing-rating convention in the original analyses.
    keep_trial = isfinite(rating_value) & rating_value ~= 0;
    beta_files = beta_files(keep_trial);
    rating_value = rating_value(keep_trial);
    chunks = chunks(keep_trial);
    for model_index = 1:num_feature_models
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

    fprintf('Valid trials: %d; voxels: %d\n', ...
        size(ds.samples, 1), size(ds.samples, 2))

    run_dsm = squareform(pdist(chunks(:), 'hamming'));
    if spec.uses_subjective_value
        primary_dsm = squareform(pdist(rating_value(:), 'euclidean'));
        nuisance_dsms = {};
    else
        model_dsms = cell(num_feature_models, 1);
        for model_index = 1:num_feature_models
            model_dsms{model_index} = squareform(pdist( ...
                trial_patterns{model_index}, 'correlation'));
        end
        primary_dsm = model_dsms{1};
        nuisance_dsms = model_dsms(2:end);
    end

    primary_dsm = retain_cross_run_pairs(primary_dsm, run_dsm);
    nuisance_dsms = cellfun(@(dsm) retain_cross_run_pairs( ...
        dsm, run_dsm), nuisance_dsms, 'UniformOutput', false);

    measure_args = struct( ...
        'target_dsm', primary_dsm, ...
        'metric', 'correlation', ...
        'type', 'Spearman', ...
        'center_data', true);
    if ~isempty(nuisance_dsms)
        measure_args.regress_dsm = nuisance_dsms;
    end

    neighborhood = cosmo_spherical_neighborhood(ds, ...
        'radius', searchlight_radius_voxels);
    ds_searchlight = cosmo_searchlight(ds, neighborhood, ...
        @cosmo_target_dsm_corr_measure, measure_args);

    % Store Fisher-z-transformed correlations for group inference.
    ds_searchlight.samples = max(min(ds_searchlight.samples, ...
        1-eps), -1+eps);
    ds_searchlight.samples = atanh(ds_searchlight.samples);

    output_file = fullfile(subject_output_dir, 'searchlight_beta_1.nii');
    cosmo_map2fmri(ds_searchlight, output_file);

    output_index = 1;
    result_label = string(spec.result_label);
    primary_model = string(spec.primary_model);
    nuisance_model = string(spec.nuisance_model);
    fisher_z = true;
    output_file_column = string(output_file);
    model_manifest = table(output_index, result_label, primary_model, ...
        nuisance_model, fisher_z, output_file_column, ...
        'VariableNames', {'output_index','result_label','primary_model', ...
        'nuisance_model','fisher_z','output_file'});
    writetable(model_manifest, fullfile(subject_output_dir, ...
        'model_manifest.csv'));

    analysis_settings = struct( ...
        'analysis_name', spec.analysis_name, ...
        'glm_name', glm_name, ...
        'subject', subject, ...
        'searchlight_radius_voxels', searchlight_radius_voxels, ...
        'neural_dsm_metric', 'correlation distance', ...
        'model_association', 'Spearman', ...
        'pair_selection', 'cross-run only', ...
        'fisher_z', true, ...
        'output_file', output_file);
    save(fullfile(subject_output_dir, 'RSA_settings.mat'), ...
        'analysis_settings', 'spec', 'beta_files', 'rating_value', ...
        'chunks', 'primary_dsm', 'nuisance_dsms');
end

end

function [rating_value, chunks, trial_patterns] = load_trial_information( ...
    behavior_dir, subject, num_runs, feature_data, num_images)

num_feature_models = numel(feature_data);
rating_by_run = cell(num_runs, 1);
chunks_by_run = cell(num_runs, 1);
patterns_by_run = cell(num_feature_models, num_runs);

for run_index = 1:num_runs
    behavior_fn = fullfile(behavior_dir, ['sub_', subject], ...
        sprintf('sub_%s_run_%d.csv', subject, run_index));
    assert(isfile(behavior_fn), 'Behavior file not found: %s', behavior_fn)
    behavior = readtable(behavior_fn);
    required_vars = {'RatingValue', 'ImageName'};
    assert(all(ismember(required_vars, behavior.Properties.VariableNames)), ...
        'RatingValue or ImageName is missing from %s', behavior_fn)

    rating_by_run{run_index} = behavior.RatingValue;
    chunks_by_run{run_index} = repmat(run_index, height(behavior), 1);

    if num_feature_models > 0
        image_index = behavior.ImageName;
        assert(isnumeric(image_index) && all(isfinite(image_index)) && ...
            all(image_index == round(image_index)) && ...
            all(image_index >= 1 & image_index <= num_images), ...
            'Invalid ImageName in %s', behavior_fn)
        for model_index = 1:num_feature_models
            patterns_by_run{model_index, run_index} = ...
                feature_data{model_index}(image_index, :);
        end
    end
end

rating_value = vertcat(rating_by_run{:});
chunks = vertcat(chunks_by_run{:});
trial_patterns = cell(num_feature_models, 1);
for model_index = 1:num_feature_models
    trial_patterns{model_index} = vertcat(patterns_by_run{model_index, :});
end

end

function dsm = retain_cross_run_pairs(dsm, run_dsm)

assert(isequal(size(dsm), size(run_dsm)), ...
    'Model and run DSM sizes do not match.')
dsm(run_dsm == 0) = NaN;
dsm(1:size(dsm, 1)+1:end) = 0;

end

function spec = make_analysis_spec(analysis_key)

switch upper(analysis_key)
    case 'SV'
        spec.analysis_name = '000_SV';
        spec.result_label = 'SV';
        spec.primary_model = 'subjective_value';
        spec.nuisance_model = '';
        spec.feature_files = {};
        spec.uses_subjective_value = true;
    case 'CLIP'
        spec.analysis_name = '001_CLIP';
        spec.result_label = 'CLIP';
        spec.primary_model = 'CLIP_finalFeatures_norm';
        spec.nuisance_model = '';
        spec.feature_files = {'CLIP_finalFeatures_norm.csv'};
        spec.uses_subjective_value = false;
    case 'CONV'
        spec.analysis_name = '001_CONV';
        spec.result_label = 'CONV';
        spec.primary_model = 'CONV_finalFeatures_norm';
        spec.nuisance_model = '';
        spec.feature_files = {'CONV_finalFeatures_norm.csv'};
        spec.uses_subjective_value = false;
    case 'CLIP_PARTIALCONV'
        spec.analysis_name = '001_CLIP_partialCONV';
        spec.result_label = 'CLIP_partialCONV';
        spec.primary_model = 'CLIP_finalFeatures_norm';
        spec.nuisance_model = 'CONV_finalFeatures_norm';
        spec.feature_files = { ...
            'CLIP_finalFeatures_norm.csv', ...
            'CONV_finalFeatures_norm.csv'};
        spec.uses_subjective_value = false;
    case 'CONV_PARTIALCLIP'
        spec.analysis_name = '001_CONV_partialCLIP';
        spec.result_label = 'CONV_partialCLIP';
        spec.primary_model = 'CONV_finalFeatures_norm';
        spec.nuisance_model = 'CLIP_finalFeatures_norm';
        spec.feature_files = { ...
            'CONV_finalFeatures_norm.csv', ...
            'CLIP_finalFeatures_norm.csv'};
        spec.uses_subjective_value = false;
    otherwise
        error('Unknown analysis_key: %s', analysis_key)
end

end
